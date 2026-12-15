# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""CBF-filter joint actions for the reach CRI-F environment."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.string as string_utils
from isaaclab.envs.mdp.actions.joint_actions import JointVelocityAction, RelativeJointPositionAction
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from isaaclab.envs.mdp.actions.actions_cfg import JointVelocityActionCfg, RelativeJointPositionActionCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class JointVelocitySplineOffsetAction(JointVelocityAction):
    """Joint velocity plus one per-episode sample, windowed over the episode.

    The sample is fixed at reset. sin(pi * t / T) is 0 on the first and last
    step and 1 at the halfway step, so the bend is in the middle of the path
    and the arrival velocity is the policy command alone.
    """

    def apply_actions(self):
        actions = self.processed_actions
        offset = getattr(self, "_spline_offset", None)
        if offset is not None:
            denom = max(int(self._env.max_episode_length) - 1, 1)
            phase = self._env.episode_length_buf.float() / float(denom)
            window = torch.sin(phase * torch.pi).unsqueeze(-1)
            actions = actions + offset * window
        self._asset.set_joint_velocity_target(actions, joint_ids=self._joint_ids)


@configclass
class JointVelocitySplineOffsetActionCfg(JointVelocityActionCfg):
    """Configuration for :class:`JointVelocitySplineOffsetAction`."""

    class_type: type[ActionTerm] = JointVelocitySplineOffsetAction


def _mark_filtered_cri_over(env, over: torch.Tensor, peak: torch.Tensor) -> None:
    """Store the filter-limit rewind flag. CRI-F leaves it false.

    The DLL certificate is not scored again on the arrived joint state, so
    this flag does not rewind. ``rewind_arm_on_cri_limit`` still reads it.
    """
    flag = getattr(env, "_filtered_cri_over_limit", None)
    mark = over.detach().to(dtype=torch.bool)
    if not isinstance(flag, torch.Tensor) or flag.shape != mark.shape or flag.dtype != torch.bool:
        env._filtered_cri_over_limit = mark.clone()
    else:
        env._filtered_cri_over_limit.copy_(mark)
    height = peak.detach().to(dtype=torch.float32).reshape(-1)
    stored = getattr(env, "_filtered_cri_realized_peak", None)
    if not isinstance(stored, torch.Tensor) or stored.shape != height.shape:
        env._filtered_cri_realized_peak = height.clone()
    else:
        env._filtered_cri_realized_peak.copy_(height)


def _filtered_ovf_mean(excess_sum: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Mean per-step excess. The sum is never filled, so the log stays 0."""
    active = count > 0
    if not bool(active.any()):
        return excess_sum.new_zeros(())
    return torch.mean(excess_sum[active] / count[active])


class JointVelocityCriFilterAction(JointVelocityAction):
    """Joint velocity action that slides on the force and pressure boundaries.

    Each tick: one ``run_cri_filter(q, qd_RL)``. The filter is on every control
    cycle. ``cri_limit`` is where ``h`` is zero. The sent command is the
    level QP: every force and pressure row keeps
    ``h(u^k) + g·(u - u^k) >= 0``.
    Next obs is the CRI of the sent command. First obs is 0.
    """

    cfg: "JointVelocityCriFilterActionCfg"

    def __init__(self, cfg: "JointVelocityCriFilterActionCfg", env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset.data.enable_cri_filter_mode(
            cri_limit=cfg.cri_limit,
            filter_enabled=cfg.filter_enabled,
            cbf_alpha=cfg.cbf_alpha,
            direction_gain=cfg.direction_gain,
            speed_enabled=cfg.speed_enabled,
            strong_cri=cfg.strong_cri,
            strong_target=cfg.strong_target,
        )
        n = self.num_envs
        device = self.device
        self._qd_cmd = torch.zeros(n, self.action_dim, device=device)
        self._ep_count = torch.zeros(n, device=device)
        self._ep_delta_sum = torch.zeros(n, device=device)
        self._ep_delta_max = torch.zeros(n, device=device)
        self._ep_max_cri_pre = torch.zeros(n, device=device)
        self._ep_filtered_ovf_sum = torch.zeros(n, device=device)
        self._ep_filtered_count = torch.zeros(n, device=device)
        self._prev_entry_rollback = torch.zeros(n, dtype=torch.bool, device=device)
        self._last_cbf_alpha = float(cfg.cbf_alpha)
        self._last_approach_limit = float(self._asset.data.cri_filter_approach_limit)
        self._speed_limit = self._named_limit_row(cfg.joint_speed_limit)
        self._effort_limit = self._named_limit_row(cfg.joint_effort_limit)
        self._q_at_command: torch.Tensor | None = None
        if cfg.commit_pose:
            self._install_pose_commit()

    def _named_limit_row(self, spec: dict[str, float] | None) -> torch.Tensor | None:
        """One row of per-joint caps. Joints absent from ``spec`` stay unlimited."""
        if not spec:
            return None
        indices, _, values = string_utils.resolve_matching_names_values(spec, self._joint_names)
        row = torch.full((1, self.action_dim), float("inf"), device=self.device)
        row[0, indices] = torch.tensor(values, dtype=torch.float32, device=self.device)
        return row

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        # Curriculum writes ``filter_enabled`` after startup. The DLL flag is
        # separate and otherwise stays at the value from ``enable_cri_filter_mode``.
        enabled = bool(self.cfg.filter_enabled)
        if enabled != bool(self._asset.data.cri_filter_enabled):
            self._asset.data.set_cri_filter_enabled(enabled)
        qd_rl = self._processed_actions
        if self._speed_limit is not None:
            # Same Joint_Speed_Limit the DLL clips before the certificate.
            qd_rl = qd_rl.clamp(-self._speed_limit, self._speed_limit)
        cri_pre, delta, qd_cmd = self._asset.data.apply_cri_filter(qd_rl)
        if enabled and bool(self.cfg.hard_scale_check):
            cri_pre, qd_cmd = self._asset.data.recheck_hard_scaled_cri(
                qd_cmd,
                limit=float(self.cfg.cri_limit),
                recompute=bool(self.cfg.hard_scale_recompute),
            )
            if bool(self.cfg.hard_scale_recompute):
                delta = torch.linalg.norm((qd_cmd - qd_rl).reshape(qd_rl.shape[0], -1), dim=-1)
        else:
            self._asset.data._write_hard_scaled_rows(
                torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            )
        self._qd_cmd.copy_(qd_rl if not enabled else qd_cmd)
        self._last_cbf_alpha = float(self._asset.data.cri_filter_cbf_alpha)
        self._last_approach_limit = float(self._asset.data.cri_filter_approach_limit)

        self._ep_count += 1.0
        cri_max = cri_pre.amax(dim=-1) if cri_pre.dim() > 1 else cri_pre
        if cri_max.dim() > 1:
            cri_max = cri_max.amax(dim=-1)
        self._ep_max_cri_pre = torch.maximum(self._ep_max_cri_pre, cri_max.to(dtype=self._ep_max_cri_pre.dtype))
        delta = delta.to(dtype=self._ep_delta_sum.dtype)
        self._ep_delta_sum += delta
        self._ep_delta_max = torch.maximum(self._ep_delta_max, delta)
        # The certificate is the predicted next pose. The arrived joint state is that prediction.
        self._prev_entry_rollback.zero_()
        _mark_filtered_cri_over(
            self._env,
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            torch.zeros(self.num_envs, device=self.device),
        )

    def _install_pose_commit(self) -> None:
        """After each physics step, replace the arm pose with ``q + qd_cmd * dt``."""
        sim = self._env.sim
        if getattr(sim, "_cri_pose_commit_action", None) is self:
            return
        orig_step = sim.step

        def step(render: bool = True):
            orig_step(render=render)
            self._commit_command_pose()

        sim.step = step
        sim._cri_pose_commit_action = self

    def _commit_command_pose(self) -> None:
        """Write the constant-velocity step and refresh link poses.

        The DLL certificate is left as stored. This write does not go through
        ``write_joint_state_to_sim``, which would zero that certificate.
        """
        q0 = self._q_at_command
        if q0 is None:
            return
        asset = self._asset
        view = asset.root_physx_view
        dt = float(self._env.physics_dt)
        pos = view.get_dof_positions().clone()
        vel = view.get_dof_velocities().clone()
        q_phys = pos[:, self._joint_ids].clone()
        qd_phys = vel[:, self._joint_ids].clone()
        cri_path = os.environ.get("SFD_CRI_STATE_COMPARE", "")
        pos_phys = pos.clone() if cri_path else None
        vel_phys = vel.clone() if cri_path else None
        q_base, q_dll = self._dll_pose(q0, dt)
        pos[:, self._joint_ids] = q_dll
        vel[:, self._joint_ids] = self._qd_cmd
        view.set_dof_positions(pos, indices=asset._ALL_INDICES)
        view.set_dof_velocities(vel, indices=asset._ALL_INDICES)
        self._env.sim.forward()
        self._append_step_compare(q_base, q_dll, q_phys, qd_phys, dt)
        if cri_path and pos_phys is not None and vel_phys is not None:
            self._append_cri_compare(pos_phys, vel_phys, cri_path, dt)

    def _dll_pose(self, q0: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """DLL next pose ``q + qd_cmd * dt`` from the position that entered the filter."""
        q_base = q0
        q_filter = self._asset.data.cri_filter_q
        if isinstance(q_filter, torch.Tensor) and q_filter.ndim == 2 and q_filter.shape[0] == q0.shape[0]:
            q_sel = q_filter[:, self._joint_ids]
            if q_sel.shape == q0.shape:
                q_base = q_sel.to(dtype=q0.dtype, device=q0.device)
        return q_base, q_base + self._qd_cmd * dt

    def _append_step_compare(
        self,
        q_base: torch.Tensor,
        q_dll: torch.Tensor,
        q_phys: torch.Tensor,
        qd_phys: torch.Tensor,
        dt: float,
    ) -> None:
        """One row of PhysX-before-commit versus the DLL pose. Off unless the path is set."""
        path = os.environ.get("SFD_CRI_STEP_COMPARE", "")
        if not path:
            return
        ids = self._joint_ids
        view = self._asset.root_physx_view
        pos_after = view.get_dof_positions()
        vel_after = view.get_dof_velocities()
        qd = self._qd_cmd
        q_store = pos_after[:, ids]
        qd_store = vel_after[:, ids]

        def pack(err: torch.Tensor) -> tuple[float, float]:
            row = err[0]
            return float(row.norm()), float(row.abs().max())

        q_base_l2, q_base_max = pack(q_base - self._q_at_command)
        q_phys_l2, q_phys_max = pack(q_phys - q_dll)
        qd_phys_l2, qd_phys_max = pack(qd_phys - qd)
        q_store_l2, q_store_max = pack(q_store - q_dll)
        qd_store_l2, qd_store_max = pack(qd_store - qd)
        step = int(getattr(self, "_compare_step", 0))
        self._compare_step = step + 1
        new_file = not os.path.exists(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            if new_file:
                handle.write(
                    "step,t_s,q_base_l2,q_base_max,q_phys_l2,q_phys_max,"
                    "qd_phys_l2,qd_phys_max,q_store_l2,q_store_max,qd_store_l2,qd_store_max\n"
                )
            handle.write(
                f"{step},{step * dt:.6f},{q_base_l2:.9e},{q_base_max:.9e},"
                f"{q_phys_l2:.9e},{q_phys_max:.9e},{qd_phys_l2:.9e},{qd_phys_max:.9e},"
                f"{q_store_l2:.9e},{q_store_max:.9e},{qd_store_l2:.9e},{qd_store_max:.9e}\n"
            )

    def _cri_peak(self, q: torch.Tensor, qd: torch.Tensor) -> float:
        """AtMotionState peak. Does not replace the stored certificate."""
        cri = self._asset.data._forward_command_cri(
            q.detach().to(dtype=torch.float64).contiguous(),
            qd.detach().to(dtype=torch.float64).contiguous(),
        )
        if not isinstance(cri, torch.Tensor) or cri.numel() == 0:
            return float("nan")
        return float(cri.reshape(cri.shape[0], -1).amax(dim=-1)[0])

    def _append_cri_compare(
        self, pos_phys: torch.Tensor, vel_phys: torch.Tensor, path: str, dt: float
    ) -> None:
        """DLL certificate versus AtMotionState of the simulation joints."""
        stored = self._asset.data.cri_filter_pre
        dll = float(stored.reshape(stored.shape[0], -1).amax(dim=-1)[0])
        view = self._asset.root_physx_view
        pos_store = view.get_dof_positions().clone()
        vel_store = view.get_dof_velocities().clone()
        sim = self._cri_peak(pos_store, vel_store)
        phys = self._cri_peak(pos_phys, vel_phys)
        step = int(getattr(self, "_cri_compare_step", 0))
        self._cri_compare_step = step + 1
        new_file = not os.path.exists(path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            if new_file:
                handle.write("step,t_s,dll_cri,sim_cri,phys_cri,abs_sim,abs_phys\n")
            handle.write(
                f"{step},{step * dt:.6f},{dll:.9f},{sim:.9f},{phys:.9f},"
                f"{abs(sim - dll):.9f},{abs(phys - dll):.9f}\n"
            )

    def apply_actions(self):
        qd_cmd = self._qd_cmd
        if self._speed_limit is not None:
            qd_cmd = qd_cmd.clamp(-self._speed_limit, self._speed_limit)
            self._qd_cmd.copy_(qd_cmd)
        if self.cfg.commit_pose:
            self._q_at_command = self._asset.data.joint_pos[:, self._joint_ids].clone()
        self._asset.set_joint_velocity_target(qd_cmd, joint_ids=self._joint_ids)
        if not self.cfg.match_dll_velocity:
            return
        # PhysX advances the joint angle with the velocity already on the joint.
        # The drive target is applied as that step's final velocity, so the
        # angle would otherwise move at the previous command. Rewriting the
        # velocity on every physics substep keeps that interval at the command.
        # commit_pose still runs this write. The post-step overwrite remains
        # the correction when the drive does not hit q + qd_cmd*dt exactly.
        qd = self._asset.data.joint_vel
        qd[:, self._joint_ids] = qd_cmd
        view = self._asset.root_physx_view
        view.set_dof_velocities(qd, indices=self._asset._ALL_INDICES)
        # C(q, qd) at the commanded velocity. Applying the compensation leaves
        # the drive holding qd, so the integrated angle stays near q + qd*dt.
        # Gravity is off for this robot; this call does not cancel gravity.
        self._asset._physics_sim_view.update_articulations_kinematic()
        coriolis = view.get_coriolis_and_centrifugal_compensation_forces()
        effort = coriolis[:, self._joint_ids]
        if self._effort_limit is not None:
            # MaxTorque from the same robot JSON, in N·m.
            effort = effort.clamp(-self._effort_limit, self._effort_limit)
        self._asset.set_joint_effort_target(effort, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        self._q_at_command = None
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        count = self._ep_count[env_ids]
        denom = torch.clamp(count, min=1.0)
        extras = {
            "Episode_CRI_Filter/delta_mean": torch.mean(self._ep_delta_sum[env_ids] / denom),
            "Episode_CRI_Filter/delta_max": torch.mean(self._ep_delta_max[env_ids]),
            # CRI of the command that was sent. Filter off: the raw forward.
            "Episode_CRI_Filter/max_cri_pre": torch.mean(self._ep_max_cri_pre[env_ids]),
            "Episode_CRI_Filter/cbf_alpha": torch.tensor(
                self._last_cbf_alpha, device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/approach_limit": torch.tensor(
                self._last_approach_limit, device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/cri_limit": torch.tensor(
                float(self.cfg.cri_limit), device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/enabled": torch.tensor(
                float(self.cfg.filter_enabled), device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/solves_per_step": torch.tensor(
                float(self._asset.data.cri_filter_solves_per_step), device=self.device, dtype=torch.float32
            ),
            # Disabled. The sum is never filled, so this stays 0.
            "Episode_CRI_Filter/filtered_ovf": _filtered_ovf_mean(
                self._ep_filtered_ovf_sum[env_ids], self._ep_filtered_count[env_ids]
            ),
        }
        self._qd_cmd[env_ids] = 0.0
        self._ep_count[env_ids] = 0.0
        self._ep_delta_sum[env_ids] = 0.0
        self._ep_delta_max[env_ids] = 0.0
        self._ep_max_cri_pre[env_ids] = 0.0
        self._ep_filtered_ovf_sum[env_ids] = 0.0
        self._ep_filtered_count[env_ids] = 0.0
        self._prev_entry_rollback[env_ids] = False
        return extras


@configclass
class JointVelocityCriFilterActionCfg(JointVelocityActionCfg):
    """Configuration for :class:`JointVelocityCriFilterAction`."""

    class_type: type[ActionTerm] = JointVelocityCriFilterAction

    cri_limit: float = 0.96
    """CRI where ``h(x)`` is zero. A raw peak above this is projected back onto the barrier."""

    realized_cri_limit: float = 0.96
    """Realized joint-state CRI that rewinds. Kept above ``cri_limit`` so tracking error does not cross it."""

    cbf_alpha: float = 0.02
    """Passed through to the library. The halfspace does not use this decay."""

    direction_gain: float = 0.9
    """Unused. The sent command is the library h(x) projection."""

    speed_enabled: bool = False
    """Unused. The sent command is the library h(x) projection."""

    strong_cri: float = 0.92
    """Peak at which ``speed_enabled`` also scales every joint."""

    strong_target: float = 0.0095
    """CRI the speed scale aims at. Unused while ``speed_enabled`` is false."""

    filter_enabled: bool = True
    """If True, slide on the force/pressure intersection every tick. If False, command ``qd_RL``."""

    hard_scale_check: bool = False
    """Send a prediction at or above ``cri_limit`` at 10% speed.

    CRI-F training sets this true. The cut runs only while the filter is on,
    and only on a certificate the QP left at or above 0.96. That command is
    what the arm executes. The stored DLL certificate is left as written
    unless ``hard_scale_recompute`` is set.
    """

    hard_scale_recompute: bool = False
    """Evaluation only. Forward 0.12 speed before the 10% cut.

    A row at or above 0.96 is sent at 0.12 when that forward is at or under
    0.96. Training leaves this false and sends 0.1 without that forward.
    """

    match_dll_velocity: bool = False
    """Write the sent joint velocity onto the joints before the physics step."""

    commit_pose: bool = False
    """After the physics step, set the joints to ``q + qd_cmd * dt`` and ``qd_cmd``.

    Reach then reads the forward kinematics of that constant-velocity step.
    The stored DLL certificate is not recomputed.
    """

    joint_speed_limit: dict[str, float] | None = None
    """Per-joint speed cap in rad/s. None leaves the command uncapped."""

    joint_effort_limit: dict[str, float] | None = None
    """Per-joint torque cap in N·m applied to the coupling compensation. None leaves it uncapped."""


class JointPositionCriFilterAction(RelativeJointPositionAction):
    """Delta-position action whose velocity command is the h(x) projection.

    Policy output is a joint delta ``Δq`` (OpenPI π0.5-DROID style). Each tick:

    1. ``qd_nom = Δq / dt``
    2. one ``run_cri_filter(q, qd_nom)``
    3. a raw peak above ``cri_limit`` is projected onto ``h(u^k) + g·(u - u^k) >= 0``
    4. ``q_cmd = q + qd_cmd * dt`` sent as a position target

    Time-scale ``s`` is not applied.
    """

    cfg: "JointPositionCriFilterActionCfg"

    def __init__(self, cfg: "JointPositionCriFilterActionCfg", env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._asset.data.enable_cri_filter_mode(
            cri_limit=cfg.cri_limit,
            filter_enabled=cfg.filter_enabled,
            cbf_alpha=cfg.cbf_alpha,
            direction_gain=cfg.direction_gain,
            speed_enabled=cfg.speed_enabled,
            strong_cri=cfg.strong_cri,
            strong_target=cfg.strong_target,
        )
        n = self.num_envs
        device = self.device
        self._q_cmd = torch.zeros(n, self.action_dim, device=device)
        self._ep_count = torch.zeros(n, device=device)
        self._ep_delta_sum = torch.zeros(n, device=device)
        self._ep_delta_max = torch.zeros(n, device=device)
        self._ep_max_cri_pre = torch.zeros(n, device=device)
        self._ep_filtered_ovf_sum = torch.zeros(n, device=device)
        self._ep_filtered_count = torch.zeros(n, device=device)
        self._prev_entry_rollback = torch.zeros(n, dtype=torch.bool, device=device)
        self._last_cbf_alpha = float(cfg.cbf_alpha)
        self._last_approach_limit = float(self._asset.data.cri_filter_approach_limit)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        dq_rl = self._processed_actions
        dt = self._env.step_dt
        qd_nom = dq_rl / dt
        enabled = bool(self.cfg.filter_enabled)
        cri_pre, delta, qd_cmd = self._asset.data.apply_cri_filter(qd_nom)
        if enabled and bool(self.cfg.hard_scale_check):
            cri_pre, qd_cmd = self._asset.data.recheck_hard_scaled_cri(
                qd_cmd,
                limit=float(self.cfg.cri_limit),
                recompute=bool(self.cfg.hard_scale_recompute),
            )
        else:
            self._asset.data._write_hard_scaled_rows(
                torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            )
        qd_out = qd_nom if not enabled else qd_cmd
        q = self._asset.data.joint_pos[:, self._joint_ids]
        self._q_cmd.copy_(q + qd_out * dt)
        self._last_cbf_alpha = float(self._asset.data.cri_filter_cbf_alpha)
        self._last_approach_limit = float(self._asset.data.cri_filter_approach_limit)

        self._ep_count += 1.0
        cri_max = cri_pre.amax(dim=-1) if cri_pre.dim() > 1 else cri_pre
        if cri_max.dim() > 1:
            cri_max = cri_max.amax(dim=-1)
        self._ep_max_cri_pre = torch.maximum(self._ep_max_cri_pre, cri_max.to(dtype=self._ep_max_cri_pre.dtype))
        delta = delta.to(dtype=self._ep_delta_sum.dtype)
        self._ep_delta_sum += delta
        self._ep_delta_max = torch.maximum(self._ep_delta_max, delta)
        # The certificate is the predicted next pose. The arrived joint state is that prediction.
        self._prev_entry_rollback.zero_()
        _mark_filtered_cri_over(
            self._env,
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            torch.zeros(self.num_envs, device=self.device),
        )

    def apply_actions(self):
        self._asset.set_joint_position_target(self._q_cmd, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        count = self._ep_count[env_ids]
        denom = torch.clamp(count, min=1.0)
        extras = {
            "Episode_CRI_Filter/delta_mean": torch.mean(self._ep_delta_sum[env_ids] / denom),
            "Episode_CRI_Filter/delta_max": torch.mean(self._ep_delta_max[env_ids]),
            # CRI of the command that was sent. Filter off: the raw forward.
            "Episode_CRI_Filter/max_cri_pre": torch.mean(self._ep_max_cri_pre[env_ids]),
            "Episode_CRI_Filter/cbf_alpha": torch.tensor(
                self._last_cbf_alpha, device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/approach_limit": torch.tensor(
                self._last_approach_limit, device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/cri_limit": torch.tensor(
                float(self.cfg.cri_limit), device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/enabled": torch.tensor(
                float(self.cfg.filter_enabled), device=self.device, dtype=torch.float32
            ),
            "Episode_CRI_Filter/solves_per_step": torch.tensor(
                float(self._asset.data.cri_filter_solves_per_step), device=self.device, dtype=torch.float32
            ),
            # Disabled. The sum is never filled, so this stays 0.
            "Episode_CRI_Filter/filtered_ovf": _filtered_ovf_mean(
                self._ep_filtered_ovf_sum[env_ids], self._ep_filtered_count[env_ids]
            ),
        }
        self._q_cmd[env_ids] = 0.0
        self._ep_count[env_ids] = 0.0
        self._ep_delta_sum[env_ids] = 0.0
        self._ep_delta_max[env_ids] = 0.0
        self._ep_max_cri_pre[env_ids] = 0.0
        self._ep_filtered_ovf_sum[env_ids] = 0.0
        self._ep_filtered_count[env_ids] = 0.0
        self._prev_entry_rollback[env_ids] = False
        return extras


@configclass
class JointPositionCriFilterActionCfg(RelativeJointPositionActionCfg):
    """Configuration for :class:`JointPositionCriFilterAction`."""

    class_type: type[ActionTerm] = JointPositionCriFilterAction

    cri_limit: float = 0.96
    """CRI where ``h(x)`` is zero. A raw peak above this is projected back onto the barrier."""

    realized_cri_limit: float = 0.96
    """Realized joint-state CRI that rewinds. Kept above ``cri_limit`` so tracking error does not cross it."""

    cbf_alpha: float = 0.02
    """Passed through to the library. The halfspace does not use this decay."""

    direction_gain: float = 0.9
    """Unused. The sent command is the library h(x) projection."""

    speed_enabled: bool = False
    """Unused. The sent command is the library h(x) projection."""

    strong_cri: float = 0.92
    """Peak at which ``speed_enabled`` also scales every joint."""

    strong_target: float = 0.0095
    """CRI the speed scale aims at. Unused while ``speed_enabled`` is false."""

    filter_enabled: bool = True
    """If True, send the h(x) projection. If False, integrate ``q + Δq``."""

    hard_scale_check: bool = False
    """Send a prediction at or above ``cri_limit`` at 10% speed.

    The cut runs only while the filter is on, and only on a certificate the
    QP left at or above 0.96. The stored DLL certificate is left as written
    unless ``hard_scale_recompute`` is set.
    """

    hard_scale_recompute: bool = False
    """Evaluation only. Recompute CRI after the 10% cut."""
