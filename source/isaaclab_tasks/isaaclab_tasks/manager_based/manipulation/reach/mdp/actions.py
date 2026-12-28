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


def _sync_cri_rollback_limit(env, cri_limit: float) -> None:
    """Pass the caller OVF threshold to the DLL as the filter skip limit."""
    term = getattr(env, "termination_manager", None)
    names = getattr(term, "active_terms", None)
    if term is None or names is None or "OVF" not in names:
        return
    threshold = float(term.get_term_cfg("OVF").params["threshold"])
    if threshold > float(cri_limit):
        os.environ["SFD_CRI_ROLLBACK"] = f"{threshold:.6g}"


def _mark_filtered_cri_over(env, over: torch.Tensor, peak: torch.Tensor) -> None:
    """Store the filter-limit rollback flag. CRI-F leaves it false.

    The DLL certificate is not scored again on the arrived joint state, so
    this flag does not roll the arm back. ``rewind_arm_on_cri_limit`` still reads it.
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
        if cfg.commit_pose or os.environ.get("SFD_CRI_STEP_COMPARE") or os.environ.get("SFD_CRI_ERROR_TINT"):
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
        _sync_cri_rollback_limit(self._env, float(self.cfg.cri_limit))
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
        if self.cfg.commit_pose:
            pos[:, self._joint_ids] = q_dll
            vel[:, self._joint_ids] = self._qd_cmd
            view.set_dof_positions(pos, indices=asset._ALL_INDICES)
            view.set_dof_velocities(vel, indices=asset._ALL_INDICES)
            self._env.sim.forward()
        self._append_step_compare(q_base, q_dll, q_phys, qd_phys, dt)
        self._paint_prediction_error(q_dll, q_phys, self._qd_cmd, qd_phys)
        if cri_path and pos_phys is not None and vel_phys is not None:
            self._append_cri_compare(pos_phys, vel_phys, cri_path, dt)

    def _paint_prediction_error(
        self,
        q_pred: torch.Tensor,
        q_sim: torch.Tensor,
        qd_pred: torch.Tensor,
        qd_sim: torch.Tensor,
    ) -> None:
        """Flag a blue frame border while any |q| or |qd| error is at or above the threshold."""
        raw = os.environ.get("SFD_CRI_ERROR_TINT", "")
        if not raw:
            return
        try:
            threshold = float(raw)
        except ValueError:
            return
        q_over = float((q_pred[0] - q_sim[0]).abs().amax())
        qd_over = float((qd_pred[0] - qd_sim[0]).abs().amax())
        self._error_q_max = max(getattr(self, "_error_q_max", 0.0), q_over)
        self._error_qd_max = max(getattr(self, "_error_qd_max", 0.0), qd_over)
        hot = q_over >= threshold or qd_over >= threshold
        if hot:
            self._error_border_steps = getattr(self, "_error_border_steps", 0) + 1
        if hot != getattr(self, "_error_border", False):
            step = int(getattr(self, "_compare_step", 0))
            state = "on" if hot else "off"
            print(f"[INFO] prediction-error border {state} at step {step}", flush=True)
        self._error_border = hot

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
        self._append_joint_compare(path, step, dt, q_dll, q_phys, qd, qd_phys)
        self._append_batch_joints(path, step, dt, q_dll, q_phys, qd, qd_phys)

    def _append_joint_compare(
        self,
        path: str,
        step: int,
        dt: float,
        q_pred: torch.Tensor,
        q_sim: torch.Tensor,
        qd_pred: torch.Tensor,
        qd_sim: torch.Tensor,
    ) -> None:
        """Env 0, one row per joint. Simulation values are PhysX before the pose write.

        Predicted acceleration is ``(qd_pred - qd_start) / dt`` when this action
        stored the step's start velocity. The simulation acceleration is the
        same difference with the PhysX velocity.
        """
        joint_path = str(path) + ".joints.csv"
        names = list(self._joint_names)
        q_p = q_pred[0].detach().reshape(-1).float().cpu()
        q_s = q_sim[0].detach().reshape(-1).float().cpu()
        qd_p = qd_pred[0].detach().reshape(-1).float().cpu()
        qd_s = qd_sim[0].detach().reshape(-1).float().cpu()
        n = min(q_p.numel(), q_s.numel(), qd_p.numel(), qd_s.numel(), len(names))
        qd_start = getattr(self, "_qd_start", None)
        qdd_p = None
        qdd_s = None
        if isinstance(qd_start, torch.Tensor) and qd_start.shape[0] >= 1:
            step_dt = float(self._asset.data.cbf_dt()) if hasattr(self._asset.data, "cbf_dt") else float(dt)
            if step_dt > 0.0:
                origin = qd_start[0].detach().reshape(-1).float().cpu()
                width = min(n, origin.numel())
                qdd_p = (qd_p[:width] - origin[:width]) / step_dt
                qdd_s = (qd_s[:width] - origin[:width]) / step_dt
                n = width
        new_file = not os.path.exists(joint_path)
        with open(joint_path, "a", encoding="utf-8") as handle:
            if new_file:
                handle.write(
                    "step,t_s,joint,q_pred_rad,q_sim_rad,q_err_rad,"
                    "qd_pred_rad_s,qd_sim_rad_s,qd_err_rad_s,"
                    "qdd_pred_rad_s2,qdd_sim_rad_s2,qdd_err_rad_s2\n"
                )
            t_s = step * float(dt)
            for index in range(n):
                q_err = float(q_p[index] - q_s[index])
                qd_err = float(qd_p[index] - qd_s[index])
                if qdd_p is None or qdd_s is None:
                    qdd_pred_s, qdd_sim_s, qdd_err_s = "", "", ""
                else:
                    qdd_pred_s = f"{float(qdd_p[index]):.9e}"
                    qdd_sim_s = f"{float(qdd_s[index]):.9e}"
                    qdd_err_s = f"{float(qdd_p[index] - qdd_s[index]):.9e}"
                handle.write(
                    f"{step},{t_s:.6f},{names[index]},"
                    f"{float(q_p[index]):.9e},{float(q_s[index]):.9e},{q_err:.9e},"
                    f"{float(qd_p[index]):.9e},{float(qd_s[index]):.9e},{qd_err:.9e},"
                    f"{qdd_pred_s},{qdd_sim_s},{qdd_err_s}\n"
                )

    def _append_batch_joints(
        self,
        path: str,
        step: int,
        dt: float,
        q_pred: torch.Tensor,
        q_sim: torch.Tensor,
        qd_pred: torch.Tensor,
        qd_sim: torch.Tensor,
    ) -> None:
        """Every env, one row per joint, while the batch stays at or under 64.

        ``qdd_*`` is ``(qd_* - qd_start) / dt`` with the acceleration step
        ``cbf_dt``. That makes ``qdd_err = qd_err / dt``.
        """
        n_env = int(q_pred.shape[0])
        if n_env > 64:
            return
        names = list(self._joint_names)
        q_p = q_pred.detach().float().cpu()
        q_s = q_sim.detach().float().cpu()
        qd_p = qd_pred.detach().float().cpu()
        qd_s = qd_sim.detach().float().cpu()
        n_joint = min(q_p.shape[-1], q_s.shape[-1], qd_p.shape[-1], qd_s.shape[-1], len(names))
        qd_start = getattr(self, "_qd_start", None)
        qdd_p = None
        qdd_s = None
        if isinstance(qd_start, torch.Tensor) and qd_start.shape[0] == n_env:
            step_dt = float(self._asset.data.cbf_dt()) if hasattr(self._asset.data, "cbf_dt") else float(dt)
            if step_dt > 0.0:
                origin = qd_start.detach().float().cpu()
                width = min(n_joint, origin.shape[-1])
                qdd_p = (qd_p[:, :width] - origin[:, :width]) / step_dt
                qdd_s = (qd_s[:, :width] - origin[:, :width]) / step_dt
                n_joint = width
        ep_buf = getattr(self._env, "episode_length_buf", None)
        ep_len = ep_buf.detach().cpu() if isinstance(ep_buf, torch.Tensor) else None
        joint_path = str(path) + ".all_joints.csv"
        handle = getattr(self, "_batch_joint_handle", None)
        if handle is None or getattr(self, "_batch_joint_path", None) != joint_path:
            new_file = not os.path.exists(joint_path)
            os.makedirs(os.path.dirname(joint_path) or ".", exist_ok=True)
            handle = open(joint_path, "a", encoding="utf-8")
            if new_file:
                handle.write(
                    "env,ep_len,step,t_s,joint,q_pred_rad,q_sim_rad,q_err_rad,"
                    "qd_pred_rad_s,qd_sim_rad_s,qd_err_rad_s,"
                    "qdd_pred_rad_s2,qdd_sim_rad_s2,qdd_err_rad_s2\n"
                )
            self._batch_joint_handle = handle
            self._batch_joint_path = joint_path
        t_s = step * float(dt)
        lines: list[str] = []
        for env_index in range(n_env):
            ep_s = "" if ep_len is None else str(int(ep_len[env_index]))
            for index in range(n_joint):
                if qdd_p is None or qdd_s is None:
                    qdd_pred_s, qdd_sim_s, qdd_err_s = "", "", ""
                else:
                    qdd_pred_s = f"{float(qdd_p[env_index, index]):.8e}"
                    qdd_sim_s = f"{float(qdd_s[env_index, index]):.8e}"
                    qdd_err_s = f"{float(qdd_p[env_index, index] - qdd_s[env_index, index]):.8e}"
                lines.append(
                    f"{env_index},{ep_s},{step},{t_s:.6f},{names[index]},"
                    f"{float(q_p[env_index, index]):.8e},{float(q_s[env_index, index]):.8e},"
                    f"{float(q_p[env_index, index] - q_s[env_index, index]):.8e},"
                    f"{float(qd_p[env_index, index]):.8e},{float(qd_s[env_index, index]):.8e},"
                    f"{float(qd_p[env_index, index] - qd_s[env_index, index]):.8e},"
                    f"{qdd_pred_s},{qdd_sim_s},{qdd_err_s}\n"
                )
        handle.writelines(lines)
        handle.flush()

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
        if self.cfg.commit_pose or os.environ.get("SFD_CRI_STEP_COMPARE") or os.environ.get("SFD_CRI_ERROR_TINT"):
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
    """Realized joint-state CRI that rolls the arm back. Kept above ``cri_limit`` so tracking error does not cross it."""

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


class JointAccelerationCriFilterAction(JointVelocityCriFilterAction):
    """Joint acceleration realized as inverse-dynamics torque.

    The policy output is joint acceleration ``qdd`` in rad/s². The sent joint
    command is the torque of that acceleration at the step-start state:

    ``qd_end = clip(qd + qdd * dt, ±v_max)``
    ``qdd_sent = (qd_end - qd) / dt``
    ``tau = M(q) qdd_sent + C(q, qd) + G(q)``

    PhysX integrates the applied torque. The stored prediction is the
    inverse-dynamics step of that torque, ``qdd = M^{-1}(τ - C - G)``,
    ``qd_end = qd + qdd * dt``, ``q_end = q + qd_end * dt``. The joint
    position stop and the speed box are applied to the end velocity before
    the torque is built. PhysX keeps the pose it integrates.
    ``run_cri_filter`` is called with the library velocity QP off, at
    ``q_dll = q`` and ``u = qd_end``, so its forward is ``CRI(q_end, qd_end)``.
    When ``filter_enabled`` is on, the CBF-QP decision variable is that torque.
    ``∂CRI/∂τ`` is a forward difference of ``AtMotionState`` through
    ``qdd = M^{-1}(τ - C - G)``, and the minimum-norm change of ``τ`` stays
    inside the torque box. ``commit_pose`` is a separate write of ``q_end``.
    """

    cfg: "JointAccelerationCriFilterActionCfg"

    def __init__(self, cfg: "JointAccelerationCriFilterActionCfg", env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._q_start: torch.Tensor | None = None
        self._qd_start: torch.Tensor | None = None
        self._tau_cmd: torch.Tensor | None = None
        self._column_cache: torch.Tensor | None = None

    def _integrate_acceleration(
        self, qdd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """End velocity, DLL position, and the start state of this step.

        Joints outside this action keep their current velocity, so their
        contribution to the DLL state is a constant-velocity step.
        """
        data = self._asset.data
        q_f64, qd_f64 = data._cri_input_tensors()
        dt = float(data.cbf_dt())
        ids = self._joint_ids
        q_j = q_f64[:, ids].detach().clone()
        qd_j = qd_f64[:, ids].detach().clone()
        qd_end = qd_j + qdd.to(dtype=torch.float64) * dt
        if self._speed_limit is not None:
            limit = self._speed_limit.to(dtype=qd_end.dtype)
            qd_end = qd_end.clamp(-limit, limit)
        qd_end = qd_end.to(dtype=torch.float32)
        qd_used = qd_end.to(dtype=torch.float64)
        # Torque step: the solver advances the angle by the updated velocity.
        q_end = q_j + qd_used * dt
        q_dll_j = q_end - qd_used * dt

        q_dll = q_f64.detach().clone()
        qd_rl = qd_f64.detach().to(dtype=torch.float32).clone()
        q_start = q_f64.detach().clone()
        qd_start = qd_f64.detach().clone()
        q_dll[:, ids] = q_dll_j
        qd_rl[:, ids] = qd_end
        self._q_start = q_j
        self._qd_start = qd_j
        return q_dll, qd_rl, q_start, qd_start

    def _controlled_columns(self, n_dof: int) -> torch.Tensor:
        """Joint indices this action commands. A full-arm action is every column."""
        cached = self._column_cache
        if isinstance(cached, torch.Tensor):
            return cached
        ids = self._joint_ids
        if isinstance(ids, slice):
            columns = torch.arange(n_dof, device=self.device)
        else:
            columns = torch.as_tensor(list(ids), device=self.device, dtype=torch.long)
        self._column_cache = columns
        return columns

    def _full_speed_limit(self, n_dof: int) -> torch.Tensor | None:
        """Speed box on the full articulation. Joints this action does not command stay open."""
        if self._speed_limit is None:
            return None
        if int(self._speed_limit.shape[-1]) == n_dof:
            return self._speed_limit
        limit = torch.full((1, n_dof), float("inf"), device=self.device, dtype=self._speed_limit.dtype)
        limit[:, self._joint_ids] = self._speed_limit
        return limit

    def _full_effort_limit(self, n_dof: int) -> torch.Tensor | None:
        """Torque box on the full articulation. Joints this action does not command stay open."""
        if self._effort_limit is None:
            limits = self._asset.data.joint_effort_limits
            if not isinstance(limits, torch.Tensor) or int(limits.shape[-1]) < n_dof:
                return None
            return limits[:1, :n_dof].abs()
        if int(self._effort_limit.shape[-1]) == n_dof:
            return self._effort_limit
        limit = torch.full((1, n_dof), float("inf"), device=self.device, dtype=self._effort_limit.dtype)
        limit[:, self._joint_ids] = self._effort_limit
        return limit

    def _retarget_scaled_torque(
        self,
        qd_before: torch.Tensor,
        qd_cmd: torch.Tensor,
        qd_start: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        """Inverse dynamics of an end velocity the 0.1 cut replaced, inside the torque box."""
        changed = ~torch.isclose(qd_cmd, qd_before, rtol=1.0e-4, atol=1.0e-5).all(dim=-1)
        if not bool(changed.any()):
            return tau
        dt = float(self._asset.data.cbf_dt())
        qdd = (qd_cmd.to(dtype=qd_start.dtype) - qd_start) / dt
        mass, bias = self._asset.data._cbf_mass_bias(int(qdd.shape[-1]), qdd)
        rebuilt = bias + torch.bmm(mass, qdd.unsqueeze(-1)).squeeze(-1)
        lower, upper = self._asset.data._torque_box(int(qdd.shape[-1]), self._full_effort_limit(int(qdd.shape[-1])), rebuilt)
        rebuilt = torch.maximum(torch.minimum(rebuilt, upper), lower)
        return torch.where(changed.unsqueeze(-1), rebuilt, tau)

    def process_actions(self, actions: torch.Tensor):
        command_manager = getattr(self._env, "command_manager", None)
        if command_manager is not None and "ee_pose" in command_manager.active_terms:
            term = command_manager.get_term("ee_pose")
            advance = getattr(term, "advance_spline_step", None)
            if advance is not None:
                advance()
        super(JointVelocityCriFilterAction, self).process_actions(actions)
        enabled = bool(self.cfg.filter_enabled)
        self._tau_cmd = None
        # The library QP decides a joint velocity. This action keeps that QP off
        # and solves the same level set in joint torque.
        if bool(self._asset.data.cri_filter_enabled):
            self._asset.data.set_cri_filter_enabled(False)
        q_dll, qd_rl, q_start, qd_start = self._integrate_acceleration(self._processed_actions)
        if not enabled:
            # Certify the torque that will be sent. Aligning after a policy-command
            # forward would otherwise call AtMotionState again on the same batch.
            self._qd_cmd.copy_(qd_rl[:, self._joint_ids].to(dtype=self._qd_cmd.dtype))
            self._align_prediction_with_sent_torque(store_certificate=False)
            qd_sent = qd_rl.detach().clone()
            qd_sent[:, self._joint_ids] = self._qd_cmd.to(dtype=qd_sent.dtype)
            cri_pre, delta, qd_cmd = self._asset.data.apply_cri_filter(
                qd_sent,
                q_in=q_dll,
                q_start=q_start,
                qd_start=qd_start,
                solver_enabled=False,
            )
        else:
            cri_pre, delta, qd_cmd = self._asset.data.apply_cri_filter(
                qd_rl,
                q_in=q_dll,
                q_start=q_start,
                qd_start=qd_start,
                solver_enabled=False,
            )
        if enabled:
            n_dof = int(q_start.shape[-1])
            qdd = torch.zeros(self.num_envs, n_dof, device=self.device, dtype=torch.float64)
            qdd[:, self._joint_ids] = self._processed_actions.to(dtype=torch.float64)
            qd_cmd, tau = self._asset.data.project_torque_cbf(
                q_start,
                qd_start,
                qdd,
                self._controlled_columns(n_dof),
                self._full_speed_limit(n_dof),
                self._full_effort_limit(n_dof),
                float(self.cfg.cri_limit),
            )
            qd_before = qd_cmd
            delta = torch.linalg.norm((qd_cmd - qd_rl).reshape(qd_rl.shape[0], -1), dim=-1)
            cri_stored = self._asset.data._CRI_float.data
            if isinstance(cri_stored, torch.Tensor):
                cri_pre = cri_stored
        if enabled and bool(self.cfg.hard_scale_check):
            cri_pre, qd_cmd = self._asset.data.recheck_hard_scaled_cri(
                qd_cmd,
                limit=float(self.cfg.cri_limit),
                recompute=bool(self.cfg.hard_scale_recompute),
            )
            if bool(self.cfg.hard_scale_recompute):
                delta = torch.linalg.norm((qd_cmd - qd_rl).reshape(qd_rl.shape[0], -1), dim=-1)
            tau = self._retarget_scaled_torque(qd_before, qd_cmd, qd_start, tau)
        else:
            self._asset.data._write_hard_scaled_rows(
                torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            )
        if enabled:
            self._qd_cmd.copy_(qd_cmd[:, self._joint_ids].to(dtype=self._qd_cmd.dtype))
            self._tau_cmd = tau[:, self._joint_ids].to(dtype=self._qd_cmd.dtype)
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
        self._prev_entry_rollback.zero_()
        _mark_filtered_cri_over(
            self._env,
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            torch.zeros(self.num_envs, device=self.device),
        )

    def _dll_pose(self, q0: torch.Tensor, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """End pose ``q + qd_sent * dt`` of the sent torque step.

        ``dt`` from the physics step is not the certificate step.
        :meth:`~isaaclab.assets.articulation.articulation_data.ArticulationData.cbf_dt`
        is the step the DLL received. ``qd_sent`` already includes the start velocity.
        """
        del dt
        q_start = self._q_start
        qd_start = self._qd_start
        if q_start is None or qd_start is None or q_start.shape != q0.shape:
            return super()._dll_pose(q0, float(self._asset.data.cbf_dt()))
        step = float(self._asset.data.cbf_dt())
        qd_end = self._qd_cmd.to(dtype=q_start.dtype)
        q_sent = q_start + qd_end * step
        return q_start.to(dtype=q0.dtype), q_sent.to(dtype=q0.dtype)

    def _torque_for_sent_acceleration(self) -> torch.Tensor:
        """Inverse-dynamics torque of the sent end velocity, one row per articulation DOF.

        Commanded joints use ``qdd = (qd_end - qd_start) / dt``. Other joints stay at
        zero acceleration. ``M``, ``C``, and ``G`` are read at the step-start state.
        """
        n = int(self._asset.num_joints)
        qdd = torch.zeros(self.num_envs, n, device=self.device, dtype=torch.float32)
        qd_start = self._qd_start
        dt = float(self._asset.data.cbf_dt())
        if isinstance(qd_start, torch.Tensor) and dt > 0.0:
            qdd[:, self._joint_ids] = (self._qd_cmd - qd_start.to(dtype=self._qd_cmd.dtype)) / dt
        view = self._asset.root_physx_view
        mass = view.get_generalized_mass_matrices().to(device=qdd.device, dtype=qdd.dtype)
        coriolis = view.get_coriolis_and_centrifugal_compensation_forces().to(device=qdd.device, dtype=qdd.dtype)
        gravity = view.get_gravity_compensation_forces().to(device=qdd.device, dtype=qdd.dtype)
        if mass.shape[-1] < n or coriolis.shape[-1] < n or gravity.shape[-1] < n:
            raise RuntimeError(
                f"inverse dynamics DOF {n} does not match mass {tuple(mass.shape)} "
                f"coriolis {tuple(coriolis.shape)} gravity {tuple(gravity.shape)}"
            )
        # The joint block is the leading DOF block, as in the ITS measurement.
        mass = mass[:, :n, :n]
        coriolis = coriolis[:, :n]
        gravity = gravity[:, :n]
        return torch.bmm(mass, qdd.unsqueeze(-1)).squeeze(-1) + coriolis + gravity

    def _project_end_velocity(self, qd_end: torch.Tensor, q_start: torch.Tensor, dt: float) -> torch.Tensor:
        """End velocity whose step stays inside the speed box and the position stop.

        ``q_start + qd_end * dt`` is clamped to ``joint_pos_limits``. A start
        already outside the stop is pulled back at no more than the speed cap.
        """
        speed = None
        if self._speed_limit is not None:
            speed = self._speed_limit.to(dtype=qd_end.dtype, device=qd_end.device)
            qd_end = qd_end.clamp(-speed, speed)
        limits = self._asset.data.joint_pos_limits
        if not isinstance(limits, torch.Tensor) or limits.numel() == 0 or dt <= 0.0:
            return qd_end
        box = limits[:, self._joint_ids].to(device=qd_end.device, dtype=qd_end.dtype)
        qd_lo = (box[..., 0] - q_start) / dt
        qd_hi = (box[..., 1] - q_start) / dt
        if speed is None:
            low = torch.minimum(qd_lo, qd_hi)
            high = torch.maximum(qd_lo, qd_hi)
            return torch.maximum(torch.minimum(qd_end, high), low)
        low = torch.maximum(torch.minimum(qd_lo, qd_hi), -speed)
        high = torch.minimum(torch.maximum(qd_lo, qd_hi), speed)
        inside = low <= high
        above = q_start > box[..., 1]
        inward = torch.where(above, -speed.expand_as(qd_end), speed.expand_as(qd_end))
        held = torch.maximum(torch.minimum(qd_end, high), low)
        return torch.where(inside, held, inward)

    def _align_prediction_with_sent_torque(self, store_certificate: bool = True) -> torch.Tensor:
        """Arm torque that will be sent, and the prediction of that torque.

        The stored end velocity becomes ``qd_start + qdd * dt`` with
        ``qdd = M^{-1}(τ - C - G)`` of the clipped torque. Joint position and
        velocity in PhysX are left unchanged. ``store_certificate`` writes
        ``AtMotionState`` when that end velocity changed. The filter-off path
        leaves it false and forwards the sent command once.
        """
        dt = float(self._asset.data.cbf_dt())
        q_start = self._q_start
        qd_start = self._qd_start
        if (
            not isinstance(q_start, torch.Tensor)
            or not isinstance(qd_start, torch.Tensor)
            or q_start.shape != self._qd_cmd.shape
            or dt <= 0.0
        ):
            if self._tau_cmd is not None:
                return self._tau_cmd
            effort = self._torque_for_sent_acceleration()[:, self._joint_ids]
            if self._effort_limit is not None:
                effort = effort.clamp(-self._effort_limit, self._effort_limit)
            return effort

        qd_before = self._qd_cmd.detach()
        qd_target = self._project_end_velocity(qd_before.to(dtype=q_start.dtype), q_start, dt)
        n = int(self._asset.num_joints)
        qdd = torch.zeros(self.num_envs, n, device=self.device, dtype=q_start.dtype)
        qdd[:, self._joint_ids] = (qd_target - qd_start.to(dtype=q_start.dtype)) / dt
        mass, bias = self._asset.data._cbf_mass_bias(n, qdd)
        tau = bias + torch.bmm(mass, qdd.unsqueeze(-1)).squeeze(-1)
        lower, upper = self._asset.data._torque_box(n, self._full_effort_limit(n), tau)
        tau = torch.maximum(torch.minimum(tau, upper), lower)
        qdd = self._asset.data._qdd_of_torque(tau, mass, bias, self._controlled_columns(n))
        qd_pred = qd_start.to(dtype=qdd.dtype) + qdd[:, self._joint_ids] * dt
        changed = ~torch.isclose(
            qd_pred, qd_before.to(dtype=qd_pred.dtype), rtol=1.0e-4, atol=1.0e-5
        ).all(dim=-1)
        self._qd_cmd.copy_(qd_pred.to(dtype=self._qd_cmd.dtype))
        arm_tau = tau[:, self._joint_ids].to(dtype=self._qd_cmd.dtype)
        self._tau_cmd = arm_tau
        if store_certificate and bool(changed.any()):
            self._store_sent_step_certificate(q_start, qd_pred, dt)
        return arm_tau

    def _store_sent_step_certificate(self, q_start: torch.Tensor, qd_end: torch.Tensor, dt: float) -> None:
        """Store ``AtMotionState(q_sent, qd_end)`` of the torque that will be sent."""
        data = self._asset.data
        q_in, qd_in = data._cri_input_tensors()
        q_sent = q_in.clone()
        qd_sent = qd_in.clone()
        q_arm = q_start.to(dtype=q_sent.dtype) + qd_end.to(dtype=q_sent.dtype) * dt
        q_sent[:, self._joint_ids] = q_arm
        qd_sent[:, self._joint_ids] = qd_end.to(dtype=qd_sent.dtype)
        cri = data._forward_command_cri(q_sent, qd_sent)
        if isinstance(cri, torch.Tensor) and cri.numel() > 0:
            data._store_cri_output_buffers(cri)

    def apply_actions(self):
        """Send the torque whose inverse-dynamics step is the stored prediction.

        PhysX is not given that predicted pose. It integrates this torque.
        """
        if (not bool(self.cfg.filter_enabled)) and self._tau_cmd is not None:
            effort = self._tau_cmd
        else:
            effort = self._align_prediction_with_sent_torque()
        if self.cfg.commit_pose or os.environ.get("SFD_CRI_STEP_COMPARE") or os.environ.get("SFD_CRI_ERROR_TINT"):
            self._q_at_command = self._asset.data.joint_pos[:, self._joint_ids].clone()
        self._asset.set_joint_effort_target(effort, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        extras = super().reset(env_ids)
        self._q_start = None
        self._qd_start = None
        self._tau_cmd = None
        return extras


@configclass
class JointAccelerationCriFilterActionCfg(JointVelocityCriFilterActionCfg):
    """Configuration for :class:`JointAccelerationCriFilterAction`.

    ``scale`` is rad/s². ``30`` changes joint speed by the previous velocity
    scale, 2 rad/s, in one 1/15 s step. ``use_default_offset`` stays false so
    a default joint velocity is not added to the acceleration.
    """

    class_type: type[ActionTerm] = JointAccelerationCriFilterAction

    use_default_offset: bool = False
    """Keep the acceleration offset at zero. A default joint velocity is a different unit."""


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
        _sync_cri_rollback_limit(self._env, float(self.cfg.cri_limit))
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
    """Realized joint-state CRI that rolls the arm back. Kept above ``cri_limit`` so tracking error does not cross it."""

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
