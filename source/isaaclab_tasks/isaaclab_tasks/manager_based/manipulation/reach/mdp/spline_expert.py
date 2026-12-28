# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Mix short c-spline reaches into the polar pose command.

A fraction of the resets that draw a new target spawn the arm at a spline
start and set the target to that spline's end pose. Timeout and OVF keep
the target and put the arm back at that start. The expert observation
carries the current state, the path targets, the inverse-dynamics mass
and bias, a mask, and a hold flag. The actor does not read that group.

Until ``expert_closed_loop`` is set, the command is the sample at the
wall-clock step. After that, each control step takes the next sample. A
sample further ahead, at most ``expert_match_window`` later, replaces it
when that pose is within ``expert_match_limit`` and closer. The angle
target is the selected sample, one step behind the previous next-sample
target. Table ``qd``, ``qdd``, and ``tau`` keep the next-sample index.
When the arm is behind the schedule or off the schedule pose, the angle
target is at most two samples ahead of the nearest pose, and those three
targets become the catch-up velocity, acceleration, and torque toward that
nearer angle. The mask stays on until the episode resets. Past the last
command, the target is ``q_reach``, the joint angle at the end of the
path. ``qd = 0`` only after the arm is at ``q_reach``.
A rollback to the spawn pose selects sample 0 again.
The mask value is ``1 / path length`` so each path has the same weight in
the behavior-cloning average.

The expert vector is current ``q``, current ``qd``, target ``q``, target
``qd``, target ``qdd``, target ``tau``, the mask, a hold flag, the
joint-block mass matrix, and the Coriolis-plus-gravity bias.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseTrigCommandCfg
from isaaclab.envs.mdp.commands.pose_command import UniformPoseTrigCommand
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_unique, subtract_frame_transforms

from isaaclab_tasks.manager_based.manipulation.reach.spline_expert_table import expert_lambda, load_table

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

_ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
EXPERT_OBS_WIDTH = 80
EXPERT_MASK_INDEX = 36
EXPERT_HOLD_INDEX = 37
EXPERT_MASS_INDEX = 38
EXPERT_BIAS_INDEX = 74
# Late catch-up aims at most this many pose samples ahead of the nearest pose.
_CATCHUP_LEAD = 2


class SplineExpertPoseCommand(UniformPoseTrigCommand):
    """Polar pose command with a short-spline expert slice."""

    cfg: SplineExpertPoseCommandCfg

    def __init__(self, cfg: SplineExpertPoseCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.lambda_value = float(cfg.expert_lambda_max)
        self.ratio_value = float(cfg.expert_r_ref)
        self.num_paths = 0
        self._actions = None
        self._goals_ready = False
        self._scale_checked = False
        self._command_scale = 0.0
        self._expert_velocity_command = False
        fraction = float(cfg.expert_fraction)
        if fraction <= 0.0 and self._curriculum_fraction_on() <= 0.0:
            return
        table = load_table()
        device = self.device
        self._q0 = torch.as_tensor(table["q0"], device=device, dtype=torch.float32)
        self._qd0 = torch.as_tensor(table["qd0"], device=device, dtype=torch.float32)
        self._q_final = torch.as_tensor(table["q_final"], device=device, dtype=torch.float32)
        missing = [name for name in ("q", "qd", "qdd", "tau", "q_reach", "tau_reach") if name not in table.files]
        if missing:
            raise RuntimeError(
                "Expert table is missing "
                + ", ".join(missing)
                + ". Rebuild ur10_short_spline_expert.npz and fill tau."
            )
        self._q = torch.as_tensor(table["q"], device=device, dtype=torch.float32)
        self._qd = torch.as_tensor(table["qd"], device=device, dtype=torch.float32)
        self._qdd = torch.as_tensor(table["qdd"], device=device, dtype=torch.float32)
        self._tau = torch.as_tensor(table["tau"], device=device, dtype=torch.float32)
        self._q_reach = torch.as_tensor(table["q_reach"], device=device, dtype=torch.float32)
        self._tau_reach = torch.as_tensor(table["tau_reach"], device=device, dtype=torch.float32)
        self._actions = torch.as_tensor(table["actions"], device=device, dtype=torch.float32)
        self._lengths = torch.as_tensor(table["lengths"], device=device, dtype=torch.long)
        self._times = torch.as_tensor(table["times"], device=device, dtype=torch.float32)
        self._action_scale = float(table["action_scale"])
        self._command_scale = self._action_scale
        self._expert_velocity_command = False
        self._step_dt = float(table["step_dt"])
        self.num_paths = int(self._q0.shape[0])
        names = tuple(cfg.expert_joint_names)
        joint_ids, resolved = self.robot.find_joints(list(names), preserve_order=True)
        if len(joint_ids) != len(names) or self._q0.shape[-1] != len(names):
            raise RuntimeError(f"Expert joints {names} resolved to {resolved}.")
        self._arm_ids = torch.tensor(joint_ids, device=device, dtype=torch.long)
        self.path_id = torch.full((self.num_envs,), -1, device=device, dtype=torch.long)
        self.spline_step = torch.zeros(self.num_envs, device=device, dtype=torch.long)
        window = int(cfg.expert_window)
        self._ratios = torch.zeros(window, device=device)
        self._ratio_n = 0
        self._ratio_i = 0
        self.metrics["expert_lambda"] = torch.full((self.num_envs,), self.lambda_value, device=device)
        self.metrics["expert_ratio"] = torch.full((self.num_envs,), self.ratio_value, device=device)
        print(
            f"[INFO] Spline expert: {self.num_paths} paths, live fraction {fraction:.2f}."
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        env_ids_t = self._env_ids(env_ids)
        self._record_success_ratios(env_ids_t)
        # Timeout and OVF keep the command. Read that before the parent reset clears timers.
        if self._actions is not None and self.cfg.keep_command_until_success:
            keep = self._keep_failed_command(env_ids_t)
        else:
            keep = None
        extras = super().reset(env_ids)
        if self._actions is None:
            return extras
        if keep is not None and bool(keep.any()):
            self._restore_kept(env_ids_t[keep])
        self.spline_step[env_ids_t] = 0
        self._env.sim.forward()
        self.robot.update(self._env.physics_dt)
        extras["expert_lambda"] = self.lambda_value
        extras["expert_ratio"] = self.ratio_value
        return extras

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        if self._actions is None:
            return
        # The first sample is this timer, not a reset. Later samples also come through here.
        self._check_scale()
        self._ensure_goals()
        self._assign_new(self._env_ids(env_ids))
        self._env.sim.forward()
        self.robot.update(self._env.physics_dt)

    def advance_spline_step(self) -> None:
        """Count one environment step on envs that still follow a spline."""
        if self._actions is None or bool(self.cfg.expert_closed_loop):
            return
        active = self.path_id >= 0
        self.spline_step[active] += 1

    def pack_expert_obs(self) -> torch.Tensor:
        """Current state, path targets, inverse dynamics, mask, and hold. Shape ``(num_envs, 80)``."""
        out = torch.zeros(self.num_envs, EXPERT_OBS_WIDTH, device=self.device)
        if self._actions is None:
            return out
        self._check_scale()
        arm = self._arm_ids
        out[:, 0:6] = self.robot.data.joint_pos[:, arm]
        out[:, 6:12] = self.robot.data.joint_vel[:, arm]
        active = self.path_id >= 0
        if not bool(active.any()):
            return out
        if bool(self.cfg.expert_closed_loop):
            packed = self._closed_loop_command(active)
        else:
            packed = self._clock_command(active)
        mass, bias = self._arm_mass_bias()
        packed = self._catchup_if_late(active, packed, mass, bias)
        out[active, 12:18] = packed[0]
        out[active, 18:24] = packed[1]
        out[active, 24:30] = packed[2]
        out[active, 30:36] = packed[3]
        out[active, EXPERT_MASK_INDEX] = packed[4]
        out[active, EXPERT_HOLD_INDEX] = packed[5]
        out[active, EXPERT_MASS_INDEX:EXPERT_BIAS_INDEX] = mass[active].reshape(int(active.sum()), 36)
        out[active, EXPERT_BIAS_INDEX:EXPERT_OBS_WIDTH] = bias[active]
        return out

    def _arm_mass_bias(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Arm mass matrix and Coriolis-plus-gravity bias at the current joint state."""
        like = self.robot.data.joint_pos
        n = int(self.robot.num_joints)
        mass, bias = self.robot.data._cbf_mass_bias(n, like)
        arm = self._arm_ids
        return mass[:, arm][:, :, arm], bias[:, arm]

    def _clock_command(
        self, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Targets at the end of this wall-clock step. After the path, only ``q_reach``."""
        index = self.path_id[active]
        step = self.spline_step[active]
        length = self._lengths[index]
        pose = torch.minimum(step + 1, length)
        hold = step >= length
        angle = torch.minimum(step.clamp(min=0), length)
        q_now = self.robot.data.joint_pos[active][:, self._arm_ids]
        return self._targets_at(index, pose, hold, length, angle, q_now)

    def _targets_at(
        self,
        path: torch.Tensor,
        pose: torch.Tensor,
        hold: torch.Tensor,
        length: torch.Tensor,
        angle: torch.Tensor,
        q_now: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Path sample targets, or the reach hold.

        ``pose`` is the next sample. Table ``qd`` uses that sample. ``angle``
        is the selected sample, one step behind ``pose``. The angle target
        uses ``angle``, unless the arm is already at that pose. Then the
        angle target is the next sample so the first step can leave the start.
        ``qdd`` and ``tau`` stay on the command that leaves ``angle``.
        """
        cmd = torch.clamp(pose - 1, min=0)
        q_angle = self._q[path, angle]
        q_next = self._q[path, pose]
        at_angle = torch.linalg.norm(q_now - q_angle, dim=-1) <= self._sample_gap(path, angle)
        q_target = torch.where(at_angle.unsqueeze(-1), q_next, q_angle)
        qd_target = self._qd[path, pose]
        qdd_target = self._qdd[path, cmd]
        tau_target = self._tau[path, cmd]
        q_target = torch.where(hold.unsqueeze(-1), self._q_reach[path], q_target)
        qd_target = torch.where(hold.unsqueeze(-1), torch.zeros_like(qd_target), qd_target)
        qdd_target = torch.where(hold.unsqueeze(-1), torch.zeros_like(qdd_target), qdd_target)
        tau_target = torch.where(hold.unsqueeze(-1), self._tau_reach[path], tau_target)
        mask = torch.ones(path.shape[0], device=self.device, dtype=q_target.dtype)
        if bool(self.cfg.expert_path_balance):
            mask = mask / length.to(dtype=q_target.dtype).clamp(min=1)
        return q_target, qd_target, qdd_target, tau_target, mask, hold.to(dtype=q_target.dtype)

    def _sample_gap(self, path: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        """Joint L2 between this pose sample and the neighbor toward the start."""
        prev = torch.clamp(sample - 1, min=0)
        nxt = torch.minimum(sample + 1, self._lengths[path])
        other = torch.where(sample > 0, prev, nxt)
        return torch.linalg.norm(self._q[path, sample] - self._q[path, other], dim=-1).clamp(min=1.0e-4)

    def _nearest_pose(
        self, path: torch.Tensor, q_now: torch.Tensor, length: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Nearest pose-sample index and its joint L2 on each path."""
        sample = torch.arange(self._q.shape[1], device=self.device)
        valid = sample.unsqueeze(0) <= length.unsqueeze(1)
        dist = torch.linalg.norm(self._q[path] - q_now.unsqueeze(1), dim=-1)
        dist = torch.where(valid, dist, torch.full_like(dist, 1.0e9))
        nearest = dist.argmin(dim=1)
        nearest_dist = dist.gather(1, nearest.unsqueeze(1)).squeeze(1)
        return nearest, nearest_dist

    def _speed_limit_row(self, like: torch.Tensor) -> torch.Tensor:
        """Per-joint speed cap for catch-up. Falls back to the command scale."""
        limit = getattr(self, "_expert_speed_limit", None)
        if isinstance(limit, torch.Tensor) and int(limit.numel()) == like.shape[-1]:
            return limit.to(device=like.device, dtype=like.dtype).reshape(1, -1)
        scale = float(self._command_scale) if float(self._command_scale) > 0.0 else 2.0
        return torch.full_like(like, scale)

    def _catchup_if_late(
        self,
        active: torch.Tensor,
        packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        mass: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """When late, aim at most two samples ahead of the nearest pose and pack catch-up rates."""
        q_target, qd_target, qdd_target, tau_target, mask, hold = packed
        env_ids = active.nonzero(as_tuple=False).flatten()
        path = self.path_id[env_ids]
        length = self._lengths[path]
        q_now = self.robot.data.joint_pos[env_ids][:, self._arm_ids]
        qd_now = self.robot.data.joint_vel[env_ids][:, self._arm_ids]
        hold_on = hold > 0.5
        if bool(self.cfg.expert_closed_loop):
            # Closed-loop packing already wrote chosen+1 into spline_step.
            floor = torch.where(hold_on, length, (self.spline_step[env_ids] - 1).clamp(min=0))
            floor = torch.minimum(floor, length)
        else:
            floor = torch.minimum(self.spline_step[env_ids].clamp(min=0), length)
        nearest, _ = self._nearest_pose(path, q_now, length)
        sched = self._q[path, floor]
        late = (nearest < floor) | (
            torch.linalg.norm(q_now - sched, dim=-1) > self._sample_gap(path, floor)
        )
        reach_gap = torch.linalg.norm(q_now - self._q_reach[path], dim=-1)
        hold_late = hold_on & (reach_gap > 0.05)
        use_catch = late | hold_late
        at_floor = torch.linalg.norm(q_now - sched, dim=-1) <= self._sample_gap(path, floor)
        next_idx = torch.minimum(floor + 1, length)
        current_idx = torch.where(hold_on, length, torch.where(at_floor, next_idx, floor))
        catch_idx = torch.minimum(current_idx, torch.minimum(nearest + _CATCHUP_LEAD, length))
        q_catch = self._q[path, catch_idx]
        q_target = torch.where(use_catch.unsqueeze(-1), q_catch, q_target)
        step_dt = float(self._step_dt)
        limit = self._speed_limit_row(q_now)
        qd_catch = ((q_target - q_now) / step_dt).clamp(-limit, limit)
        qdd_catch = (qd_catch - qd_now) / step_dt
        qdd_lim = float(self._action_scale)
        qdd_catch = qdd_catch.clamp(-qdd_lim, qdd_lim)
        tau_catch = torch.bmm(mass[env_ids], qdd_catch.unsqueeze(-1)).squeeze(-1) + bias[env_ids]
        qd_target = torch.where(use_catch.unsqueeze(-1), qd_catch, qd_target)
        qdd_target = torch.where(use_catch.unsqueeze(-1), qdd_catch, qdd_target)
        tau_target = torch.where(use_catch.unsqueeze(-1), tau_catch, tau_target)
        hold = torch.where(hold_late, torch.zeros_like(hold), hold)
        return q_target, qd_target, qdd_target, tau_target, mask, hold

    def rewind_spline_step(self, env_ids: torch.Tensor) -> None:
        """The arm is back at the stored start. The next expert sample is 0."""
        if self._actions is None or env_ids.numel() == 0:
            return
        self.spline_step[env_ids] = 0

    def _closed_loop_command(
        self, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Angle target at the selected sample. Table rates stay on the next sample."""
        env_ids = active.nonzero(as_tuple=False).flatten()
        path = self.path_id[env_ids]
        issued = self.spline_step[env_ids]
        length = self._lengths[path]
        q_now = self.robot.data.joint_pos[env_ids][:, self._arm_ids]
        qd_now = self.robot.data.joint_vel[env_ids][:, self._arm_ids]
        window = int(self.cfg.expert_match_window)
        step_dt = float(self._step_dt)
        floor = torch.minimum(issued.clamp(min=0), length)
        window_distance = torch.empty((env_ids.shape[0], window), device=self.device)
        for offset in range(window):
            idx = torch.minimum(floor + offset, length)
            q_ref = self._q[path, idx]
            qd_ref = self._qd[path, idx]
            dist = torch.linalg.norm(q_now - q_ref, dim=-1)
            dist = dist + torch.linalg.norm((qd_now - qd_ref) * step_dt, dim=-1)
            window_distance[:, offset] = dist
        chosen = select_time_aligned_sample(
            floor, length, window_distance, float(self.cfg.expert_match_limit)
        )
        hold = chosen >= length
        self.spline_step[env_ids] = torch.where(hold, length, chosen + 1)
        pose = torch.minimum(chosen + 1, length)
        return self._targets_at(path, pose, hold, length, chosen, q_now)

    def refresh_lambda(self) -> tuple[float, float]:
        """Median reach-time ratio over the stored window, then the expert weight."""
        if self._actions is None or self._ratio_n <= 0:
            self.lambda_value = float(self.cfg.expert_lambda_max)
            self.ratio_value = float(self.cfg.expert_r_ref)
            return self.lambda_value, self.ratio_value
        sample = self._ratios if self._ratio_n >= self._ratios.shape[0] else self._ratios[: self._ratio_n]
        ratio = float(sample.median())
        lam = expert_lambda(
            ratio,
            float(self.cfg.expert_r_ref),
            float(self.cfg.expert_lambda_max),
            float(self.cfg.expert_lambda_min),
        )
        self.lambda_value = lam
        self.ratio_value = ratio
        return lam, ratio

    def _update_metrics(self):
        super()._update_metrics()
        if "expert_lambda" not in self.metrics:
            return
        self.metrics["expert_lambda"][:] = self.lambda_value
        self.metrics["expert_ratio"][:] = self.ratio_value

    def _env_ids(self, env_ids: Sequence[int] | None) -> torch.Tensor:
        if env_ids is None or isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device)
        if isinstance(env_ids, torch.Tensor):
            return env_ids.to(device=self.device, dtype=torch.long)
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

    def _record_success_ratios(self, env_ids: torch.Tensor) -> None:
        if self._actions is None or env_ids.numel() == 0:
            return
        term = getattr(self._env, "termination_manager", None)
        names = getattr(term, "active_terms", None)
        if term is None or names is None or "reach_success" not in names:
            return
        if not term.get_term_cfg("reach_success").params.get("enabled", True):
            return
        success = term.get_term("reach_success")[env_ids]
        index = self.path_id[env_ids]
        steps = self._env.episode_length_buf[env_ids]
        select = success & (index >= 0) & (steps > 0)
        if not bool(select.any()):
            return
        duration = steps[select].to(dtype=torch.float32) * float(self._env.step_dt)
        ratio = duration / self._times[index[select]].clamp(min=1.0e-6)
        self._push_ratios(ratio)

    def _push_ratios(self, ratio: torch.Tensor) -> None:
        values = ratio.detach().flatten()
        window = int(self._ratios.shape[0])
        if values.numel() >= window:
            self._ratios.copy_(values[-window:])
            self._ratio_n = window
            self._ratio_i = 0
            return
        slots = (torch.arange(values.numel(), device=self.device) + self._ratio_i) % window
        self._ratios[slots] = values
        self._ratio_i = int((self._ratio_i + values.numel()) % window)
        self._ratio_n = min(window, self._ratio_n + int(values.numel()))

    def _assign_new(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        self.path_id[env_ids] = -1
        self.spline_step[env_ids] = 0
        pick = torch.rand(env_ids.numel(), device=self.device) < float(self.cfg.expert_fraction)
        chosen = env_ids[pick]
        if chosen.numel() == 0:
            return
        index = torch.randint(0, self.num_paths, (chosen.numel(),), device=self.device)
        self.path_id[chosen] = index
        self.pose_command_b[chosen] = self._goal_pose[index]
        self._write_arm(chosen, self._q0[index], self._qd0[index], store_spawn=True)

    def _restore_kept(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        index = self.path_id[env_ids]
        active = index >= 0
        chosen = env_ids[active]
        if chosen.numel() == 0:
            return
        kept = index[active]
        self._write_arm(chosen, self._q0[kept], self._qd0[kept], store_spawn=True)

    def _write_arm(self, env_ids: torch.Tensor, position: torch.Tensor, velocity: torch.Tensor, store_spawn: bool) -> None:
        asset = self.robot
        joint_pos = asset.data.joint_pos[env_ids].clone()
        joint_vel = asset.data.joint_vel[env_ids].clone()
        limits = asset.data.soft_joint_pos_limits[env_ids][:, self._arm_ids]
        joint_pos[:, self._arm_ids] = position.clamp(limits[..., 0], limits[..., 1])
        joint_vel[:, self._arm_ids] = velocity
        vel_limits = asset.data.soft_joint_vel_limits[env_ids]
        joint_vel = joint_vel.clamp(-vel_limits, vel_limits)
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        asset.set_joint_position_target(joint_pos, env_ids=env_ids)
        asset.set_joint_velocity_target(joint_vel, env_ids=env_ids)
        if not store_spawn:
            return
        if not hasattr(self._env, "_reach_spawn_joint_pos"):
            self._env._reach_spawn_joint_pos = asset.data.default_joint_pos.clone()
            self._env._reach_spawn_joint_vel = asset.data.default_joint_vel.clone()
        self._env._reach_spawn_joint_pos[env_ids] = joint_pos
        self._env._reach_spawn_joint_vel[env_ids] = joint_vel

    def _ensure_goals(self) -> None:
        if self._goals_ready:
            return
        asset = self.robot
        saved_pos = asset.data.joint_pos.clone()
        saved_vel = asset.data.joint_vel.clone()
        goals = []
        n = int(self._q_final.shape[0])
        for start in range(0, n, self.num_envs):
            count = min(self.num_envs, n - start)
            env_ids = torch.arange(count, device=self.device)
            zeros = torch.zeros(count, self._q_final.shape[-1], device=self.device)
            self._write_arm(env_ids, self._q_final[start : start + count], zeros, store_spawn=False)
            self._env.sim.forward()
            asset.update(self._env.physics_dt)
            ee = asset.data.body_pose_w[env_ids, self.body_idx]
            pos_b, quat_b = subtract_frame_transforms(
                self.origin_pos_w[env_ids],
                self.origin_quat_w[env_ids],
                ee[:, 0:3],
                ee[:, 3:7],
            )
            goals.append(torch.cat((pos_b, quat_unique(quat_b)), dim=-1))
        self._goal_pose = torch.cat(goals, dim=0)
        asset.write_joint_state_to_sim(saved_pos, saved_vel)
        asset.set_joint_position_target(saved_pos)
        asset.set_joint_velocity_target(saved_vel)
        self._goals_ready = True

    def _curriculum_fraction_on(self) -> float:
        """Share the BC curriculum will write at its switch. 0 when that term is absent."""
        curriculum = getattr(getattr(self._env, "cfg", None), "curriculum", None)
        term = getattr(curriculum, "expert_bc_enable", None) if curriculum is not None else None
        params = getattr(term, "params", None) if term is not None else None
        if not isinstance(params, dict):
            return 0.0
        return float(params.get("fraction_on", 0.0))

    def _check_scale(self) -> None:
        if self._scale_checked:
            return
        action = self._env.action_manager.get_term("arm_action")
        scale = float(action.cfg.scale)
        self._command_scale = scale
        # Velocity commands are rad/s. The table scale is the acceleration plant.
        self._expert_velocity_command = type(action).__name__ == "JointVelocityCriFilterAction"
        if not self._expert_velocity_command and abs(scale - self._action_scale) > 1.0e-5:
            raise RuntimeError(f"Expert action scale is {self._action_scale}, the action uses {scale}.")
        step_dt = float(self._env.step_dt)
        if abs(step_dt - self._step_dt) > 1.0e-5:
            raise RuntimeError(f"Expert step is {self._step_dt:.6f} s, the environment step is {step_dt:.6f} s.")
        limit = getattr(action, "_speed_limit", None)
        if isinstance(limit, torch.Tensor):
            self._expert_speed_limit = limit.reshape(-1).to(device=self.device, dtype=torch.float32)
        else:
            self._expert_speed_limit = None
        self._scale_checked = True


def select_time_aligned_sample(
    issued: torch.Tensor,
    length: torch.Tensor,
    window_distance: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Pose-sample index whose acceleration is the expert target this step.

    ``issued`` is the sample this step must reach. It is 0 when the episode
    starts and after a rollback. Otherwise it is one past the sample used at
    the previous step. ``length`` is the number of acceleration commands.
    Pose samples are ``0`` through ``length``. Column ``k`` of
    ``window_distance`` is the joint distance of pose ``min(issued + k, length)``.

    The result is ``min(issued, length)`` when every candidate is beyond
    ``limit``. A later column is used only when its distance is within
    ``limit`` and smaller than the candidates before it.
    """
    floor = torch.minimum(issued.clamp(min=0), length)
    chosen = floor.clone()
    best = torch.full(issued.shape, float("inf"), device=issued.device, dtype=window_distance.dtype)
    accepted = torch.zeros(issued.shape, dtype=torch.bool, device=issued.device)
    for offset in range(window_distance.shape[1]):
        idx = torch.minimum(floor + offset, length)
        dist = window_distance[:, offset]
        take = (dist <= limit) & (dist < best)
        best = torch.where(take, dist, best)
        chosen = torch.where(take, idx, chosen)
        accepted = accepted | take
    return torch.where(accepted, chosen, floor)


def spline_expert_target(env: ManagerBasedEnv, command_name: str = "ee_pose") -> torch.Tensor:
    """Expert state, path targets, inverse dynamics, mask, and hold. Zeros when this command has no spline table."""
    term = env.command_manager.get_term(command_name)
    pack = getattr(term, "pack_expert_obs", None)
    if pack is None:
        return torch.zeros(env.num_envs, EXPERT_OBS_WIDTH, device=env.device)
    return pack()


@configclass
class SplineExpertPoseCommandCfg(UniformPoseTrigCommandCfg):
    """Polar pose command that can replace some new targets with a short c-spline."""

    class_type: type = SplineExpertPoseCommand
    expert_fraction: float = 0.0
    """Share of newly sampled commands that spawn a short c-spline. Defaults to 0."""

    expert_lambda_max: float = 1.0
    """Expert loss weight when the reach-time ratio is at or above ``expert_r_ref``."""

    expert_lambda_min: float = 0.05
    """Expert loss weight kept when the scheduled weight would fall below this."""

    expert_r_ref: float = 3.616
    """Policy-time / spline-time ratio that keeps the full expert weight."""

    expert_window: int = 256
    """Successful expert reaches kept for the median ratio."""

    expert_joint_names: tuple[str, ...] = _ARM_JOINTS
    """Arm joints, in the order of the expert table columns."""

    expert_closed_loop: bool = False
    """Follow the next c-spline sample each control step. Defaults to the wall clock."""

    expert_path_balance: bool = False
    """Weight each path equally in the behavior-cloning average."""

    expert_match_window: int = 16
    """Later samples that can replace the scheduled sample when they are closer and within the limit."""

    expert_match_limit: float = 0.50
    """On-path limit of joint L2 plus velocity L2 times the step, in rad."""
