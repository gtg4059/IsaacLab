# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module containing command generators for pose tracking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTrigTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_from_euler_xyz, quat_unique

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import UniformPoseCommandCfg, UniformPoseTrigCommandCfg


class UniformPoseCommand(CommandTerm):
    """Command generator for generating pose commands uniformly.

    The command generator generates poses by sampling positions uniformly within specified
    regions in cartesian space. For orientation, it samples uniformly the euler angles
    (roll-pitch-yaw) and converts them into quaternion representation (w, x, y, z).

    The position and orientation commands are generated in the base frame of the robot, and not the
    simulation world frame. This means that users need to handle the transformation from the
    base frame to the simulation world frame themselves.

    .. caution::

        Sampling orientations uniformly is not strictly the same as sampling euler angles uniformly.
        This is because rotations are defined by 3D non-Euclidean space, and the mapping
        from euler angles to rotations is not one-to-one.

    """

    cfg: UniformPoseCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: UniformPoseCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # extract the robot and body index for which the command is generated
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]

        # create buffers
        # -- commands: (x, y, z, qw, qx, qy, qz) in root frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 3] = 1.0
        self.pose_command_w = torch.zeros_like(self.pose_command_b)
        # -- metrics
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["orientation_error"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "UniformPoseCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """
        return self.pose_command_b

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        # transform command from base frame to simulation world frame
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.robot.data.root_pos_w,
            self.robot.data.root_quat_w,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        # compute the error
        pos_error, rot_error = compute_pose_error(
            self.pose_command_w[:, :3],
            self.pose_command_w[:, 3:],
            self.robot.data.body_pos_w[:, self.body_idx],
            self.robot.data.body_quat_w[:, self.body_idx],
        )
        self.metrics["position_error"] = torch.norm(pos_error, dim=-1)
        self.metrics["orientation_error"] = torch.norm(rot_error, dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        # sample new pose targets
        # -- position
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_x)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_y)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.pos_z)
        # -- orientation
        euler_angles = torch.zeros_like(self.pose_command_b[env_ids, :3])
        euler_angles[:, 0].uniform_(*self.cfg.ranges.roll)
        euler_angles[:, 1].uniform_(*self.cfg.ranges.pitch)
        euler_angles[:, 2].uniform_(*self.cfg.ranges.yaw)
        quat = quat_from_euler_xyz(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        # make sure the quaternion has real part as positive
        self.pose_command_b[env_ids, 3:] = quat_unique(quat) if self.cfg.make_quat_unique else quat

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first time
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                # -- goal pose
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                # -- current body pose
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # check if robot is initialized
        # note: this is needed in-case the robot is de-initialized. we can't access the data
        if not self.robot.is_initialized:
            return
        # update the markers
        # -- goal pose
        self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], self.pose_command_w[:, 3:])
        # -- current body pose
        body_link_pose_w = self.robot.data.body_link_pose_w[:, self.body_idx]
        self.current_pose_visualizer.visualize(body_link_pose_w[:, :3], body_link_pose_w[:, 3:7])


class UniformPoseTrigCommand(CommandTrigTerm):
    """Pose command generator that samples targets in polar coordinates (r, theta, z)."""

    cfg: UniformPoseTrigCommandCfg

    def __init__(self, cfg: UniformPoseTrigCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]
        if cfg.origin_body_name is None:
            self.origin_body_idx: int | None = None
        else:
            self.origin_body_idx = self.robot.find_bodies(cfg.origin_body_name)[0][0]
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 3] = 1.0
        self.pose_command_w = torch.zeros_like(self.pose_command_b)
        self.metrics["error"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        msg = "UniformPoseTrigCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        return msg

    @property
    def command(self) -> torch.Tensor:
        return self.pose_command_b

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if not self.cfg.keep_command_until_success:
            return super().reset(env_ids)
        if env_ids is None or isinstance(env_ids, slice):
            env_ids_t = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, torch.Tensor):
            env_ids_t = env_ids.to(device=self.device, dtype=torch.long)
        else:
            env_ids_t = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        keep = self._keep_failed_command(env_ids_t)
        resample_ids = env_ids_t[~keep]
        keep_ids = env_ids_t[keep]
        if resample_ids.numel() > 0:
            self.command_counter[resample_ids] = 0
            self._resample(resample_ids)
        if keep_ids.numel() > 0:
            self.time_left[keep_ids] = self.time_left[keep_ids].uniform_(*self.cfg.resampling_time_range)
        extras = {}
        for metric_name, metric_value in self.metrics.items():
            extras[metric_name] = torch.mean(metric_value[env_ids_t]).item()
            metric_value[env_ids_t] = 0.0
        return extras

    def _keep_failed_command(self, env_ids: torch.Tensor) -> torch.Tensor:
        """True when this reset is a timeout or OVF, and not a reach success.

        A disabled ``reach_success`` term counts as absent, so every reset
        resamples. CRI-F turns that term off after the one-shot phase.
        """
        keep = torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        term = getattr(self._env, "termination_manager", None)
        names = getattr(term, "active_terms", None)
        if term is None or names is None or "reach_success" not in names:
            return keep
        if not term.get_term_cfg("reach_success").params.get("enabled", True):
            return keep
        failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if "time_out" in names:
            failed |= term.get_term("time_out")
        if "OVF" in names:
            failed |= term.get_term("OVF")
        failed &= ~term.get_term("reach_success")
        return failed[env_ids]

    @property
    def origin_pos_w(self) -> torch.Tensor:
        if self.origin_body_idx is None:
            return self.robot.data.root_pos_w
        return self.robot.data.body_pos_w[:, self.origin_body_idx]

    @property
    def origin_quat_w(self) -> torch.Tensor:
        if self.origin_body_idx is None:
            return self.robot.data.root_quat_w
        return self.robot.data.body_quat_w[:, self.origin_body_idx]

    def _position_rejected(self, pos: torch.Tensor) -> torch.Tensor:
        """True where ``pos`` must be drawn again. Default accepts every sample."""
        return torch.zeros(pos.shape[0], dtype=torch.bool, device=pos.device)

    def _sample_position(self, count: int) -> torch.Tensor:
        """Sample ``(x, y, z)`` in the command frame after the range filters."""
        r = torch.empty(count, device=self.device)
        theta = torch.empty(count, device=self.device)
        z = torch.empty(count, device=self.device)
        r.uniform_(*self.cfg.ranges.pos_r)
        theta.uniform_(*self.cfg.ranges.pos_th)
        z.uniform_(*self.cfg.ranges.pos_z)
        exclude_r = self.cfg.ranges.exclude_pos_r
        exclude_z = self.cfg.ranges.exclude_pos_z
        if exclude_r is not None and exclude_z is not None:
            # Keep (r, theta); redraw z only while the sample is in the exclude box.
            pending = (
                (r >= exclude_r[0])
                & (r <= exclude_r[1])
                & (z >= exclude_z[0])
                & (z <= exclude_z[1])
            )
            for _ in range(32):
                if not pending.any():
                    break
                idx = pending.nonzero(as_tuple=False).squeeze(-1)
                z_new = torch.empty(idx.numel(), device=self.device)
                z_new.uniform_(*self.cfg.ranges.pos_z)
                z[idx] = z_new
                pending[idx] = (z_new >= exclude_z[0]) & (z_new <= exclude_z[1])

        max_norm = self.cfg.ranges.max_pos_norm
        if max_norm is not None:
            # Keep theta; redraw r and z while the sample is outside the origin-centered ball.
            pending = (r * r + z * z) > (max_norm * max_norm)
            for _ in range(32):
                if not pending.any():
                    break
                idx = pending.nonzero(as_tuple=False).squeeze(-1)
                r_new = torch.empty(idx.numel(), device=self.device)
                z_new = torch.empty(idx.numel(), device=self.device)
                r_new.uniform_(*self.cfg.ranges.pos_r)
                z_new.uniform_(*self.cfg.ranges.pos_z)
                r[idx] = r_new
                z[idx] = z_new
                pending[idx] = (r_new * r_new + z_new * z_new) > (max_norm * max_norm)

        return torch.stack((r * torch.cos(theta), r * torch.sin(theta), z), dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        pos = self._sample_position(len(env_ids))
        pending = self._position_rejected(pos)
        for _ in range(32):
            if not pending.any():
                break
            idx = pending.nonzero(as_tuple=False).squeeze(-1)
            pos[idx] = self._sample_position(idx.numel())
            pending[idx] = self._position_rejected(pos[idx])
        self.pose_command_b[env_ids, 0:3] = pos

        euler_angles = torch.zeros_like(self.pose_command_b[env_ids, :3])
        euler_angles[:, 0].uniform_(*self.cfg.ranges.roll)
        euler_angles[:, 1].uniform_(*self.cfg.ranges.pitch)
        euler_angles[:, 2].uniform_(*self.cfg.ranges.yaw)
        self.pose_command_b[env_ids, 3:] = quat_from_euler_xyz(
            euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2]
        )

    def _update_command(self):
        pass

    def _update_metrics(self):
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = combine_frame_transforms(
            self.origin_pos_w,
            self.origin_quat_w,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )
        pos_error, rot_error = compute_pose_error(
            self.pose_command_w[:, :3],
            self.pose_command_w[:, 3:],
            self.robot.data.body_pos_w[:, self.body_idx],
            self.robot.data.body_quat_w[:, self.body_idx],
        )
        self.metrics["error"] = torch.norm(pos_error + rot_error, dim=-1)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
                self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
            self.goal_pose_visualizer.set_visibility(True)
            self.current_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)
                self.current_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], self.pose_command_w[:, 3:])
        body_pose_w = self.robot.data.body_state_w[:, self.body_idx]
        self.current_pose_visualizer.visualize(body_pose_w[:, :3], body_pose_w[:, 3:7])
