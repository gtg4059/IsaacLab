# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for the reach task."""

from __future__ import annotations

import math

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def command_origin_pose_w(
    env: ManagerBasedEnv, command_name: str, asset: Articulation
) -> tuple[torch.Tensor, torch.Tensor]:
    """World pose of the command frame (``origin_body_name``, else articulation root)."""
    term = env.command_manager.get_term(command_name)
    origin_pos = getattr(term, "origin_pos_w", None)
    origin_quat = getattr(term, "origin_quat_w", None)
    if origin_pos is not None and origin_quat is not None:
        return origin_pos, origin_quat
    return asset.data.root_pos_w, asset.data.root_quat_w


def ee_pose_error_to_command(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Pose error between EE and target command in the robot base frame (6D: pos + axis-angle)."""
    asset: Articulation = env.scene[asset_cfg.name]

    origin_pos_w, origin_quat_w = command_origin_pose_w(env, command_name, asset)
    ee_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids[0]]
    ee_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(origin_pos_w, origin_quat_w, ee_pos_w, ee_quat_w)

    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_quat_b = command[:, 3:7]

    pos_error = des_pos_b - ee_pos_b
    quat_error = math_utils.quat_mul(des_quat_b, math_utils.quat_inv(ee_quat_b))
    axis_angle_error = math_utils.axis_angle_from_quat(quat_error)

    return torch.cat([pos_error, axis_angle_error], dim=-1)


# Child link of each UR10 revolute joint, then the fixed EE frame.
UR10_ARM_LINK_NAMES: tuple[str, ...] = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "ee_link",
)


def link_lin_vel_b(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear velocity of each selected link in the command origin frame.

    Shape is ``(num_envs, num_bodies * 3)``. Body order follows ``asset_cfg.body_names``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_w = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids]
    _, origin_quat_w = command_origin_pose_w(env, command_name, asset)
    num_envs, num_bodies, _ = lin_vel_w.shape
    origin_quat_w = origin_quat_w.unsqueeze(1).expand(num_envs, num_bodies, 4)
    lin_vel_b = math_utils.quat_apply_inverse(origin_quat_w, lin_vel_w)
    return lin_vel_b.reshape(num_envs, num_bodies * 3)


# Revolute joints of the UR10, in kinematic order. Each pairs with the child link below.
UR10_SIMPNET_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
# Child link of each joint above. The fixed EE frame is not a SIMPNet node.
UR10_SIMPNET_LINK_NAMES: tuple[str, ...] = UR10_ARM_LINK_NAMES[:6]

_SIMPNET_OBSTACLE_NAMES: tuple[str, ...] = ("obstacle_0", "obstacle_1", "obstacle_2")
# Horizontal radius and height of each box. Yaw offsets are measured from the
# direction opposite the target, in steps of 120 deg.
SIMPNET_OBSTACLE_RADIUS: tuple[float, float, float] = (0.519, 0.696, 0.853)
SIMPNET_OBSTACLE_Z: tuple[float, float, float] = (0.38, 0.65, 0.50)
SIMPNET_OBSTACLE_YAW_OFFSET: tuple[float, float, float] = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
SIMPNET_OBSTACLE_SIZE: tuple[float, float, float] = (0.12, 0.12, 0.30)
# Minimum gap between the target point and the nearest box surface.
SIMPNET_TARGET_CLEARANCE: float = 0.15
# Base, then each arm link out to the EE. Tubes between these frames are the collision hull.
SIMPNET_COLLISION_LINKS: tuple[str, ...] = ("base_link",) + UR10_ARM_LINK_NAMES
# Radius of the tube around each link segment, in metres.
SIMPNET_ARM_RADIUS: float = 0.08
_SIMPNET_ARM_SAMPLES: int = 8


def simpnet_node_features(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Per-joint SIMPNet features in the command origin frame. Shape ``(num_envs, 66)``.

    Six joints, 11 values each: link position, commanded EE position, L1 and L2
    distance to that position, joint angle, a zero joint goal, and ``|q|``. The
    reach command is a Cartesian pose, so the joint goal is 0.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    origin_pos_w, origin_quat_w = command_origin_pose_w(env, command_name, asset)
    body_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids]
    num_envs, num_nodes, _ = body_pos_w.shape
    delta_w = body_pos_w - origin_pos_w.unsqueeze(1)
    origin_quat = origin_quat_w.unsqueeze(1).expand(num_envs, num_nodes, 4)
    x_t = math_utils.quat_apply_inverse(origin_quat, delta_w)

    command = env.command_manager.get_command(command_name)
    x_goal = command[:, :3].unsqueeze(1).expand(num_envs, num_nodes, 3)
    delta_b = x_goal - x_t
    l1 = delta_b.abs().sum(dim=-1, keepdim=True)
    l2 = torch.linalg.norm(delta_b, dim=-1, keepdim=True)

    q_t = asset.data.joint_pos[:, asset_cfg.joint_ids].unsqueeze(-1)
    if q_t.shape[1] != num_nodes:
        raise RuntimeError(
            f"SIMPNet expects one joint angle per link, got {q_t.shape[1]} joints and {num_nodes} links."
        )
    q_goal = torch.zeros_like(q_t)
    features = torch.cat((x_t, x_goal, l1, l2, q_t, q_goal, q_t.abs()), dim=-1)
    return features.reshape(num_envs, num_nodes * 11)


def simpnet_obstacle_centers_b(command_xy: torch.Tensor) -> torch.Tensor:
    """Box centres in the command frame. Shape ``(num_envs, 3, 3)``.

    The yaw origin is the horizontal direction opposite the target. The three
    boxes sit on that ray and at +120 deg and +240 deg, each at its own radius
    and height.
    """
    radius = command_xy.new_tensor(SIMPNET_OBSTACLE_RADIUS)
    height = command_xy.new_tensor(SIMPNET_OBSTACLE_Z)
    offset = command_xy.new_tensor(SIMPNET_OBSTACLE_YAW_OFFSET)
    reference = torch.atan2(command_xy[:, 1], command_xy[:, 0]) + math.pi
    yaw = reference.unsqueeze(1) + offset
    return torch.stack((radius * torch.cos(yaw), radius * torch.sin(yaw), height.expand_as(yaw)), dim=-1)


def _sync_simpnet_obstacle_visuals(
    env: ManagerBasedEnv,
    command_name: str,
    command_xy: torch.Tensor,
    centers_b: torch.Tensor,
    asset: Articulation,
) -> None:
    """Move the visual boxes of environments whose target heading changed.

    One changed target used to rewrite every environment, because the USD pose
    write had no index. Only the changed rows are written now.
    """
    if getattr(env, "_simpnet_visuals_disabled", False):
        return
    if not getattr(getattr(env, "sim", None), "is_playing", lambda: False)():
        return
    cached = getattr(env, "_simpnet_obstacle_xy", None)
    changed_ids = None
    if cached is not None and cached.shape == command_xy.shape:
        if torch.equal(cached, command_xy):
            return
        changed_ids = (cached != command_xy).any(dim=-1).nonzero(as_tuple=False).flatten()
        if changed_ids.numel() == 0:
            return

    views = getattr(env, "_simpnet_obstacle_views", None)
    if views is None:
        try:
            from isaaclab.sim.views import XformPrimView

            views = []
            inverses = []
            for name in _SIMPNET_OBSTACLE_NAMES:
                prim_path = getattr(env.cfg.scene, name).prim_path
                # Visual-only cubes are drawn from the USD transform. Fabric writes alone
                # leave the viewport on the spawn pose, so a new target can sit on a box.
                view = XformPrimView(
                    prim_path,
                    device=str(env.device),
                    validate_xform_ops=False,
                    sync_usd_on_fabric_write=True,
                )
                env_index = []
                for prim in view._prims:
                    part = next(token for token in prim.GetPath().pathString.split("/") if token.startswith("env_"))
                    env_index.append(int(part.removeprefix("env_")))
                order = torch.tensor(env_index, device=env.device, dtype=torch.long)
                if order.numel() != env.num_envs:
                    raise RuntimeError(
                        f"{prim_path} matched {order.numel()} prims, expected {env.num_envs}."
                    )
                inverse = torch.empty(env.num_envs, device=env.device, dtype=torch.long)
                inverse[order] = torch.arange(order.numel(), device=env.device)
                views.append(view)
                inverses.append(inverse)
        except Exception as exc:
            env._simpnet_visuals_disabled = True
            print(f"[WARN] SIMPNet obstacle visuals were not updated: {exc}")
            return
        env._simpnet_obstacle_views = views
        env._simpnet_obstacle_inverse = inverses

    if changed_ids is None:
        changed_ids = torch.arange(command_xy.shape[0], device=command_xy.device)
    origin_pos_w, origin_quat_w = command_origin_pose_w(env, command_name, asset)
    centers = centers_b[changed_ids]
    count, num_obstacles, _ = centers.shape
    origin_quat = origin_quat_w[changed_ids].unsqueeze(1).expand(count, num_obstacles, 4)
    world = origin_pos_w[changed_ids].unsqueeze(1) + math_utils.quat_apply(origin_quat, centers)
    for index, view in enumerate(env._simpnet_obstacle_views):
        view.set_world_poses(
            positions=world[:, index].contiguous(),
            indices=env._simpnet_obstacle_inverse[index][changed_ids],
        )
    if cached is None or cached.shape != command_xy.shape:
        env._simpnet_obstacle_xy = command_xy.detach().clone()
    else:
        cached[changed_ids] = command_xy[changed_ids]


def simpnet_target_obstacle_distance(target_b: torch.Tensor) -> torch.Tensor:
    """Distance from each target to the nearest box surface. Shape ``(num_envs,)``.

    Boxes stay axis-aligned in the command frame and move with the target
    heading. A point inside a box has distance 0.
    """
    centers = simpnet_obstacle_centers_b(target_b[:, :2])
    half = target_b.new_tensor(SIMPNET_OBSTACLE_SIZE) * 0.5
    outside = (target_b.unsqueeze(1) - centers).abs() - half
    return torch.linalg.norm(outside.clamp(min=0.0), dim=-1).min(dim=-1).values


def simpnet_target_too_close(
    target_b: torch.Tensor, clearance: float = SIMPNET_TARGET_CLEARANCE
) -> torch.Tensor:
    """True where the target is closer than ``clearance`` metres to a box."""
    return simpnet_target_obstacle_distance(target_b) < clearance


def simpnet_arm_sample_points(link_pos_b: torch.Tensor) -> torch.Tensor:
    """Points along each link segment. Shape ``(num_envs, num_segments * samples, 3)``."""
    count = _SIMPNET_ARM_SAMPLES
    weights = torch.linspace(0.0, 1.0, count, device=link_pos_b.device, dtype=link_pos_b.dtype)
    start = link_pos_b[:, :-1, None, :]
    end = link_pos_b[:, 1:, None, :]
    samples = start * (1.0 - weights.view(1, 1, -1, 1)) + end * weights.view(1, 1, -1, 1)
    return samples.reshape(link_pos_b.shape[0], -1, 3)


def simpnet_points_hit_obstacles(
    points_b: torch.Tensor,
    command_xy: torch.Tensor,
    radius: float = SIMPNET_ARM_RADIUS,
) -> torch.Tensor:
    """True where any sample is within ``radius`` of a box, or inside one.

    ``points_b`` is ``(num_envs, num_points, 3)`` in the command frame.
    ``command_xy`` is ``(num_envs, 2)``.
    """
    centers = simpnet_obstacle_centers_b(command_xy)
    half = points_b.new_tensor(SIMPNET_OBSTACLE_SIZE) * 0.5
    outside = (points_b[:, :, None, :] - centers[:, None, :, :]).abs() - half
    distance = torch.linalg.norm(outside.clamp(min=0.0), dim=-1)
    return (distance < radius).any(dim=(1, 2))


def simpnet_arm_link_positions_b(
    env: ManagerBasedEnv,
    asset: Articulation,
    env_ids: torch.Tensor,
) -> torch.Tensor:
    """Link origins in the command frame. Shape ``(len(env_ids), num_links, 3)``."""
    body_ids = getattr(env, "_simpnet_collision_body_ids", None)
    if body_ids is None:
        body_ids, _ = asset.find_bodies(list(SIMPNET_COLLISION_LINKS), preserve_order=True)
        env._simpnet_collision_body_ids = body_ids
    origin_pos_w, origin_quat_w = command_origin_pose_w(env, "ee_pose", asset)
    link_pos_w = asset.data.body_pos_w[env_ids][:, body_ids]
    origin_pos = origin_pos_w[env_ids]
    origin_quat = origin_quat_w[env_ids]
    count, num_links, _ = link_pos_w.shape
    delta_w = link_pos_w - origin_pos.unsqueeze(1)
    origin_quat = origin_quat.unsqueeze(1).expand(count, num_links, 4)
    return math_utils.quat_apply_inverse(origin_quat, delta_w)


def simpnet_arm_hits_obstacle(
    env: ManagerBasedEnv,
    asset: Articulation,
    command_xy: torch.Tensor,
    env_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """True where the arm tube meets a box. One flag per row of ``command_xy``."""
    body_ids = getattr(env, "_simpnet_collision_body_ids", None)
    if body_ids is None:
        body_ids, _ = asset.find_bodies(list(SIMPNET_COLLISION_LINKS), preserve_order=True)
        env._simpnet_collision_body_ids = body_ids
    if env_ids is None:
        env_ids = torch.arange(command_xy.shape[0], device=command_xy.device)
    link_pos_b = simpnet_arm_link_positions_b(env, asset, env_ids)
    return simpnet_points_hit_obstacles(simpnet_arm_sample_points(link_pos_b), command_xy, SIMPNET_ARM_RADIUS)


def sync_simpnet_obstacle_visuals(env: ManagerBasedEnv, command_name: str, asset: Articulation) -> None:
    """Move the visible boxes onto the poses implied by the current target."""
    command = env.command_manager.get_command(command_name)
    command_xy = command[:, :2]
    _sync_simpnet_obstacle_visuals(
        env, command_name, command_xy, simpnet_obstacle_centers_b(command_xy), asset
    )


def simpnet_obstacles(
    env: ManagerBasedEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Box obstacles as ``[x, y, z, L, W, H]`` in the command origin frame.

    Shape is ``(num_envs, 18)``. Centres are 120 deg apart, measured from the
    direction opposite the current target. Sizes are constant.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    sync_simpnet_obstacle_visuals(env, command_name, asset)
    command = env.command_manager.get_command(command_name)
    centers_b = simpnet_obstacle_centers_b(command[:, :2])
    num_envs, num_obstacles, _ = centers_b.shape
    size = centers_b.new_tensor(SIMPNET_OBSTACLE_SIZE).view(1, 1, 3).expand(num_envs, num_obstacles, 3)
    return torch.cat((centers_b, size), dim=-1).reshape(num_envs, num_obstacles * 6)


def collision_risk_index(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Collision Risk Index from Safetics CRI solver (via sfd_coreservice)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.CRI


def cri_filter_pre(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """CRI of this control step, one value per collision point.

    The filter stores the certificate during ``process_actions``. Observation
    is computed after that store, so this term reads the CRI of the command
    just sent. An acceleration command stores ``CRI(q_sent, qd_sent)``.
    ``q_sent`` is ``q + qd_sent * dt`` and ``qd_sent`` is the end velocity of
    that torque step. A velocity command stores ``CRI(q + qd_cmd * dt, qd_cmd)``.
    The current joint state is that prediction, so it is not solved again.
    The arm starts at rest, so the first observation of an episode is 0 at
    every collision point.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cri = asset.data.align_cri_observation(asset.data.cri_filter_pre)
    length = getattr(env, "episode_length_buf", None)
    if length is None:
        return torch.zeros_like(cri)
    first = length == 0
    # masked fill keeps the stored certificate intact. ``torch.any`` would sync the GPU every step.
    cri = cri.clone()
    cri[first] = 0
    return cri


def cri_filter_delta(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Per-env CBF command correction ``||qd_cmd - qd_RL||``. Shape is (num_envs, 1)."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.cri_filter_delta.unsqueeze(-1)


def episode_progress(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Fraction of max episode length elapsed. Shape (num_envs, 1), in ``[0, 1]``."""
    return (env.episode_length_buf.float() / env.max_episode_length).unsqueeze(1)


def command_elapsed_s(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Seconds since ``command_name`` was last sampled. Shape (num_envs,).

    The command timer is refilled to ``resampling_time_range`` on every sample,
    including an in-episode reach resample. The range must be a single duration
    so remaining time converts back to elapsed time.
    """
    term = env.command_manager.get_term(command_name)
    lo, hi = term.cfg.resampling_time_range
    if abs(float(hi) - float(lo)) > 1.0e-6:
        raise ValueError(
            f"{command_name} resampling_time_range must be a single duration "
            f"to recover elapsed time, got {(float(lo), float(hi))}."
        )
    return (float(hi) - term.time_left).clamp(min=0.0)


def goal_elapsed_s(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """Seconds since the current pose command was sampled. Shape (num_envs, 1)."""
    return command_elapsed_s(env, command_name).unsqueeze(1)


def CRI_optimize(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward shaping term that encourages CRI to stay near 0.97."""
    asset: Articulation = env.scene[asset_cfg.name]
    result, _ = torch.max(asset.data.CRI, dim=1)
    distance = (0.97 - result).abs()
    return torch.exp(-5.0 * distance)
