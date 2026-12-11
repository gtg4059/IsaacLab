# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spawn the arm from one EE pose. The sampled target pose is not read."""

from __future__ import annotations

import os

import torch

from isaaclab.assets.articulation import Articulation
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_from_euler_xyz

from isaaclab_tasks.manager_based.manipulation.reach.mdp.events import _keep_failed_spawn
from isaaclab_tasks.manager_based.manipulation.reach.mdp.ur10_analytical_ik import solve_ur10_ik

# Damped least squares only. One Jacobian step per iteration.
_IK_ITERS = 2
_POS_TOL = 1.0e-3
_ROT_TOL = 1.0e-2
# Filled only when SFD_IK_TRACE=1. Each entry is the pose error after that many IK writes.
_IK_TRACE: list[dict[str, torch.Tensor | int]] = []


def _ik_step_count() -> int:
    raw = os.environ.get("SFD_IK_ITERS", "")
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return _IK_ITERS


def use_ee_ik_reset(
    cfg,
    joint_names: list[str] | tuple[str, ...],
    body_name: str,
    ik_solver: str = "dls",
) -> None:
    """Replace the joint-offset reset with an EE Cartesian sample solved by IK.

    ``ik_solver="analytical"`` uses the UR10 closed form. ``"dls"`` is one
    damped-least-squares step, repeated, and is the solver for other arms.
    """
    params = cfg.events.reset_robot_joints.params
    cfg.events.reset_robot_joints.func = reset_joints_from_ee_ik
    cfg.events.reset_robot_joints.params = {
        "asset_cfg": params["asset_cfg"],
        "joint_names": list(joint_names),
        "body_name": body_name,
        "command_name": "ee_pose",
        "keep_failed_spawn": params.get("keep_failed_spawn", True),
        "ik_solver": ik_solver,
    }


def reset_joints_from_ee_ik(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    joint_names: list[str],
    body_name: str,
    command_name: str = "ee_pose",
    keep_failed_spawn: bool = True,
    ik_solver: str = "dls",
) -> None:
    """Draw a new arm from one EE pose in the target ranges.

    Position uses the polar limits. Roll, pitch, and yaw use the same angle
    limits as the target. IK solves the arm joints for that pose. Timeout and
    OVF restore the stored joint spawn when ``keep_failed_spawn`` is set.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "_reach_spawn_joint_pos"):
        env._reach_spawn_joint_pos = asset.data.default_joint_pos.clone()
        env._reach_spawn_joint_vel = asset.data.default_joint_vel.clone()

    if keep_failed_spawn:
        keep = _keep_failed_spawn(env, env_ids)
    else:
        keep = torch.zeros(env_ids.shape[0], dtype=torch.bool, device=env_ids.device)

    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = torch.zeros_like(joint_pos)
    if bool(keep.any()):
        joint_pos[keep] = env._reach_spawn_joint_pos[env_ids[keep]]
        joint_vel[keep] = env._reach_spawn_joint_vel[env_ids[keep]]
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

    fresh = torch.where(~keep)[0]
    if fresh.numel() > 0:
        fresh_ids = env_ids[fresh]
        arm_ids = _arm_ids(asset, joint_names)
        if ik_solver == "analytical":
            q_des = _ik_arm_analytical(env, asset, fresh_ids, joint_names, command_name)
        elif ik_solver == "dls":
            q_des = _ik_arm_to_ee(env, asset, fresh_ids, joint_names, body_name, command_name)
        else:
            raise ValueError(f"Unknown IK solver {ik_solver!r}. Expected 'analytical' or 'dls'.")
        joint_pos[fresh[:, None], arm_ids] = q_des
        joint_vel[fresh] = 0.0
        env._reach_spawn_joint_pos[fresh_ids] = joint_pos[fresh]
        env._reach_spawn_joint_vel[fresh_ids] = joint_vel[fresh]
        asset.write_joint_state_to_sim(joint_pos[fresh], joint_vel[fresh], env_ids=fresh_ids)

    asset.set_joint_position_target(joint_pos, env_ids=env_ids)
    asset.set_joint_velocity_target(joint_vel, env_ids=env_ids)


def _arm_ids(asset: Articulation, joint_names: list[str]) -> list[int]:
    joint_ids, resolved = asset.find_joints(joint_names, preserve_order=True)
    if len(joint_ids) != len(joint_names):
        raise ValueError(f"Could not resolve IK joints. Requested={joint_names}, resolved={resolved}.")
    return joint_ids


def _sample_ee_pose(term, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One EE position and quaternion in the command origin frame, from the target ranges."""
    pos = term._sample_position(count)
    euler = torch.zeros_like(pos)
    euler[:, 0].uniform_(*term.cfg.ranges.roll)
    euler[:, 1].uniform_(*term.cfg.ranges.pitch)
    euler[:, 2].uniform_(*term.cfg.ranges.yaw)
    quat = quat_from_euler_xyz(euler[:, 0], euler[:, 1], euler[:, 2])
    return pos, quat


_ANALYTICAL_TRIES = 32


def _ik_arm_analytical(
    env: ManagerBasedEnv,
    asset: Articulation,
    env_ids: torch.Tensor,
    joint_names: list[str],
    command_name: str,
) -> torch.Tensor:
    """Sample an EE pose and return UR10 joints from the closed-form solution.

    A sample with no solution is drawn again. The seed is the default joint
    position, and the nearest of the eight solutions is kept.
    """
    term = env.command_manager.get_term(command_name)
    arm_ids = _arm_ids(asset, joint_names)
    q_seed = asset.data.default_joint_pos[env_ids][:, arm_ids]
    q_des = q_seed.clone()
    pending = torch.ones(env_ids.shape[0], dtype=torch.bool, device=env.device)
    for _ in range(_ANALYTICAL_TRIES):
        if not bool(pending.any()):
            break
        slot = torch.where(pending)[0]
        pos_b, quat_b = _sample_ee_pose(term, slot.numel())
        q, found = solve_ur10_ik(pos_b, quat_b, q_seed[slot])
        q_des[slot] = torch.where(found.unsqueeze(-1), q, q_des[slot])
        pending[slot] = ~found
    return q_des


def _ik_arm_to_ee(
    env: ManagerBasedEnv,
    asset: Articulation,
    env_ids: torch.Tensor,
    joint_names: list[str],
    body_name: str,
    command_name: str,
) -> torch.Tensor:
    term = env.command_manager.get_term(command_name)
    pos_b, quat_b = _sample_ee_pose(term, env_ids.numel())
    des_pos_w, des_quat_w = combine_frame_transforms(
        term.origin_pos_w[env_ids], term.origin_quat_w[env_ids], pos_b, quat_b
    )
    arm_ids = _arm_ids(asset, joint_names)
    body_idx = asset.find_bodies(body_name)[0][0]
    jac_body = body_idx - 1 if asset.is_fixed_base else body_idx
    ctrl = DifferentialIKController(
        cfg=DifferentialIKControllerCfg(command_type="pose", ik_method="dls"),
        num_envs=env_ids.numel(),
        device=env.device,
    )
    ctrl.set_command(torch.cat((des_pos_w, des_quat_w), dim=-1))

    trace = os.environ.get("SFD_IK_TRACE") == "1"
    iters = _ik_step_count()
    q_des = asset.data.joint_pos[env_ids][:, arm_ids].clone()
    prev_ee = None
    for step in range(iters):
        env.sim.forward()
        asset.update(env.physics_dt)
        jacobian = asset.root_physx_view.get_jacobians()[env_ids][:, jac_body, :, arm_ids]
        ee_pose_w = asset.data.body_pose_w[env_ids, body_idx]
        q = asset.data.joint_pos[env_ids][:, arm_ids]
        pos_err, rot_err = compute_pose_error(
            ee_pose_w[:, 0:3], ee_pose_w[:, 3:7], des_pos_w, des_quat_w, rot_error_type="axis_angle"
        )
        if trace:
            _record_ik_trace(step, pos_err, rot_err, ee_pose_w, term.origin_pos_w[env_ids], pos_b, prev_ee)
            prev_ee = ee_pose_w[:, 0:3].detach().clone()
        if (not trace) and float(torch.linalg.vector_norm(pos_err, dim=-1).max()) < _POS_TOL and float(
            torch.linalg.vector_norm(rot_err, dim=-1).max()
        ) < _ROT_TOL:
            q_des = q
            break
        q_des = ctrl.compute(ee_pose_w[:, 0:3], ee_pose_w[:, 3:7], jacobian, q)
        limits = asset.data.soft_joint_pos_limits[env_ids][:, arm_ids]
        q_des = q_des.clamp(limits[..., 0], limits[..., 1])
        asset.write_joint_state_to_sim(q_des, torch.zeros_like(q_des), joint_ids=arm_ids, env_ids=env_ids)
    if trace:
        env.sim.forward()
        asset.update(env.physics_dt)
        ee_pose_w = asset.data.body_pose_w[env_ids, body_idx]
        pos_err, rot_err = compute_pose_error(
            ee_pose_w[:, 0:3], ee_pose_w[:, 3:7], des_pos_w, des_quat_w, rot_error_type="axis_angle"
        )
        _record_ik_trace(iters, pos_err, rot_err, ee_pose_w, term.origin_pos_w[env_ids], pos_b, prev_ee)
    return q_des


def _record_ik_trace(step, pos_err, rot_err, ee_pose_w, origin_pos_w, goal_b, prev_ee) -> None:
    pos = torch.linalg.vector_norm(pos_err, dim=-1)
    moved = pos.new_zeros(pos.shape) if prev_ee is None else torch.linalg.vector_norm(ee_pose_w[:, 0:3] - prev_ee, dim=-1)
    ee_z = ee_pose_w[:, 2] - origin_pos_w[:, 2]
    _IK_TRACE.append(
        {
            "step": step,
            "pos": pos.detach().cpu(),
            "rot": torch.linalg.vector_norm(rot_err, dim=-1).detach().cpu(),
            "z_err": (ee_z - goal_b[:, 2]).detach().cpu(),
            "ee_z": ee_z.detach().cpu(),
            "goal_z": goal_b[:, 2].detach().cpu(),
            "moved": moved.detach().cpu(),
        }
    )
