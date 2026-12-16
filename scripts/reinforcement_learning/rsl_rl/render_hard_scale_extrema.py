# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Render the four hard-scale extrema traces saved by play_reach_csv."""

from __future__ import annotations

import argparse
import os
import zipfile

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Reach-UR10-CRI-F-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--trace", type=str, required=True)
parser.add_argument("--khu_zip", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
import sys

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import reach_traj_csv_utils as csv_utils  # noqa: E402

_ARM = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
_POS = [f"Position_{index}" for index in range(2, 8)]
_EYE = (1.8, -1.8, 1.3)
_LOOKAT = (0.0, 0.0, 0.6)


def _goal(zip_path: str, path_id: int) -> np.ndarray:
    name = f"KHU_Example_Output/Path_{path_id}/KHU_Recommend/KHU_Collision_Risk_Analyze_Result.csv"
    with zipfile.ZipFile(zip_path) as archive:
        lines = archive.read(name).decode("utf-8").splitlines()
    header = lines[0].split(",")
    pos_i = [header.index(col) for col in _POS]
    last = lines[-1]
    for line in reversed(lines[1:]):
        if line.strip():
            last = line
            break
    vals = last.split(",")
    return np.asarray([float(vals[i]) for i in pos_i], dtype=np.float64)


def _arm_index(robot) -> list[int]:
    names = list(robot.joint_names)
    return [names.index(name) for name in _ARM]


def _write_arm(base, robot, arm_ids, arm_q, env_ids) -> None:
    full = robot.data.joint_pos.clone()
    full[env_ids[:, None], arm_ids] = arm_q
    zeros = torch.zeros_like(full[env_ids])
    robot.write_joint_state_to_sim(full[env_ids], zeros, env_ids=env_ids)
    robot.set_joint_position_target(full[env_ids], env_ids=env_ids)
    robot.set_joint_velocity_target(zeros, env_ids=env_ids)
    robot.write_data_to_sim()
    base.sim.forward()
    robot.update(0.0)


def _grab(base, skip_black: bool):
    base.sim.render()
    frame = base.render()
    if frame is None:
        return None
    image = np.asarray(frame)
    if skip_black and float(image.mean()) < 1.0:
        return None
    return image.copy()


def _mark_over(image: np.ndarray, over: bool) -> np.ndarray:
    """Red border on a frame whose filtered-command CRI is at or above 0.96."""
    if not over:
        return image
    out = np.array(image, copy=True)
    if out.dtype.kind == "f":
        color = np.array([0.86, 0.13, 0.13], dtype=out.dtype)
    else:
        color = np.array([220, 32, 32], dtype=out.dtype)
    thickness = max(12, min(out.shape[0], out.shape[1]) // 40)
    out[:thickness, :, :] = color
    out[-thickness:, :, :] = color
    out[:, :thickness, :] = color
    out[:, -thickness:, :] = color
    return out


def _save_clip(
    base,
    robot,
    arm_ids,
    term,
    joints: np.ndarray,
    goal: np.ndarray,
    path: str,
    dt: float,
    over: np.ndarray | None = None,
) -> None:
    device = base.device
    dtype = robot.data.joint_pos.dtype
    env_ids = torch.zeros(1, device=device, dtype=torch.long)
    _write_arm(base, robot, arm_ids, torch.tensor(goal, device=device, dtype=dtype).unsqueeze(0), env_ids)
    goal_pos, goal_quat = subtract_frame_transforms(
        term.origin_pos_w,
        term.origin_quat_w,
        robot.data.body_pos_w[:, term.body_idx],
        robot.data.body_quat_w[:, term.body_idx],
    )
    term.pose_command_b[:, :3] = goal_pos
    term.pose_command_b[:, 3:] = goal_quat
    term.time_left[:] = 1.0e6
    term._update_metrics()
    frames: list[np.ndarray] = []
    marked = 0
    for index, row in enumerate(joints):
        _write_arm(base, robot, arm_ids, torch.tensor(row, device=device, dtype=dtype).unsqueeze(0), env_ids)
        term._debug_vis_callback(None)
        image = None
        for _ in range(12):
            image = _grab(base, skip_black=not frames)
            if image is not None:
                break
        if image is not None:
            flag = over is not None and index < over.shape[0] and bool(over[index])
            frames.append(_mark_over(image, flag))
            marked += int(flag)
    if not frames:
        raise RuntimeError(f"No frames for {path}")
    fps = max(1, int(round(1.0 / dt)))
    imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8)
    print(
        f"[INFO] Video {path} frames={len(frames)} marked={marked} fps={fps} "
        f"span={(len(frames) - 1) / fps:.3f}s",
        flush=True,
    )


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    del agent_cfg
    with np.load(args_cli.trace) as data:
        env_idx = np.asarray(data["env_idx"], dtype=np.int32)
        role = np.asarray(data["role"], dtype=np.int32)
        q = np.asarray(data["q"], dtype=np.float32)
        length = np.asarray(data["length"], dtype=np.int32)
        hits = np.asarray(data["hits"], dtype=np.int32)
        rate = np.asarray(data["rate"], dtype=np.float64) if "rate" in data.files else None
        still = np.asarray(data["still"], dtype=np.uint8) if "still" in data.files else None
    env_cfg.scene.num_envs = 1
    csv_utils.configure_p2p_style_eval(env_cfg, disable_resample=True, freeze_finished_envs=True, disable_ovf=True)
    if hasattr(getattr(env_cfg, "events", None), "rewind_on_cri"):
        env_cfg.events.rewind_on_cri.params["enabled"] = False
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = _EYE
    env_cfg.viewer.lookat = _LOOKAT
    env_cfg.viewer.resolution = (1280, 720)
    env_cfg.commands.ee_pose.debug_vis = True
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    base = env.unwrapped
    robot = base.scene["robot"]
    arm_ids = _arm_index(robot)
    term = base.command_manager.get_term("ee_pose")
    dt = float(base.step_dt)
    cam = base.viewport_camera_controller
    cam.update_view_to_world()
    cam.update_view_location(eye=_EYE, lookat=_LOOKAT)
    os.makedirs(args_cli.out_dir, exist_ok=True)
    for row in range(env_idx.shape[0]):
        path_id = int(env_idx[row])
        tag = "most" if int(role[row]) == 1 else "least"
        n_most = int((role == 1).sum())
        rank = row + 1 if tag == "most" else row - n_most + 1
        if rate is None:
            share = f"hits{int(hits[row])}"
        else:
            share = f"{100.0 * float(rate[row]):.3f}pct"
        suffix = "_red" if still is not None else ""
        out = os.path.join(
            args_cli.out_dir,
            f"{tag}{rank}_path{path_id}_{share}{suffix}.mp4",
        )
        nstep = int(length[row])
        over = None if still is None else still[row, :nstep]
        print(f"[INFO] Render {tag}{rank} path {path_id} steps={nstep} hits={int(hits[row])}", flush=True)
        _save_clip(
            base,
            robot,
            arm_ids,
            term,
            q[row, :nstep],
            _goal(args_cli.khu_zip, path_id),
            out,
            dt,
            over,
        )
    cam.update_view_to_world()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
