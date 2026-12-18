# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Play back three median tasks: the 8192-env policy trace and the c-spline.

The policy frames are the joint rows saved by ``play_reach_csv.py``. With
``--case7_dir``, the c-spline frames are the Case_7 section velocity scale
(KHU_Recommend), resampled onto the control step. Without it, they are the
rest-to-rest cubic fitted to the task file.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Reach-UR10-CRI-F-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--task_traj_dir", type=str, required=True)
parser.add_argument("--rollout_dir", type=str, required=True)
parser.add_argument("--env_ids", type=str, required=True)
parser.add_argument("--tags", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--case7_dir",
    type=str,
    default=None,
    help="Case_7 KHU_Example_Output. The c-spline is Path_<id>/KHU_Recommend.",
)
parser.add_argument(
    "--spline_only",
    action="store_true",
    default=False,
    help="Write only the c-spline clips. The policy clips stay as they are.",
)
parser.add_argument(
    "--policy_only",
    action="store_true",
    default=False,
    help="Write only the policy clips. The c-spline clips stay as they are.",
)
parser.add_argument(
    "--goal_from_final",
    action="store_true",
    default=False,
    help="Place the hand target on the last c-spline joint sample.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = True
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

_EYE = (1.8, -1.8, 1.3)
_LOOK = (0.0, 0.0, 0.6)
_CMD = ("cmd_x", "cmd_y", "cmd_z", "cmd_qw", "cmd_qx", "cmd_qy", "cmd_qz")


def _task(path: str) -> tuple[list[str], np.ndarray, np.ndarray, float, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    q_cols = [key for key in rows[0] if key.startswith("q_") and not key.startswith("qd_")]
    q0 = np.array([float(rows[0][col]) for col in q_cols], dtype=np.float64)
    q1 = np.array([float(rows[-1][col]) for col in q_cols], dtype=np.float64)
    duration = float(rows[-1]["sim_time_s"])
    cmd = np.array([float(rows[0][key]) for key in _CMD], dtype=np.float64)
    return [col[2:] for col in q_cols], q0, q1, duration, cmd


def _policy_trace(path: str, names: list[str]) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cols = [f"q_{name}" for name in names]
    joints = np.array([[float(row[col]) for col in cols] for row in rows], dtype=np.float64)
    actions = np.array([[float(row[f"a_{i}"]) for i in range(len(names))] for row in rows], dtype=np.float64)
    qd = np.array([[float(row[f"qd_{name}"]) for name in names] for row in rows], dtype=np.float64)
    end = float(rows[-1]["sim_time_s"])
    return joints, end, actions, qd


def _case7_spline(case_dir: str, env_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample time and arm joints of the section-scaled trajectory."""
    path = os.path.join(
        case_dir,
        f"Path_{env_id}",
        "KHU_Recommend",
        "KHU_Collision_Risk_Analyze_Result.csv",
    )
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    times = np.array([float(row["Time"]) for row in rows], dtype=np.float64)
    joints = np.array(
        [[float(row[f"Position_{i}"]) for i in range(2, 8)] for row in rows],
        dtype=np.float64,
    )
    return times, joints


def _resample(times: np.ndarray, joints: np.ndarray, dt: float) -> np.ndarray:
    """Joints on the control clock from the first sample through the last."""
    grid = np.arange(0.0, float(times[-1]) + 0.5 * dt, dt)
    grid[-1] = float(times[-1])
    out = np.empty((grid.shape[0], joints.shape[1]), dtype=np.float64)
    for joint in range(joints.shape[1]):
        out[:, joint] = np.interp(grid, times, joints[:, joint])
    return out


def _cubic(q0: np.ndarray, q1: np.ndarray, duration: float, dt: float) -> np.ndarray:
    count = int(round(duration / dt))
    blend = np.arange(count + 1, dtype=np.float64) * dt / duration
    blend = np.clip(blend, 0.0, 1.0)
    blend = 3.0 * blend * blend - 2.0 * blend * blend * blend
    return (1.0 - blend)[:, None] * q0 + blend[:, None] * q1


def _grab(base) -> np.ndarray | None:
    base.sim.render()
    frame = base.render()
    if frame is None:
        return None
    image = np.asarray(frame)
    if float(image.mean()) < 1.0:
        return None
    return image.copy()


def _capture(base, term) -> np.ndarray:
    term._debug_vis_callback(None)
    image = None
    for _ in range(12):
        image = _grab(base)
        if image is not None:
            break
    if image is None:
        raise RuntimeError("The viewport stayed black.")
    return image


def _write_arm(robot, base, names: list[str], arm_q: np.ndarray) -> None:
    full = robot.data.joint_pos.clone()
    joint_names = list(robot.joint_names)
    arm = torch.as_tensor(arm_q, device=full.device, dtype=full.dtype)
    for index, name in enumerate(names):
        full[0, joint_names.index(name)] = arm[index]
    zeros = torch.zeros_like(full)
    robot.write_joint_state_to_sim(full, zeros)
    robot.set_joint_position_target(full)
    robot.set_joint_velocity_target(zeros)
    robot.write_data_to_sim()
    base.sim.forward()
    robot.update(0.0)


def _set_goal(term, cmd: np.ndarray) -> None:
    pose = torch.as_tensor(cmd, device=term.pose_command_b.device, dtype=term.pose_command_b.dtype)
    term.pose_command_b[:] = pose
    term.time_left[:] = 1.0e6
    term._update_metrics()


def _hand(robot, base_body: int, ee: int) -> list[float]:
    pos, _ = subtract_frame_transforms(
        robot.data.body_pos_w[:, base_body],
        robot.data.body_quat_w[:, base_body],
        robot.data.body_pos_w[:, ee],
        robot.data.body_quat_w[:, ee],
    )
    return [round(float(value), 4) for value in pos[0].detach().cpu().tolist()]


# Shoulder joints follow UR10.json. The other four revolute joints are at pi rad/s.
_ARM_SPEED_LIMIT = np.array(
    [2.094395102393195, 2.094395102393195, np.pi, np.pi, np.pi, np.pi],
    dtype=np.float64,
)


def _slow_frames(actions: np.ndarray, qd: np.ndarray) -> set[int]:
    """Frames whose sent velocity is 0.1 times the clipped policy velocity.

    That is the 90% cut. The stored certificate is the value after the cut,
    so it stays under 0.96. Frame 0 is the start pose, before any command.
    """
    request = np.clip(actions * 2.0, -_ARM_SPEED_LIMIT, _ARM_SPEED_LIMIT)
    denom = np.sum(request * request, axis=1)
    scale = np.sum(qd * request, axis=1) / np.maximum(denom, 1.0e-12)
    aligned = scale[:, None] * request
    residual = np.linalg.norm(qd - aligned, axis=1) / np.maximum(np.linalg.norm(qd, axis=1), 1.0e-8)
    keep = (np.abs(scale - 0.1) < 0.02) & (residual < 0.08) & (np.linalg.norm(request, axis=1) > 0.05)
    return {int(index) + 1 for index in np.flatnonzero(keep)}


def _paint_slow(image: np.ndarray, frame: int, count: int, slow: set[int]) -> np.ndarray:
    """Draw the 90% deceleration on this frame and on the time bar."""
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 28)
    small = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 20)
    x0, x1 = 48, width - 48
    y0, y1 = height - 40, height - 18
    draw.rectangle((x0, y0, x1, y1), fill=(24, 24, 24))
    span = max(count - 1, 1)
    for mark in slow:
        left = x0 + int(round(mark / span * (x1 - x0)))
        draw.rectangle((left, y0, min(x1, left + 4), y1), fill=(220, 32, 32))
    cursor = x0 + int(round(frame / span * (x1 - x0)))
    draw.rectangle((cursor - 1, y0 - 5, cursor + 1, y1 + 5), fill=(255, 255, 255))
    draw.text((48, height - 68), "빨간 눈금: 90% 감속", font=small, fill=(255, 255, 255))
    if frame in slow:
        draw.rectangle((0, 0, width - 1, height - 1), outline=(220, 32, 32), width=12)
        draw.text((28, 24), "90% 감속", font=font, fill=(255, 255, 255))
    return np.asarray(canvas)


def _save(path: str, frames: list[np.ndarray], fps: int) -> None:
    imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8)
    print(f"[INFO] {path} frames={len(frames)} span={(len(frames) - 1) / fps:.3f}s", flush=True)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    env_ids = [int(part) for part in args_cli.env_ids.split(",") if part.strip()]
    tags = [part.strip() for part in args_cli.tags.split(",")]
    if len(tags) != len(env_ids):
        raise ValueError("tags and env_ids must have the same length.")

    csv_utils.configure_p2p_style_eval(env_cfg, disable_resample=True, freeze_finished_envs=True, disable_ovf=True)
    if hasattr(getattr(env_cfg, "events", None), "rewind_on_cri"):
        env_cfg.events.rewind_on_cri.params["enabled"] = False
    env_cfg.scene.num_envs = 1
    env_cfg.seed = int(args_cli.seed)
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = _EYE
    env_cfg.viewer.lookat = _LOOK
    env_cfg.viewer.resolution = (1280, 720)
    env_cfg.commands.ee_pose.debug_vis = True

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    base = env.unwrapped
    robot = base.scene["robot"]
    term = base.command_manager.get_term("ee_pose")
    body_names = list(robot.body_names)
    ee = body_names.index("ee_link")
    base_body = body_names.index("base_link")
    dt = float(base.step_dt)
    fps = max(1, int(round(1.0 / dt)))
    cam = base.viewport_camera_controller
    cam.update_view_to_world()
    cam.update_view_location(eye=_EYE, lookat=_LOOK)
    os.makedirs(args_cli.out_dir, exist_ok=True)
    hand_rows = []

    for index, env_id in enumerate(env_ids):
        names, q0, q1, duration, cmd = _task(os.path.join(args_cli.task_traj_dir, f"env_{env_id}_traj.csv"))
        tag = tags[index]
        _set_goal(term, cmd)
        if not args_cli.spline_only:
            policy_q, policy_time, policy_a, policy_qd = _policy_trace(
                os.path.join(args_cli.rollout_dir, f"env_{env_id}_traj.csv"), names
            )
            slow = _slow_frames(policy_a, policy_qd)
            shown = np.vstack([q0, policy_q])
            policy_frames = []
            # The logged trace starts after the first action. Show the stored start first.
            for frame, row in enumerate(shown):
                _write_arm(robot, base, names, row)
                image = _capture(base, term)
                policy_frames.append(_paint_slow(image, frame, len(shown), slow))
            policy_path = os.path.join(args_cli.out_dir, f"{tag}_env{env_id}_policy.mp4")
            _save(policy_path, policy_frames, fps)
            print(
                f"[INFO] {tag} env {env_id} policy logged time={policy_time:.3f}s "
                f"slow_frames={len(slow)}",
                flush=True,
            )

        if args_cli.policy_only:
            continue

        if args_cli.case7_dir:
            sample_t, sample_q = _case7_spline(args_cli.case7_dir, env_id)
            sample_t = np.concatenate([np.zeros(1), sample_t])
            sample_q = np.vstack([q0, sample_q])
            sample_hand = []
            for row in sample_q:
                _write_arm(robot, base, names, row)
                sample_hand.append(_hand(robot, base_body, ee))
            spline_q = _resample(sample_t, sample_q, dt)
            duration = float(sample_t[-1])
            if args_cli.goal_from_final:
                _write_arm(robot, base, names, sample_q[-1])
                goal_pos, goal_quat = subtract_frame_transforms(
                    term.origin_pos_w,
                    term.origin_quat_w,
                    robot.data.body_pos_w[:, ee],
                    robot.data.body_quat_w[:, ee],
                )
                term.pose_command_b[:, :3] = goal_pos
                term.pose_command_b[:, 3:] = goal_quat
                term.time_left[:] = 1.0e6
                term._update_metrics()
            hand_rows.append(
                {
                    "tag": tag,
                    "env": env_id,
                    "t": [round(float(value), 4) for value in sample_t],
                    "hand": sample_hand,
                    "duration_s": round(duration, 4),
                }
            )
        else:
            spline_q = _cubic(q0, q1, duration, dt)

        spline_frames = []
        for row in spline_q:
            _write_arm(robot, base, names, row)
            spline_frames.append(_capture(base, term))
        spline_path = os.path.join(args_cli.out_dir, f"{tag}_env{env_id}_cspline.mp4")
        _save(spline_path, spline_frames, fps)
        print(f"[INFO] {tag} env {env_id} c-spline duration={duration:.3f}s", flush=True)
    if hand_rows:
        hand_path = os.path.join(args_cli.out_dir, "case7_scaled_hands.json")
        with open(hand_path, "w", encoding="utf-8") as handle:
            json.dump(hand_rows, handle)
        print(f"[INFO] wrote {hand_path}", flush=True)
    env.close()
    print("VIDEO_DONE", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
