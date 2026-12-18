# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Record policy and C-spline videos for KHU paths on one UR10.

The policy motion is the 8192-env rollout (seed 0, shared KHU starts and goals).
Playback uses one env and the play-trajectory camera, so the frame matches
``play.py`` trajectory videos. The C-spline clip uses that path's CSV joints,
the same start, and the same goal hand pose.
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Reach-UR10-CRI-F-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--khu_zip", type=str, required=True)
parser.add_argument("--path_ids", type=str, required=True, help="Comma-separated Path indices.")
parser.add_argument("--tags", type=str, default="", help="Comma-separated filename tags, one per path.")
parser.add_argument("--out_dir", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=8192)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--stage", choices=("rollout", "render"), default="rollout")
parser.add_argument("--playback", type=str, default="", help="Trace npz written by --stage rollout.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.enable_cameras = args_cli.stage == "render"
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.math import quat_error_magnitude, quat_mul, subtract_frame_transforms  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import reach_traj_csv_utils as csv_utils  # noqa: E402

installed_version = metadata.version("rsl-rl-lib")
_ARM = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
_POS = [f"Position_{index}" for index in range(2, 8)]
_PLAY_EYE = (1.8, -1.8, 1.3)
_PLAY_LOOKAT = (0.0, 0.0, 0.6)


def _csv_name(path_id: int) -> str:
    return f"KHU_Example_Output/Path_{path_id}/KHU_Recommend/KHU_Collision_Risk_Analyze_Result.csv"


def _endpoints(zip_path: str, n_env: int) -> tuple[np.ndarray, np.ndarray]:
    q0 = np.zeros((n_env, 6), dtype=np.float64)
    q1 = np.zeros((n_env, 6), dtype=np.float64)
    with zipfile.ZipFile(zip_path) as archive:
        for path_id in range(n_env):
            with archive.open(_csv_name(path_id)) as raw:
                header = raw.readline().decode("utf-8").strip().split(",")
                pos_i = [header.index(col) for col in _POS]
                first = raw.readline().decode("utf-8").strip()
                last = first
                for line in raw:
                    text = line.decode("utf-8").strip()
                    if text:
                        last = text
            first_vals = first.split(",")
            last_vals = last.split(",")
            q0[path_id] = [float(first_vals[i]) for i in pos_i]
            q1[path_id] = [float(last_vals[i]) for i in pos_i]
    return q0, q1


def _spline(zip_path: str, path_id: int) -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(zip_path) as archive:
        lines = archive.read(_csv_name(path_id)).decode("utf-8").splitlines()
    header = lines[0].split(",")
    time_i = header.index("Time")
    pos_i = [header.index(col) for col in _POS]
    times = []
    joints = []
    for line in lines[1:]:
        if not line.strip():
            continue
        vals = line.split(",")
        times.append(float(vals[time_i]))
        joints.append([float(vals[i]) for i in pos_i])
    return np.asarray(times, dtype=np.float64), np.asarray(joints, dtype=np.float64)


def _resample(times: np.ndarray, joints: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Samples the spline on the policy step, and keeps the final CSV pose."""
    t_end = float(times[-1])
    grid = np.arange(0.0, t_end + 1e-9, dt)
    if grid.size == 0 or float(grid[-1]) < t_end - 1e-4:
        grid = np.concatenate([grid, [t_end]])
    sampled = np.stack([np.interp(grid, times, joints[:, joint]) for joint in range(joints.shape[1])], axis=1)
    return grid, sampled


def _prepare(env_cfg, n_env: int) -> None:
    env_cfg.scene.num_envs = n_env
    env_cfg.seed = int(args_cli.seed)
    csv_utils.configure_p2p_style_eval(
        env_cfg, disable_resample=True, freeze_finished_envs=True, disable_ovf=True
    )
    if hasattr(getattr(env_cfg, "events", None), "rewind_on_cri"):
        env_cfg.events.rewind_on_cri.params["enabled"] = False
    if hasattr(getattr(env_cfg, "observations", None), "policy"):
        env_cfg.observations.policy.enable_corruption = False


def _arm_index(robot) -> list[int]:
    names = list(robot.joint_names)
    return [names.index(name) for name in _ARM]


def _write_arm(base, robot, arm_ids: list[int], arm_q: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
        full = robot.data.joint_pos.clone()
        full[:, arm_ids] = arm_q
        zeros = torch.zeros_like(full)
        robot.write_joint_state_to_sim(full, zeros)
        robot.set_joint_position_target(full)
        robot.set_joint_velocity_target(zeros)
    else:
        full = robot.data.joint_pos.clone()
        full[env_ids[:, None], arm_ids] = arm_q
        zeros = torch.zeros_like(full[env_ids])
        robot.write_joint_state_to_sim(full[env_ids], zeros, env_ids=env_ids)
        robot.set_joint_position_target(full[env_ids], env_ids=env_ids)
        robot.set_joint_velocity_target(zeros, env_ids=env_ids)
    robot.write_data_to_sim()
    base.sim.forward()
    robot.update(0.0)


def _rollout(env_cfg, agent_cfg, path_ids: list[int]) -> dict[int, dict]:
    n_env = int(args_cli.num_envs)
    _prepare(env_cfg, n_env)
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    resume_path = handle_deprecated_rsl_rl_checkpoint(retrieve_file_path(args_cli.checkpoint), installed_version)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    base = env.unwrapped
    robot = base.scene["robot"]
    arm_ids = _arm_index(robot)
    dt = float(base.step_dt)

    print(f"[INFO] Loading {n_env} KHU endpoints", flush=True)
    q0_np, q1_np = _endpoints(args_cli.khu_zip, n_env)
    q0 = torch.tensor(q0_np, device=base.device, dtype=robot.data.joint_pos.dtype)
    q1 = torch.tensor(q1_np, device=base.device, dtype=robot.data.joint_pos.dtype)
    _write_arm(base, robot, arm_ids, q1)
    term = base.command_manager.get_term("ee_pose")
    goal_pos, goal_quat = subtract_frame_transforms(
        term.origin_pos_w,
        term.origin_quat_w,
        robot.data.body_pos_w[:, term.body_idx],
        robot.data.body_quat_w[:, term.body_idx],
    )
    _write_arm(base, robot, arm_ids, q0)
    if hasattr(base, "_reach_spawn_joint_pos"):
        base._reach_spawn_joint_pos[:] = robot.data.joint_pos
        base._reach_spawn_joint_vel[:] = 0.0
    term.pose_command_b[:, :3] = goal_pos
    term.pose_command_b[:, 3:] = goal_quat
    term.time_left[:] = 1.0e6
    term._update_metrics()
    if hasattr(policy, "reset"):
        policy.reset(torch.ones(n_env, dtype=torch.long, device=base.device))
    base.episode_length_buf[:] = 0
    obs = env.get_observations()
    traces = {path_id: [] for path_id in path_ids}
    finished: dict[int, tuple[int, bool]] = {}
    with torch.no_grad():
        for step in range(int(base.max_episode_length)):
            q_now = robot.data.joint_pos
            for path_id in path_ids:
                if path_id not in finished:
                    traces[path_id].append(q_now[path_id, arm_ids].detach().cpu().numpy().copy())
            if len(finished) == len(path_ids):
                break
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy, "reset"):
                policy.reset(dones)
            pos_err = torch.norm(robot.data.body_pos_w[:, term.body_idx] - term.pose_command_w[:, :3], dim=1)
            des_quat = quat_mul(term.origin_quat_w, term.pose_command_b[:, 3:])
            ang_err = quat_error_magnitude(robot.data.body_quat_w[:, term.body_idx], des_quat)
            success = (pos_err <= 0.05) & (ang_err <= 0.05)
            for path_id in path_ids:
                if path_id in finished:
                    continue
                if bool(success[path_id].item()):
                    traces[path_id].append(robot.data.joint_pos[path_id, arm_ids].detach().cpu().numpy().copy())
                    finished[path_id] = (step + 1, True)
                elif bool(dones[path_id].item()):
                    finished[path_id] = (step + 1, False)
            if len(finished) == len(path_ids):
                break
    packed = {}
    for path_id in path_ids:
        steps, reached = finished.get(path_id, (len(traces[path_id]), False))
        packed[path_id] = {
            "q": np.stack(traces[path_id], axis=0),
            "steps": steps,
            "reached": reached,
            "goal": q1_np[path_id].copy(),
        }
        print(
            f"[INFO] Trace env {path_id} frames={packed[path_id]['q'].shape[0]} "
            f"steps={steps} time={steps * dt:.3f}s reached={int(reached)}",
            flush=True,
        )
    _save_traces(os.path.join(args_cli.out_dir, "case_traces.npz"), path_ids, packed)
    env.close()
    return packed


def _save_traces(path: str, path_ids: list[int], packed: dict[int, dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: dict[str, np.ndarray] = {"path_ids": np.asarray(path_ids, dtype=np.int64)}
    for path_id in path_ids:
        case = packed[path_id]
        payload[f"q_{path_id}"] = case["q"]
        payload[f"goal_{path_id}"] = case["goal"]
        payload[f"meta_{path_id}"] = np.asarray([case["steps"], int(case["reached"])], dtype=np.int64)
    np.savez(path, **payload)
    print(f"[INFO] Traces written: {path}", flush=True)


def _load_traces(path: str) -> tuple[list[int], dict[int, dict]]:
    with np.load(path) as data:
        path_ids = [int(value) for value in data["path_ids"].tolist()]
        packed = {}
        for path_id in path_ids:
            meta = data[f"meta_{path_id}"]
            packed[path_id] = {
                "q": np.asarray(data[f"q_{path_id}"]),
                "goal": np.asarray(data[f"goal_{path_id}"]),
                "steps": int(meta[0]),
                "reached": bool(meta[1]),
            }
            caught_key = f"caught_{path_id}"
            if caught_key in data.files:
                packed[path_id]["caught"] = np.asarray(data[caught_key], dtype=np.uint8)
    return path_ids, packed


def _grab(base, skip_black: bool) -> np.ndarray | None:
    base.sim.render()
    frame = base.render()
    if frame is None:
        return None
    image = np.asarray(frame)
    if skip_black and float(image.mean()) < 1.0:
        return None
    return image.copy()


def _paint_filter_border(image: np.ndarray, caught: bool) -> np.ndarray:
    """Blue border when the 0.96 certificate slowed the step, red when it did not."""
    out = np.array(image, copy=True)
    if out.dtype.kind == "f":
        color = np.array([0.15, 0.39, 0.92] if caught else [0.86, 0.13, 0.13], dtype=out.dtype)
    else:
        color = np.array([37, 99, 235] if caught else [220, 32, 32], dtype=out.dtype)
    thickness = max(12, min(out.shape[0], out.shape[1]) // 40)
    channels = min(3, out.shape[-1])
    out[:thickness, :, :channels] = color[:channels]
    out[-thickness:, :, :channels] = color[:channels]
    out[:, :thickness, :channels] = color[:channels]
    out[:, -thickness:, :channels] = color[:channels]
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
    caught: np.ndarray | None = None,
) -> None:
    device = base.device
    dtype = robot.data.joint_pos.dtype
    env_ids = torch.zeros(1, device=device, dtype=torch.long)
    goal_q = torch.tensor(goal, device=device, dtype=dtype).unsqueeze(0)
    _write_arm(base, robot, arm_ids, goal_q, env_ids)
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
        arm = torch.tensor(row, device=device, dtype=dtype).unsqueeze(0)
        _write_arm(base, robot, arm_ids, arm, env_ids)
        term._debug_vis_callback(None)
        image = None
        for _ in range(12):
            image = _grab(base, skip_black=not frames)
            if image is not None:
                break
        if image is None:
            continue
        if caught is not None and index < caught.shape[0]:
            hot = bool(caught[index])
            image = _paint_filter_border(image, hot)
            marked += int(hot)
        frames.append(image)
    if not frames:
        raise RuntimeError(f"No frames for {path}")
    fps = max(1, int(round(1.0 / dt)))
    imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8)
    print(
        f"[INFO] Video {path} frames={len(frames)} fps={fps} "
        f"span={(len(frames) - 1) / fps:.3f}s blue={marked} red={len(frames) - marked}",
        flush=True,
    )


def _render(env_cfg, path_ids: list[int], tags: list[str], packed: dict[int, dict]) -> None:
    _prepare(env_cfg, 1)
    env_cfg.viewer.origin_type = "world"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = _PLAY_EYE
    env_cfg.viewer.lookat = _PLAY_LOOKAT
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
    cam.update_view_location(eye=_PLAY_EYE, lookat=_PLAY_LOOKAT)
    os.makedirs(args_cli.out_dir, exist_ok=True)
    for index, path_id in enumerate(path_ids):
        tag = tags[index] if index < len(tags) and tags[index] else f"path{path_id}"
        case = packed[path_id]
        policy_path = os.path.join(args_cli.out_dir, f"{tag}_env{path_id}.mp4")
        spline_path = os.path.join(args_cli.out_dir, f"{tag}_env{path_id}_cspline.mp4")
        _save_clip(
            base,
            robot,
            arm_ids,
            term,
            case["q"],
            case["goal"],
            policy_path,
            dt,
            caught=case.get("caught"),
        )
        if case.get("caught") is not None:
            continue
        times, joints = _spline(args_cli.khu_zip, path_id)
        grid, sampled = _resample(times, joints, dt)
        print(
            f"[INFO] Spline env {path_id} csv={float(times[-1]):.3f}s samples={grid.size} "
            f"video={(grid.size - 1) * dt:.3f}s",
            flush=True,
        )
        _save_clip(base, robot, arm_ids, term, sampled, joints[-1], spline_path, dt)
    cam.update_view_to_world()
    env.close()


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    path_ids = [int(part) for part in args_cli.path_ids.split(",") if part.strip()]
    tags = [part.strip() for part in args_cli.tags.split(",")] if args_cli.tags else []
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    if args_cli.stage == "rollout":
        _rollout(env_cfg, agent_cfg, path_ids)
        print("TRACE_DONE", flush=True)
        return
    playback = args_cli.playback or os.path.join(args_cli.out_dir, "case_traces.npz")
    saved_ids, packed = _load_traces(playback)
    if saved_ids != path_ids:
        path_ids = saved_ids
    _render(env_cfg, path_ids, tags, packed)
    print("VIDEO_DONE", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
