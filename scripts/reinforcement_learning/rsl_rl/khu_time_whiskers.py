# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Sample paired KHU and policy hand paths, split by KHU trajectory time.

Each third of the 8192 KHU durations contributes an even time sample. The
policy is rolled from that path's first joints toward the hand pose of its
last joints. Both paths are then placed with the start at the origin and the
target on the forward axis, matching the earlier whisker canvases.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import zipfile

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Reach-UR10-CRI-F-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--khu_zip", type=str, required=True)
parser.add_argument("--time_csv", type=str, required=True)
parser.add_argument("--out_json", type=str, required=True)
parser.add_argument("--per_bin", type=int, default=48)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=0)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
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

installed_version = metadata.version("rsl-rl-lib")

import reach_traj_csv_utils as csv_utils  # noqa: E402

_ARM = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
_POS = [f"Position_{i}" for i in range(2, 8)]
_SAMPLES = 24


def _five(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "q1": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "q3": float(np.percentile(values, 75)),
        "max": float(np.max(values)),
    }


def _load_times(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    rows.sort(key=lambda row: int(row["env_idx"]))
    policy = np.array([float(row["policy_time_s"]) for row in rows], dtype=np.float64)
    spline = np.array([float(row["spline_time_s"]) for row in rows], dtype=np.float64)
    reached = np.array([row["reached"] == "1" for row in rows])
    return policy, spline, reached


def _bins(spline: np.ndarray, per_bin: int) -> list[dict]:
    order = np.argsort(spline, kind="mergesort")
    cuts = [0, len(order) // 3, 2 * len(order) // 3, len(order)]
    labels = ("짧음", "중간", "김")
    ids = ("short", "mid", "long")
    bins = []
    for index, (label, bin_id) in enumerate(zip(labels, ids, strict=True)):
        chosen = order[cuts[index] : cuts[index + 1]]
        pick = np.linspace(0, chosen.size - 1, per_bin).round().astype(np.int64)
        bins.append(
            {
                "id": bin_id,
                "label": label,
                "members": chosen,
                "sample": chosen[pick],
            }
        )
    return bins


def _load_paths(zip_path: str, indices: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    series = []
    with zipfile.ZipFile(zip_path) as archive:
        for env_idx in indices.tolist():
            name = (
                f"KHU_Example_Output/Path_{env_idx}/KHU_Recommend/"
                "KHU_Collision_Risk_Analyze_Result.csv"
            )
            with archive.open(name) as raw:
                header = raw.readline().decode("utf-8").strip().split(",")
                pos_i = [header.index(col) for col in _POS]
                q_rows = []
                for line in raw:
                    text = line.decode("utf-8").strip()
                    if not text:
                        continue
                    vals = text.split(",")
                    q_rows.append([float(vals[i]) for i in pos_i])
            q = np.asarray(q_rows, dtype=np.float64)
            pick = np.linspace(0, q.shape[0] - 1, _SAMPLES).round().astype(np.int64)
            series.append((q[0], q[pick]))
    return series


def _align(path: np.ndarray) -> tuple[np.ndarray, float, float]:
    rel = path - path[0]
    goal = rel[-1]
    chord = float(np.linalg.norm(goal))
    yaw = float(np.arctan2(goal[1], goal[0]))
    c, s = np.cos(-yaw), np.sin(-yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    aligned = rel @ rot.T
    lateral = float(np.max(np.abs(aligned[:, 1]))) if aligned.shape[0] else 0.0
    return aligned, chord, lateral


def _downsample(path: np.ndarray) -> np.ndarray:
    if path.shape[0] <= _SAMPLES:
        return path
    pick = np.linspace(0, path.shape[0] - 1, _SAMPLES).round().astype(np.int64)
    return path[pick]


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    policy_t, spline_t, reached = _load_times(args_cli.time_csv)
    groups = _bins(spline_t, int(args_cli.per_bin))
    sample = np.concatenate([group["sample"] for group in groups])
    n_env = int(sample.shape[0])
    env_cfg.scene.num_envs = n_env
    env_cfg.seed = int(args_cli.seed)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    csv_utils.configure_p2p_style_eval(
        env_cfg,
        disable_resample=True,
        freeze_finished_envs=True,
        disable_ovf=True,
    )
    if hasattr(getattr(env_cfg, "events", None), "rewind_on_cri"):
        env_cfg.events.rewind_on_cri.params["enabled"] = False
    if hasattr(getattr(env_cfg, "observations", None), "policy"):
        env_cfg.observations.policy.enable_corruption = False

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    resume_path = retrieve_file_path(args_cli.checkpoint)
    resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, installed_version)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    base = env.unwrapped
    robot = base.scene["robot"]
    names = list(robot.joint_names)
    arm_ids = [names.index(name) for name in _ARM]
    loaded = _load_paths(args_cli.khu_zip, sample)
    q0 = torch.tensor(np.stack([item[0] for item in loaded]), device=base.device, dtype=robot.data.joint_pos.dtype)
    q_seq = np.stack([item[1] for item in loaded])
    q_goal = torch.tensor(q_seq[:, -1], device=base.device, dtype=robot.data.joint_pos.dtype)

    def _write_arm(arm_q: torch.Tensor) -> None:
        full = robot.data.joint_pos.clone()
        full[:, arm_ids] = arm_q
        zeros = torch.zeros_like(full)
        robot.write_joint_state_to_sim(full, zeros)
        robot.set_joint_position_target(full)
        robot.set_joint_velocity_target(zeros)
        robot.write_data_to_sim()
        base.sim.forward()
        robot.update(0.0)

    def _ee_b() -> torch.Tensor:
        term = base.command_manager.get_term("ee_pose")
        pos_b, _quat_b = subtract_frame_transforms(
            term.origin_pos_w,
            term.origin_quat_w,
            robot.data.body_pos_w[:, term.body_idx],
            robot.data.body_quat_w[:, term.body_idx],
        )
        return pos_b

    _write_arm(q_goal)
    term = base.command_manager.get_term("ee_pose")
    goal_pos, goal_quat = subtract_frame_transforms(
        term.origin_pos_w,
        term.origin_quat_w,
        robot.data.body_pos_w[:, term.body_idx],
        robot.data.body_quat_w[:, term.body_idx],
    )
    _write_arm(q0)
    if hasattr(base, "_reach_spawn_joint_pos"):
        full = robot.data.joint_pos.clone()
        base._reach_spawn_joint_pos[:] = full
        base._reach_spawn_joint_vel[:] = 0.0
    term.pose_command_b[:, :3] = goal_pos
    term.pose_command_b[:, 3:] = goal_quat
    term.time_left[:] = 1.0e6
    term._update_metrics()

    max_steps = int(base.max_episode_length)
    active = torch.ones(n_env, dtype=torch.bool, device=base.device)
    traces: list[list[np.ndarray]] = [[] for _ in range(n_env)]
    obs = env.get_observations()
    with torch.no_grad():
        for _step in range(max_steps):
            ee = _ee_b()
            for env_idx in active.nonzero(as_tuple=False).view(-1).tolist():
                traces[env_idx].append(ee[env_idx].detach().cpu().numpy())
            if not bool(active.any().item()):
                break
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy, "reset"):
                policy.reset(dones)
            pos_err = torch.norm(robot.data.body_pos_w[:, term.body_idx] - (term.pose_command_w[:, :3]), dim=1)
            des_quat = quat_mul(term.origin_quat_w, term.pose_command_b[:, 3:])
            ang_err = quat_error_magnitude(robot.data.body_quat_w[:, term.body_idx], des_quat)
            success = active & (pos_err <= 0.05) & (ang_err <= 0.05)
            if bool(success.any().item()):
                ee_after = _ee_b()
                for env_idx in success.nonzero(as_tuple=False).view(-1).tolist():
                    traces[env_idx].append(ee_after[env_idx].detach().cpu().numpy())
            timed_out = active & dones.view(-1).bool() & ~success
            active &= ~success & ~timed_out

        spline_ee = []
        for frame in range(q_seq.shape[1]):
            arm = torch.tensor(q_seq[:, frame], device=base.device, dtype=robot.data.joint_pos.dtype)
            _write_arm(arm)
            spline_ee.append(_ee_b().detach().cpu().numpy())
        spline_ee = np.stack(spline_ee, axis=1)

    policy_paths = []
    spline_paths = []
    for env_idx in range(n_env):
        policy_paths.append(_downsample(np.stack(traces[env_idx])))
        spline_paths.append(spline_ee[env_idx])

    payload_bins = []
    cursor = 0
    aligned_all = []
    for group in groups:
        count = int(group["sample"].shape[0])
        pol = policy_paths[cursor : cursor + count]
        spl = spline_paths[cursor : cursor + count]
        cursor += count
        members = group["members"]
        pol_aligned = []
        spl_aligned = []
        chord_p, lat_p, chord_s, lat_s = [], [], [], []
        for path in pol:
            aligned, chord, lateral = _align(path)
            pol_aligned.append(np.round(aligned, 4).reshape(-1).tolist())
            chord_p.append(chord)
            lat_p.append(lateral)
            aligned_all.append(aligned)
        for path in spl:
            aligned, chord, lateral = _align(path)
            spl_aligned.append(np.round(aligned, 4).reshape(-1).tolist())
            chord_s.append(chord)
            lat_s.append(lateral)
            aligned_all.append(aligned)
        payload_bins.append(
            {
                "id": group["id"],
                "label": group["label"],
                "n": int(members.size),
                "nDrawn": count,
                "tLo": float(spline_t[members].min()),
                "tHi": float(spline_t[members].max()),
                "nReached": int(reached[members].sum()),
                "splineTime": _five(spline_t[members]),
                "policyTime": _five(policy_t[members]),
                "chordPolicy": float(np.median(chord_p)),
                "chordSpline": float(np.median(chord_s)),
                "latPolicy": float(np.median(lat_p)),
                "latSpline": float(np.median(lat_s)),
                "policy": pol_aligned,
                "spline": spl_aligned,
            }
        )
    stacked = np.concatenate(aligned_all, axis=0)
    lo = np.round(stacked.min(axis=0) - 0.05, 3).tolist()
    hi = np.round(stacked.max(axis=0) + 0.05, 3).tolist()
    os.makedirs(os.path.dirname(args_cli.out_json) or ".", exist_ok=True)
    with open(args_cli.out_json, "w", encoding="utf-8") as handle:
        json.dump({"bins": payload_bins, "lo": lo, "hi": hi}, handle)
    print(f"[INFO] Wrote {args_cli.out_json}", flush=True)
    for group in payload_bins:
        print(
            f"[INFO] {group['label']} n={group['n']} "
            f"spline {group['tLo']:.2f}-{group['tHi']:.2f}s "
            f"policy median {group['policyTime']['median']:.2f}s",
            flush=True,
        )
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
