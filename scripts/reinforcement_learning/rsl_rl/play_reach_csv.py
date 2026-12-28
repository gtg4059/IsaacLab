# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a reach-task RSL-RL checkpoint and export per-env trajectory CSV (q, qd, CRI, reach_event, cmd pose).

Evaluation protocol matches ``Isaac-Reach-UR10-P2P-Play-v0`` semantics:

* one target per env attempt (in-episode ``resample_ee_pose_on_reach`` disabled)
* strict final reach thresholds (curriculum easing disabled)
* trajectory logged only until first strict reach (inclusive), or until episode failure
* ``terminations.reach_success`` is disabled by default so success does not reset mid-eval
  (zip / ``09dca287``-compatible); policy keeps running on finished envs unless ``--freeze_actions``
* attempt outcome: ``success`` on reach; ``fail_timeout`` / ``fail_ovf`` / ``fail_other`` if the
  episode ends without reach (same idea as P2P: reach terminates success, timeout is failure)
* stops after every env finishes exactly one attempt

Example (one target per env, strict cfg gates, clean observations). Prints reach rate
and success-time mean / median / quartiles, and writes ``reach_summary.csv``::

    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_reach_csv.py \\
        --task Isaac-Reach-UR10-v0 \\
        --num_envs 2048 \\
        --checkpoint logs/rsl_rl/reach_ur10/<run>/model_*.pt \\
        --export_csv_dir logs/rsl_rl/reach_ur10/<run>/eval_<iter> \\
        --seed 42 \\
        --no_traj_csv \\
        --no_print_targets \\
        --headless

Pass ``--enable_corruption`` to keep the training observation noise. Without it, play forces
``observations.policy.enable_corruption = False``.

Multi-seed eval (same checkpoint, different env RNG seeds; Isaac Sim started once)::

    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play_reach_csv.py \\
        --task Isaac-Reach-UR10-Play-v0 \\
        --num_envs 2000 \\
        --checkpoint /path/to/model.pt \\
        --seeds 0,1,2,3,4 \\
        --no_traj_csv \\
        --export_csv_dir /path/to/out \\
        --headless

Writes ``seed_<s>/episode_reach.csv``, ``seed_<s>/reach_summary.csv``, and
``multi_seed_summary.csv`` (mean ± std of reach rate across seeds).

For a P2P-trained policy use ``--task Isaac-Reach-UR10-P2P-Play-v0`` (env already ends on reach).

CSV columns: ``global_step``, ``sim_time_s``, ``reach_event``, ``max_CRI``,
``cmd_{x,y,z,qw,qx,qy,qz}`` (ee_pose in robot base frame), ``q_*``, ``qd_*``, ``CRI_<i>``.
``episode_reach.csv`` also stores the same command pose per attempt.

Trajectory rows use the first CRI evaluation at each env step (pre-reset motion state), so OVF
termination does not pair post-reset ``qd=0`` with the pre-reset CRI that caused the reset.
Also writes ``episode_reach.csv`` and ``reach_summary.csv``.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import IO, Any

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play reach RSL-RL checkpoint and export trajectory CSV.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Single environment seed (ignored if --seeds is set).")
parser.add_argument(
    "--seeds",
    type=str,
    default=None,
    help="Comma-separated eval seeds for multi-seed acquisition (e.g. 0,1,2,3,4). "
    "Runs each seed sequentially in one process; writes seed_<s>/ plus multi_seed_summary.csv.",
)
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--stochastic",
    action="store_true",
    default=False,
    help="Sample actions from the policy Gaussian (training noise). Default plays the mean.",
)
parser.add_argument(
    "--export_csv_dir",
    type=str,
    default=None,
    help="Output directory for env_*_traj.csv (default: <checkpoint_dir>/joint_trajectory).",
)
parser.add_argument(
    "--no_traj_csv",
    action="store_true",
    default=False,
    help="Skip writing env_*_traj.csv (still write episode_reach / summaries). Recommended with --seeds.",
)
parser.add_argument(
    "--max_cri_trace",
    action="store_true",
    default=False,
    help="Write max_cri_trace.csv (env_idx, sim_time_s, max_cri) for each attempt step.",
)
parser.add_argument(
    "--export_csv_always",
    action="store_true",
    default=False,
    help="Keep logging after first strict reach (default: stop per env at reach, P2P-style).",
)
parser.add_argument(
    "--keep_resample_on_reach",
    action="store_true",
    default=False,
    help="Keep mid-episode target resample (default: disabled for P2P-style one-target attempts).",
)
parser.add_argument(
    "--print_targets",
    action="store_true",
    default=True,
    help="Print ee_pose targets at attempt start (robot base frame).",
)
parser.add_argument(
    "--no_print_targets",
    action="store_true",
    default=False,
    help="Disable --print_targets.",
)
parser.add_argument(
    "--print_targets_limit",
    type=int,
    default=32,
    help="Max envs to print target poses for (default: 32).",
)
parser.add_argument(
    "--keep_reach_success_term",
    action="store_true",
    default=False,
    help="Keep terminations.reach_success (success resets the env). "
    "Default disables it so finished envs are not reset mid-eval (zip-compatible).",
)
parser.add_argument(
    "--freeze_actions",
    action="store_true",
    default=False,
    help="Zero actions + stall timeout on finished envs. Default keeps policy running "
    "(zip / 09dca287-compatible). Implies reach_success term is off unless "
    "--keep_reach_success_term is set.",
)
parser.add_argument(
    "--deterministic_sim",
    action="store_true",
    default=False,
    help="Opt-in PhysX enhanced determinism (changes dynamics vs training; can lower reach rate).",
)
parser.add_argument(
    "--max_steps",
    type=int,
    default=0,
    help="Exit after this many env steps (0 = run until all envs finish one attempt).",
)
parser.add_argument(
    "--dump_reset_env",
    type=int,
    default=None,
    help="After the eval reset, write this env's joint position and ee command, then exit.",
)
parser.add_argument(
    "--task_traj_dir",
    type=str,
    default=None,
    help="Directory of env_<id>_traj.csv. After reset, place each env at that file's "
    "rest-to-rest cubic start and set ee_pose to the logged command.",
)
parser.add_argument(
    "--khu_zip",
    type=str,
    default=None,
    help="Case_7 KHU_Recommend zip. Env i starts at Path_i joint position and "
    "targets the end-effector pose of that path's final joints.",
)
parser.add_argument(
    "--no_ovf",
    action="store_true",
    default=False,
    help="Disable OVF termination so attempts can run to timeout (PLAY defaults to CRI 0.96).",
)
parser.add_argument(
    "--ovf_threshold",
    type=float,
    default=0.96,
    help="CRI OVF termination threshold (default 0.96). Ignored if --no_ovf.",
)
parser.add_argument(
    "--keep_rewind",
    action="store_true",
    default=False,
    help="Keep rewind_on_cri on a fixed KHU or task-traj rollout. "
    "Default turns that rollback off so the logged path stays continuous.",
)
parser.add_argument(
    "--enable_corruption",
    action="store_true",
    default=False,
    help="Apply policy observation noise (PLAY is clean by default).",
)
parser.add_argument(
    "--obs_pose_noise",
    type=float,
    default=None,
    help="Half-range uniform noise on ee_pose_error (metres and rad). "
    "Implies --enable_corruption. Default keeps cfg ±0.002 if corruption is on.",
)
parser.add_argument(
    "--obs_cri_noise",
    type=float,
    default=None,
    help="Half-range uniform noise on CRI. Implies --enable_corruption. "
    "Default keeps cfg ±0.001 if corruption is on.",
)
parser.add_argument(
    "--obs_joint_pos_noise",
    type=float,
    default=None,
    help="Half-range uniform noise on joint_pos (rad). Implies --enable_corruption. "
    "Pose and CRI stay clean unless their flags or --enable_corruption are set.",
)
parser.add_argument(
    "--obs_joint_vel_noise",
    type=float,
    default=None,
    help="Half-range uniform noise on joint_vel (rad/s). Implies --enable_corruption. "
    "Pose and CRI stay clean unless their flags or --enable_corruption are set.",
)
parser.add_argument(
    "--hold_square_max",
    type=int,
    default=None,
    help="Override reach_success_bonus hold_square_max (e.g. 1 = first in-gate step is success). "
    "Default keeps the env cfg value.",
)
parser.add_argument(
    "--gate_factor",
    type=float,
    default=1.0,
    help="Scale strict reach gates (distance, angle, twist) for eval. "
    "Use 2.0 for Jawale cooled gates (2 cm / 0.1 rad / twist < 0.02) from 1× cfg bases.",
)
parser.add_argument(
    "--ignore_twist",
    action="store_true",
    default=False,
    help="Score reach on position and orientation only. The success clock does not use twist.",
)
parser.add_argument(
    "--traj_env_ids",
    type=str,
    default=None,
    help="Comma-separated env indices whose trajectory CSV is written. Default writes every env.",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata

import gymnasium as gym
import numpy as np
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnv,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul, subtract_frame_transforms
from isaaclab.utils.seed import configure_seed
from isaaclab_tasks.manager_based.manipulation.reach.mdp.observations import command_origin_pose_w
from isaaclab_tasks.manager_based.manipulation.reach.mdp.rewards import _body_idx_single


def _configure_eval_rng(seed: int) -> None:
    """Re-pin RNGs for play eval (no torch.use_deterministic_algorithms — breaks CircularBuffer)."""
    configure_seed(seed, torch_deterministic=False)


class PredictionErrorBorder(gym.Wrapper):
    """Blue image border while the arm action flags a prediction error."""

    def __init__(self, env, thickness: int = 18):
        super().__init__(env)
        self._thickness = int(thickness)
        self._frames = 0
        self._border_frames = 0

    def _arm(self):
        return self.unwrapped.action_manager.get_term("arm_action")

    def render(self, *args, **kwargs):
        frame = self.env.render(*args, **kwargs)
        if frame is None:
            return None
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[-1] < 3:
            return frame
        self._frames += 1
        arm = self._arm()
        if not getattr(arm, "_error_border", False):
            return image
        self._border_frames += 1
        out = np.array(image, copy=True)
        width = self._thickness
        blue = np.array([37, 99, 235], dtype=out.dtype)
        out[:width, :, :3] = blue
        out[-width:, :, :3] = blue
        out[:, :width, :3] = blue
        out[:, -width:, :3] = blue
        return out

    def close(self):
        arm = self._arm()
        print(
            f"[INFO] prediction-error border frames {self._border_frames}/{self._frames} "
            f"max |q| {getattr(arm, '_error_q_max', 0.0):.6g} rad "
            f"max |qd| {getattr(arm, '_error_qd_max', 0.0):.6g} rad/s",
            flush=True,
        )
        return super().close()

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import reach_traj_csv_utils as csv_utils

installed_version = metadata.version("rsl-rl-lib")


def _ee_tracking(base_env: ManagerBasedRLEnv, command: torch.Tensor) -> tuple[torch.Tensor, ...]:
    asset_cfg = SceneEntityCfg("robot", body_names="ee_link")
    asset_cfg.resolve(base_env.scene)
    asset = base_env.scene[asset_cfg.name]
    bid = _body_idx_single(base_env, asset_cfg)
    origin_pos_w, origin_quat_w = command_origin_pose_w(base_env, "ee_pose", asset)
    des_pos_w, _ = combine_frame_transforms(origin_pos_w, origin_quat_w, command[:, :3])
    pos_err = torch.norm(asset.data.body_pos_w[:, bid] - des_pos_w, dim=1)
    des_quat_w = quat_mul(origin_quat_w, command[:, 3:7])
    ang_err = quat_error_magnitude(asset.data.body_quat_w[:, bid], des_quat_w)
    lin_vel = torch.norm(asset.data.body_lin_vel_w[:, bid, :], dim=-1)
    ang_vel = torch.norm(asset.data.body_ang_vel_w[:, bid, :], dim=-1)
    cri = torch.max(asset.data.CRI, dim=1).values
    return pos_err, ang_err, lin_vel, ang_vel, cri


def _attempt_extras(i: int, *bufs: torch.Tensor) -> dict[str, float]:
    keys = (
        "min_pos_err",
        "min_ang_err",
        "last_pos_err",
        "last_ang_err",
        "last_lin_vel",
        "last_ang_vel",
        "max_cri",
        "last_cri",
    )
    return {key: float(buf[i].item()) for key, buf in zip(keys, bufs)}


def _parse_eval_seeds(default_seed: int) -> list[int]:
    if args_cli.seeds is not None:
        parts = [p.strip() for p in args_cli.seeds.split(",") if p.strip() != ""]
        if not parts:
            raise ValueError("--seeds must contain at least one integer (e.g. 0,1,2).")
        return [int(p) for p in parts]
    if args_cli.seed is not None:
        return [args_cli.seed]
    return [default_seed]


def _load_fixed_task(path: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Joint names, rest-to-rest cubic start, and the logged base-frame ee command."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        raise ValueError(f"{path} has too few samples to fit a cubic.")
    q_cols = [key for key in rows[0] if key.startswith("q_") and not key.startswith("qd_")]
    t = np.array([float(row["sim_time_s"]) for row in rows], dtype=np.float64)
    q = np.array([[float(row[col]) for col in q_cols] for row in rows], dtype=np.float64)
    duration = float(t[-1])
    blend = np.clip(t / duration, 0.0, 1.0)
    blend = 3.0 * blend * blend - 2.0 * blend * blend * blend
    q0 = np.zeros(q.shape[1], dtype=np.float64)
    design_const = 1.0 - blend
    for joint_idx in range(q.shape[1]):
        design = np.stack([design_const, blend], axis=1)
        coef, *_ = np.linalg.lstsq(design, q[:, joint_idx], rcond=None)
        q0[joint_idx] = coef[0]
    cmd = np.array(
        [float(rows[0][key]) for key in ("cmd_x", "cmd_y", "cmd_z", "cmd_qw", "cmd_qx", "cmd_qy", "cmd_qz")],
        dtype=np.float64,
    )
    return [col[2:] for col in q_cols], q0, cmd


def _apply_fixed_tasks(base_env: ManagerBasedRLEnv, traj_dir: str) -> None:
    """Overwrite the random reset with the stored cubic starts and ee commands."""
    robot = base_env.scene["robot"]
    names = list(robot.joint_names)
    q0 = torch.zeros(base_env.num_envs, len(names), device=base_env.device)
    cmd = torch.zeros(base_env.num_envs, 7, device=base_env.device)
    for env_idx in range(base_env.num_envs):
        path = os.path.join(traj_dir, f"env_{env_idx}_traj.csv")
        file_names, q_np, cmd_np = _load_fixed_task(path)
        if file_names != names:
            raise ValueError(f"{path} joint order {file_names} != robot {names}.")
        q0[env_idx] = torch.as_tensor(q_np, device=base_env.device, dtype=q0.dtype)
        cmd[env_idx] = torch.as_tensor(cmd_np, device=base_env.device, dtype=cmd.dtype)
    qd = torch.zeros_like(q0)
    robot.write_joint_state_to_sim(q0, qd)
    robot.set_joint_position_target(q0)
    robot.set_joint_velocity_target(qd)
    robot.write_data_to_sim()
    base_env.sim.forward()
    robot.update(0.0)
    ee_term = base_env.command_manager.get_term("ee_pose")
    ee_term.pose_command_b[:] = cmd
    ee_term.time_left[:] = 1.0e6
    ee_term._update_metrics()
    print(
        f"[INFO] Fixed tasks from {traj_dir}: env 0 q0 {q0[0].detach().cpu().tolist()} "
        f"cmd {cmd[0, :3].detach().cpu().tolist()}",
        flush=True,
    )


_KHU_ARM = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
_KHU_POS = [f"Position_{i}" for i in range(2, 8)]
_KHU_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _load_khu_endpoints(zip_path: str, n_env: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First and last arm joints, and the logged spline duration, for each path."""
    import zipfile

    q0 = np.zeros((n_env, 6), dtype=np.float64)
    q1 = np.zeros((n_env, 6), dtype=np.float64)
    duration = np.zeros(n_env, dtype=np.float64)
    path_ids = list(range(n_env))
    one_path = os.environ.get("SFD_KHU_PATH", "")
    if one_path:
        ids = [int(part) for part in one_path.split(",") if part.strip()]
        if len(ids) == n_env:
            path_ids = ids
            print(f"[INFO] KHU paths: {path_ids}", flush=True)
    with zipfile.ZipFile(zip_path) as archive:
        for env_idx, path_id in enumerate(path_ids):
            name = (
                f"KHU_Example_Output/Path_{path_id}/KHU_Recommend/"
                "KHU_Collision_Risk_Analyze_Result.csv"
            )
            with archive.open(name) as raw:
                header = raw.readline().decode("utf-8").strip().split(",")
                time_i = header.index("Time")
                pos_i = [header.index(col) for col in _KHU_POS]
                first = raw.readline().decode("utf-8").strip()
                last = first
                for line in raw:
                    text = line.decode("utf-8").strip()
                    if text:
                        last = text
            first_vals = first.split(",")
            last_vals = last.split(",")
            q0[env_idx] = [float(first_vals[i]) for i in pos_i]
            q1[env_idx] = [float(last_vals[i]) for i in pos_i]
            duration[env_idx] = float(last_vals[time_i])
            if env_idx % 1024 == 0:
                print(f"[INFO] KHU endpoints {env_idx}/{n_env}", flush=True)
    print(
        f"[INFO] KHU spline duration mean={duration.mean():.3f}s "
        f"median={float(np.median(duration)):.3f}s",
        flush=True,
    )
    return q0, q1, duration


def _khu_endpoints(n_env: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _KHU_CACHE
    if _KHU_CACHE is None:
        _KHU_CACHE = _load_khu_endpoints(args_cli.khu_zip, n_env)
    if _KHU_CACHE[0].shape[0] != n_env:
        raise ValueError(f"--khu_zip was loaded for {_KHU_CACHE[0].shape[0]} envs, not {n_env}.")
    return _KHU_CACHE


def _apply_khu_tasks(base_env: ManagerBasedRLEnv) -> None:
    """Start at each KHU path's first joints. Target is the FK pose of its last joints."""
    q0_np, q1_np, _duration = _khu_endpoints(base_env.num_envs)
    robot = base_env.scene["robot"]
    names = list(robot.joint_names)
    arm_ids = [names.index(name) for name in _KHU_ARM]
    q_start = robot.data.joint_pos.clone()
    q_goal = robot.data.joint_pos.clone()
    q_start[:, arm_ids] = torch.as_tensor(q0_np, device=base_env.device, dtype=q_start.dtype)
    q_goal[:, arm_ids] = torch.as_tensor(q1_np, device=base_env.device, dtype=q_goal.dtype)
    zeros = torch.zeros_like(q_goal)
    robot.write_joint_state_to_sim(q_goal, zeros)
    robot.write_data_to_sim()
    base_env.sim.forward()
    robot.update(0.0)
    ee_term = base_env.command_manager.get_term("ee_pose")
    pos_b, quat_b = subtract_frame_transforms(
        ee_term.origin_pos_w,
        ee_term.origin_quat_w,
        robot.data.body_pos_w[:, ee_term.body_idx],
        robot.data.body_quat_w[:, ee_term.body_idx],
    )
    robot.write_joint_state_to_sim(q_start, zeros)
    robot.set_joint_position_target(q_start)
    robot.set_joint_velocity_target(zeros)
    robot.write_data_to_sim()
    base_env.sim.forward()
    robot.update(0.0)
    if hasattr(base_env, "_reach_spawn_joint_pos"):
        base_env._reach_spawn_joint_pos[:] = q_start
        base_env._reach_spawn_joint_vel[:] = zeros
    ee_term.pose_command_b[:, :3] = pos_b
    ee_term.pose_command_b[:, 3:] = quat_b
    ee_term.time_left[:] = 1.0e6
    ee_term._update_metrics()
    print(
        f"[INFO] KHU tasks: env 0 q0 {q_start[0, arm_ids].detach().cpu().tolist()} "
        f"goal xyz {pos_b[0].detach().cpu().tolist()}",
        flush=True,
    )


def _write_duration_compare(export_csv_dir: str, duration: np.ndarray) -> None:
    """Pair each episode arrival with one c-spline duration, indexed by env."""
    episode_path = os.path.join(export_csv_dir, "episode_reach.csv")
    rows = list(csv.DictReader(open(episode_path, newline="", encoding="utf-8")))
    by_env = {int(row["env_idx"]): row for row in rows}
    out_path = os.path.join(export_csv_dir, "time_compare.csv")
    policy_t = []
    spline_t = []
    reached_policy = []
    reached_spline = []
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["env_idx", "reached", "policy_time_s", "spline_time_s", "policy_minus_spline_s", "policy_over_spline"]
        )
        for env_idx in range(duration.shape[0]):
            row = by_env.get(env_idx)
            if row is None:
                continue
            learn = float(row["ended_at_s"])
            spline = float(duration[env_idx])
            ratio = learn / spline if spline > 0 else float("nan")
            writer.writerow(
                [env_idx, row["reached"], f"{learn:.6f}", f"{spline:.6f}", f"{learn - spline:.6f}", f"{ratio:.6f}"]
            )
            if row["reached"] == "1":
                policy_t.append(learn)
                spline_t.append(spline)
                reached_policy.append(learn)
                reached_spline.append(spline)
    if reached_policy:
        policy_a = np.array(reached_policy)
        spline_a = np.array(reached_spline)
        print(
            "[INFO] Paired time on reaches: "
            f"n={policy_a.size} policy_mean={policy_a.mean():.3f}s spline_mean={spline_a.mean():.3f}s "
            f"mean_diff={float((policy_a - spline_a).mean()):.3f}s "
            f"median_ratio={float(np.median(policy_a / spline_a)):.3f}",
            flush=True,
        )
    print(f"[INFO] Paired times: {out_path}", flush=True)


def _write_khu_time_compare(export_csv_dir: str) -> None:
    if _KHU_CACHE is None:
        return
    _write_duration_compare(export_csv_dir, _KHU_CACHE[2])


def _write_scaled_task_compare(export_csv_dir: str) -> None:
    """Compare learning arrival with the Case_7 section-scaled motion time.

    The task CSV still holds the unscaled cubic used to place the start and the
    goal. The comparison duration is ``case7_scaled_motion_time_s.npy``.
    """
    if not args_cli.task_traj_dir:
        return
    path = os.path.join(args_cli.task_traj_dir, "case7_scaled_motion_time_s.npy")
    if not os.path.isfile(path):
        return
    _write_duration_compare(export_csv_dir, np.load(path))


def _write_hard_pass_counts(export_csv_dir: str, hist: torch.Tensor) -> None:
    """Count filter calls by the pass that brought CRI under 0.96."""
    counts = hist.detach().cpu().tolist()
    failed = int(counts[0])
    already = int(counts[1])
    passes = [int(counts[i]) for i in range(2, 6)]
    tried = failed + sum(passes)
    path = os.path.join(export_csv_dir, "hard_pass_counts.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pass", "count", "share_of_tried"])
        for i, count in enumerate(passes, start=1):
            share = count / tried if tried else 0.0
            writer.writerow([i, count, f"{share:.6f}"])
        share = failed / tried if tried else 0.0
        writer.writerow(["still_over", failed, f"{share:.6f}"])
        writer.writerow(["already_under", already, ""])
        writer.writerow(["tried", tried, "1.000000"])
    print(
        "[INFO] Hard-pass counts (env-steps that started over 0.96): "
        f"1={passes[0]} 2={passes[1]} 3={passes[2]} 4={passes[3]} "
        f"still_over={failed} tried={tried} already_under={already}",
        flush=True,
    )
    print(f"[INFO] Hard-pass CSV: {os.path.abspath(path)}", flush=True)


def _write_still_over_cri_flow(export_csv_dir: str, chunks: list[torch.Tensor]) -> None:
    """CRI kept after each pass, only for calls still over after four passes."""
    trace = torch.cat(chunks, 0).numpy()
    finite = np.isfinite(trace)
    depth = finite[:, 1:].sum(axis=1).astype(np.int64)
    start = trace[:, 0]
    last_col = np.where(finite, np.arange(5), -1).max(axis=1)
    end = trace[np.arange(trace.shape[0]), np.clip(last_col, 0, 4)]
    step = np.diff(trace, axis=1)
    step_ok = finite[:, 1:] & finite[:, :-1]
    rose = np.any(step_ok & (step > 1.0e-3), axis=1)
    fell = np.any(step_ok & (step < -1.0e-3), axis=1)
    pattern = np.full(trace.shape[0], "flat", dtype=object)
    pattern[fell & ~rose] = "down"
    pattern[rose & ~fell] = "up"
    pattern[rose & fell] = "mixed"
    n = int(trace.shape[0])
    path = os.path.join(export_csv_dir, "still_over_cri_flow.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "key", "count", "share"])
        for name in ("flat", "down", "up", "mixed"):
            count = int((pattern == name).sum())
            writer.writerow(["pattern", name, count, f"{count / n if n else 0.0:.6f}"])
        for d in range(5):
            count = int((depth == d).sum())
            writer.writerow(["depth", d, count, f"{count / n if n else 0.0:.6f}"])
        edges = (0.96, 1.0, 1.05, 1.1, 1.2, 1.5, 2.0, 10.0)
        for label, values in (("start", start), ("end", end)):
            for lo, hi in zip(edges[:-1], edges[1:]):
                count = int(((values > lo) & (values <= hi)).sum())
                writer.writerow([f"{label}_bin", f"({lo:.2f},{hi:.2f}]", count, f"{count / n if n else 0.0:.6f}"])
        drop = start - end
        for name, mask in (
            ("rose", drop < -1.0e-3),
            ("flat", np.abs(drop) <= 1.0e-3),
            ("drop_to_0.05", (drop > 1.0e-3) & (drop <= 0.05)),
            ("drop_to_0.10", (drop > 0.05) & (drop <= 0.10)),
            ("drop_to_0.20", (drop > 0.10) & (drop <= 0.20)),
            ("drop_to_0.50", (drop > 0.20) & (drop <= 0.50)),
            ("drop_over_0.50", drop > 0.50),
        ):
            count = int(mask.sum())
            writer.writerow(["drop", name, count, f"{count / n if n else 0.0:.6f}"])
        for d in range(1, 5):
            rows = trace[depth == d]
            if rows.size == 0:
                continue
            med = np.nanmedian(rows[:, : d + 1], axis=0)
            writer.writerow(["median_path", d, " ".join(f"{v:.4f}" for v in med), ""])
    print(
        "[INFO] Still-over CRI flow: "
        f"n={n} flat={int((pattern == 'flat').sum())} down={int((pattern == 'down').sum())} "
        f"up={int((pattern == 'up').sum())} mixed={int((pattern == 'mixed').sum())} "
        f"depth={'/'.join(str(int((depth == d).sum())) for d in range(5))} "
        f"start_median={float(np.nanmedian(start)):.4f} end_median={float(np.nanmedian(end)):.4f} "
        f"drop_median={float(np.nanmedian(start - end)):.4f}",
        flush=True,
    )
    print(f"[INFO] Still-over CRI flow CSV: {os.path.abspath(path)}", flush=True)


# Joint-speed scales for calls whose filter left CRI unchanged. Column 0 is full speed.
_FLAT_SPEED_SCALES = tuple(i / 20 for i in range(20, -1, -1))


def _write_flat_speed_linearity(
    export_csv_dir: str,
    chunks: list[torch.Tensor],
    index_chunks: list[torch.Tensor] | None = None,
) -> None:
    """Save per-call CRI at each speed scale so a later draw can sample the curve."""
    cri = torch.cat(chunks, 0).numpy().astype(np.float32, copy=False)
    alphas = np.asarray(_FLAT_SPEED_SCALES, dtype=np.float32)
    base = np.clip(cri[:, 0:1], 1.0e-6, None)
    ratio = (cri / base).astype(np.float32, copy=False)
    half = int(np.argmin(np.abs(alphas - 0.5)))
    resid = np.abs(cri - cri[:, 0:1] * alphas)
    max_resid = resid.max(axis=1)
    gap = ratio[:, half] - 0.5
    mono = np.all(np.diff(cri, axis=1) <= 1.0e-3, axis=1)
    n = int(cri.shape[0])
    sample_path = os.path.join(export_csv_dir, "flat_speed_ratio_samples.npz")
    payload = {"alpha": alphas, "cri": cri, "ratio": ratio}
    if index_chunks:
        index = torch.cat(index_chunks, 0).numpy().astype(np.int32, copy=False)
        payload["env_idx"] = index[:, 0]
        payload["step"] = index[:, 1]
    np.savez_compressed(sample_path, **payload)
    path = os.path.join(export_csv_dir, "flat_speed_linearity.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "key", "value"])
        writer.writerow(["n", "flat_calls", n])
        writer.writerow(["sample_file", "flat_speed_ratio_samples.npz", f"{n}x{int(alphas.size)}"])
        for alpha, col in zip(alphas, range(alphas.size)):
            writer.writerow(["median_cri", f"{float(alpha):.2f}", f"{float(np.median(cri[:, col])):.6f}"])
            writer.writerow(["median_ratio", f"{float(alpha):.2f}", f"{float(np.median(ratio[:, col])):.6f}"])
        writer.writerow(["median_gap_at_0.5", "ratio_minus_alpha", f"{float(np.median(gap)):.6f}"])
        writer.writerow(["p10_ratio_at_0.5", "", f"{float(np.quantile(ratio[:, half], 0.10)):.6f}"])
        writer.writerow(["p90_ratio_at_0.5", "", f"{float(np.quantile(ratio[:, half], 0.90)):.6f}"])
        for tol in (0.02, 0.05, 0.10):
            count = int((max_resid <= tol).sum())
            writer.writerow(["within_proportional", f"{tol:.2f}", f"{count / n if n else 0.0:.6f}"])
        writer.writerow(["monotone_nonincreasing", "share", f"{float(mono.mean()) if n else 0.0:.6f}"])
        edges = (0.96, 1.0, 1.1, 1.2, 1.5, 10.0)
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (cri[:, 0] > lo) & (cri[:, 0] <= hi)
            if not np.any(mask):
                continue
            writer.writerow(
                [
                    "median_ratio_at_0.5_by_start",
                    f"({lo:.2f},{hi:.2f}]",
                    f"{float(np.median(ratio[mask, half])):.6f}",
                ]
            )
    print(
        "[INFO] Flat-call speed samples: "
        f"n={n} scales={int(alphas.size)} "
        f"median_ratio@0.75={float(np.median(ratio[:, int(np.argmin(np.abs(alphas - 0.75)))])):.3f} "
        f"@0.50={float(np.median(ratio[:, half])):.3f} "
        f"@0.25={float(np.median(ratio[:, int(np.argmin(np.abs(alphas - 0.25)))])):.3f} "
        f"@0={float(np.median(ratio[:, -1])):.3f} "
        f"gap@0.5={float(np.median(gap)):+.3f} "
        f"within_0.05={float((max_resid <= 0.05).mean()) if n else 0.0:.3f} "
        f"monotone={float(mono.mean()) if n else 0.0:.3f}",
        flush=True,
    )
    print(f"[INFO] Flat speed samples: {os.path.abspath(sample_path)}", flush=True)
    print(f"[INFO] Flat speed linearity CSV: {os.path.abspath(path)}", flush=True)


def _write_hard_scale_counts(
    export_csv_dir: str,
    hits: torch.Tensor,
    lengths: torch.Tensor,
    q_trace: torch.Tensor | None,
    stem: str = "hard_scale",
    label: str = "hard_scale_penalty steps",
    rank_by_rate: bool = False,
    still_trace: torch.Tensor | None = None,
    n_each: int = 2,
) -> None:
    """Per-env count of steps whose sent command was the 0.1 scale."""
    hit_np = hits.detach().cpu().numpy()
    len_np = lengths.detach().cpu().numpy()
    rate_np = hit_np / np.maximum(len_np, 1.0)
    path = os.path.join(export_csv_dir, f"{stem}_counts.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        step_col = "hard_scale_steps" if stem == "hard_scale" else "still_over_steps"
        writer.writerow(["env_idx", step_col, "attempt_steps", "step_share"])
        for env_idx in range(hit_np.shape[0]):
            writer.writerow([env_idx, int(hit_np[env_idx]), int(len_np[env_idx]), f"{float(rate_np[env_idx]):.6f}"])
    score = -rate_np if rank_by_rate else -hit_np
    order_most = np.argsort(score, kind="mergesort")
    order_least = np.argsort(-score, kind="mergesort")
    most = order_most[:n_each]
    least = order_least[:n_each]
    print(
        f"[INFO] {label}: "
        f"sum={int(hit_np.sum())} mean={float(hit_np.mean()):.3f} "
        f"max={int(hit_np.max())} zero={(hit_np == 0).sum()}/{hit_np.shape[0]} "
        f"most={[(int(i), int(hit_np[i]), f'{100.0 * float(rate_np[i]):.3f}%') for i in most]} "
        f"least={[(int(i), int(hit_np[i]), f'{100.0 * float(rate_np[i]):.3f}%') for i in least]}",
        flush=True,
    )
    print(f"[INFO] {stem} counts: {os.path.abspath(path)}", flush=True)
    if q_trace is None:
        return
    chosen = np.concatenate([most, least])
    maxlen = max(int(len_np[i]) for i in chosen)
    packed = np.zeros((chosen.shape[0], maxlen, q_trace.shape[-1]), dtype=np.float32)
    packed_len = np.zeros(chosen.shape[0], dtype=np.int32)
    packed_still = None
    for row, env_idx in enumerate(chosen.tolist()):
        nstep = int(len_np[env_idx])
        packed[row, :nstep] = q_trace[env_idx, :nstep].numpy()
        packed_len[row] = nstep
    if still_trace is not None:
        packed_still = np.zeros((chosen.shape[0], maxlen), dtype=np.uint8)
        for row, env_idx in enumerate(chosen.tolist()):
            nstep = int(len_np[env_idx])
            packed_still[row, :nstep] = still_trace[env_idx, :nstep].numpy()
    trace_path = os.path.join(export_csv_dir, f"{stem}_extrema.npz")
    payload = dict(
        env_idx=chosen.astype(np.int32),
        role=np.concatenate(
            [
                np.ones(most.shape[0], dtype=np.int32),
                np.zeros(least.shape[0], dtype=np.int32),
            ]
        ),
        q=packed,
        length=packed_len,
        hits=hit_np[chosen].astype(np.int32),
        rate=rate_np[chosen].astype(np.float64),
    )
    if packed_still is not None:
        payload["still"] = packed_still
    np.savez(trace_path, **payload)
    print(f"[INFO] hard_scale extrema traces: {os.path.abspath(trace_path)}", flush=True)


def _write_filtered_over_limit(
    export_csv_dir: str,
    max_sent: torch.Tensor,
    max_raw: torch.Tensor,
    max_delta: torch.Tensor,
    sent_over_steps: torch.Tensor | None,
    filtered_over_steps: torch.Tensor,
    filter_on_steps: int,
    filter_off_steps: int,
    limit: float = 0.96,
) -> None:
    """Sent-command CRI after the filter, against the 0.96 barrier."""
    sent = max_sent.detach().cpu()
    raw = max_raw.detach().cpu()
    delta = max_delta.detach().cpu()
    sent_steps = sent_over_steps.detach().cpu() if sent_over_steps is not None else torch.zeros_like(sent)
    filt_steps = filtered_over_steps.detach().cpu()
    n = int(sent.shape[0])
    path = os.path.join(export_csv_dir, "filtered_over_0p96.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "env_idx",
                "max_sent_cri",
                "max_raw_cri",
                "max_filter_delta",
                "steps_sent_over",
                "steps_filtered_over",
            ]
        )
        for i in range(n):
            writer.writerow(
                [
                    i,
                    f"{float(sent[i]):.6f}",
                    f"{float(raw[i]):.6f}",
                    f"{float(delta[i]):.6f}",
                    int(sent_steps[i].item()),
                    int(filt_steps[i].item()),
                ]
            )
    n_filt = int((filt_steps > 0).sum().item())
    n_sent = int((sent_steps > 0).sum().item())
    n_raw_held = int(((raw > limit) & (sent <= limit)).sum().item())
    print(
        "[INFO] Filter CRI check: "
        f"limit={limit:g} filter_on_steps={filter_on_steps} filter_off_steps={filter_off_steps} "
        f"envs_filtered_and_over={n_filt}/{n} "
        f"envs_sent_over={n_sent}/{n} "
        f"envs_raw_over_sent_held={n_raw_held}/{n} "
        f"max_sent={float(sent.max()):.4f} max_raw={float(raw.max()):.4f}",
        flush=True,
    )
    if n_filt:
        order = torch.argsort(filt_steps, descending=True)[:8]
        bits = [
            f"env {int(i)} sent={float(sent[i]):.4f} raw={float(raw[i]):.4f} steps={int(filt_steps[i])}"
            for i in order.tolist()
        ]
        print("[INFO] Filtered-and-over examples: " + "; ".join(bits), flush=True)
    print(f"[INFO] Filter CRI check CSV: {os.path.abspath(path)}", flush=True)


def _run_one_shot_eval(
    *,
    env: RslRlVecEnvWrapper,
    base_env: ManagerBasedRLEnv,
    policy: Any,
    policy_nn: Any,
    strict_reach_params: dict[str, Any],
    export_csv_dir: str,
    resume_path: str,
    eval_seed: int,
    write_traj: bool,
    record_video: bool,
) -> dict[str, Any]:
    """Run P2P-style one-shot eval for the current reset state; write CSVs under export_csv_dir."""
    # Re-pin RNGs at the start of every seed so multi-seed / repeat runs are reproducible.
    _configure_eval_rng(eval_seed)
    if args_cli.khu_zip:
        _apply_khu_tasks(base_env)
    elif args_cli.task_traj_dir:
        _apply_fixed_tasks(base_env, args_cli.task_traj_dir)

    dt = base_env.step_dt
    obs = env.get_observations()

    play_step = 0
    video_step = 0
    csv_files: dict[int, IO[str]] | None = None
    csv_writers: dict[int, csv.DictWriter] | None = None
    episode_reach_file: IO[str] | None = None
    episode_reach_writer: csv.DictWriter | None = None
    cri_trace_file: IO[str] | None = None
    cri_trace_writer: csv.DictWriter | None = None
    catch_file: IO[str] | None = None
    catch_writer: csv.DictWriter | None = None
    log_active: torch.Tensor | None = None
    attempt_active: torch.Tensor | None = None
    episode_ids: torch.Tensor | None = None
    printed_targets = False
    total_episodes = 0
    total_reached_episodes = 0
    raw_peak: torch.Tensor | None = None
    sent_over_steps: torch.Tensor | None = None
    filtered_over_steps: torch.Tensor | None = None
    filter_delta_max: torch.Tensor | None = None
    filter_on_steps = 0
    filter_off_steps = 0
    hard_scale_hits: torch.Tensor | None = None
    filter_still_hits: torch.Tensor | None = None
    hard_scale_len: torch.Tensor | None = None
    q_trace: torch.Tensor | None = None
    still_trace: torch.Tensor | None = None
    q_arm_ids: list[int] | None = None
    # Index: 0=-1 still over, 1=already under, 2..5 = pass 1..4.
    hard_pass_hist: torch.Tensor | None = None
    still_over_traces: list[torch.Tensor] = []
    flat_scale_curves: list[torch.Tensor] = []
    flat_scale_index: list[torch.Tensor] = []

    try:
        while simulation_app.is_running():
            loop_start = time.time()
            # Use no_grad (not inference_mode): Isaac Lab buffers are mutated in-place on reset,
            # and inference tensors from a prior seed block multi-seed reset().
            with torch.no_grad():
                reach_cmd_snapshot = (
                    base_env.command_manager.get_command(strict_reach_params["command_name"]).detach().clone()
                )
                if args_cli.print_targets and not args_cli.no_print_targets and not printed_targets:
                    cmd_name = strict_reach_params["command_name"]
                    csv_utils.print_command_targets_from_env(
                        base_env,
                        cmd_name,
                        label=f"seed={eval_seed}",
                        max_rows=args_cli.print_targets_limit,
                    )
                    printed_targets = True

                actions = policy(obs, stochastic_output=bool(args_cli.stochastic))
                # Optional: hold finished envs still. Default keeps policy on (zip-compatible).
                if attempt_active is not None and args_cli.freeze_actions:
                    actions = csv_utils.freeze_finished_env_controls(base_env, actions, attempt_active)
                obs, _, dones, _ = env.step(actions)

                if version.parse(installed_version) >= version.parse("4.0.0"):
                    policy.reset(dones)
                elif policy_nn is not None:
                    policy_nn.reset(dones)

                play_step += 1

                if episode_reach_writer is None:
                    if write_traj:
                        robot = base_env.scene["robot"]
                        num_cri = int(robot.data.CRI.shape[1])
                        only_env_ids = None
                        if args_cli.traj_env_ids:
                            only_env_ids = [int(part) for part in args_cli.traj_env_ids.split(",") if part.strip()]
                        csv_files, csv_writers = csv_utils.open_traj_csv_writers(
                            export_csv_dir,
                            base_env.num_envs,
                            list(robot.joint_names),
                            num_cri,
                            log_actions=True,
                            action_dim=int(actions.shape[-1]),
                            only_env_ids=only_env_ids,
                        )
                    episode_reach_file, episode_reach_writer = csv_utils.open_episode_reach_csv(export_csv_dir)
                    if args_cli.max_cri_trace:
                        cri_trace_path = os.path.join(export_csv_dir, "max_cri_trace.csv")
                        cri_trace_file = open(cri_trace_path, "w", newline="")
                        cri_trace_writer = csv.DictWriter(
                            cri_trace_file, fieldnames=["env_idx", "sim_time_s", "max_cri"]
                        )
                        cri_trace_writer.writeheader()
                    if os.environ.get("SFD_FILTER_CATCH_LOG") == "1" and write_traj:
                        catch_file = open(os.path.join(export_csv_dir, "filter_catch.csv"), "w", newline="")
                        catch_writer = csv.DictWriter(
                            catch_file, fieldnames=["env_idx", "sim_time_s", "caught"]
                        )
                        catch_writer.writeheader()
                    log_active = torch.ones(base_env.num_envs, device=base_env.device, dtype=torch.bool)
                    attempt_active = torch.ones(base_env.num_envs, device=base_env.device, dtype=torch.bool)
                    episode_ids = torch.zeros(base_env.num_envs, device=base_env.device, dtype=torch.long)
                    min_pos_err = torch.full((base_env.num_envs,), float("inf"), device=base_env.device)
                    min_ang_err = torch.full((base_env.num_envs,), float("inf"), device=base_env.device)
                    max_cri = torch.zeros(base_env.num_envs, device=base_env.device)
                    n_pure = torch.zeros(base_env.num_envs, device=base_env.device)
                    last_pos_err = torch.zeros(base_env.num_envs, device=base_env.device)
                    last_ang_err = torch.zeros(base_env.num_envs, device=base_env.device)
                    last_lin_vel = torch.zeros(base_env.num_envs, device=base_env.device)
                    last_ang_vel = torch.zeros(base_env.num_envs, device=base_env.device)
                    last_cri = torch.zeros(base_env.num_envs, device=base_env.device)
                    hard_scale_hits = torch.zeros(base_env.num_envs, device=base_env.device)
                    filter_still_hits = torch.zeros(base_env.num_envs, device=base_env.device)
                    hard_scale_len = torch.zeros(base_env.num_envs, device=base_env.device)
                    if os.environ.get("SFD_HARD_SCALE_QTRACE") == "1":
                        names = list(base_env.scene["robot"].joint_names)
                        q_arm_ids = [names.index(name) for name in _KHU_ARM]
                        horizon = int(base_env.max_episode_length) + 2
                        q_trace = torch.zeros(
                            base_env.num_envs, horizon, len(q_arm_ids), dtype=torch.float32
                        )
                        still_trace = torch.zeros(base_env.num_envs, horizon, dtype=torch.uint8)

                assert (
                    attempt_active is not None
                    and log_active is not None
                    and episode_ids is not None
                    and episode_reach_writer is not None
                    and episode_reach_file is not None
                )

                reach_ev = csv_utils.resolve_reach_event(base_env, reach_cmd_snapshot, strict_reach_params)
                done_mask = dones.detach().bool().view(-1)
                pos_err, ang_err, lin_vel, ang_vel, cri = _ee_tracking(base_env, reach_cmd_snapshot)
                live = attempt_active
                min_pos_err[live] = torch.minimum(min_pos_err[live], pos_err[live])
                min_ang_err[live] = torch.minimum(min_ang_err[live], ang_err[live])
                max_cri[live] = torch.maximum(max_cri[live], cri[live])
                robot_data = base_env.scene["robot"].data
                if hard_scale_hits is not None and hard_scale_len is not None:
                    flag = getattr(robot_data, "_hard_scaled_rows", None)
                    if isinstance(flag, torch.Tensor) and flag.reshape(-1).shape[0] == live.shape[0]:
                        hard_scale_hits[live] += flag.reshape(-1).to(
                            device=live.device, dtype=hard_scale_hits.dtype
                        )[live]
                    still = getattr(robot_data, "_filter_still_over_rows", None)
                    if (
                        filter_still_hits is not None
                        and isinstance(still, torch.Tensor)
                        and still.reshape(-1).shape[0] == live.shape[0]
                    ):
                        filter_still_hits[live] += still.reshape(-1).to(
                            device=live.device, dtype=filter_still_hits.dtype
                        )[live]
                    if q_trace is not None and q_arm_ids is not None:
                        ids = live.nonzero(as_tuple=False).view(-1)
                        if ids.numel():
                            slot = hard_scale_len[ids].to(dtype=torch.long)
                            keep = slot < q_trace.shape[1]
                            if bool(keep.any()):
                                use = ids[keep]
                                q_trace[use.cpu(), slot[keep].cpu()] = (
                                    robot_data.joint_pos[use][:, q_arm_ids].detach().float().cpu()
                                )
                                if still_trace is not None:
                                    mark = torch.zeros(use.shape[0], dtype=torch.uint8)
                                    if isinstance(still, torch.Tensor):
                                        mark = (
                                            still.reshape(-1)[use]
                                            .detach()
                                            .to(device="cpu", dtype=torch.uint8)
                                        )
                                    still_trace[use.cpu(), slot[keep].cpu()] = mark
                    hard_scale_len[live] += 1.0
                raw = getattr(robot_data, "cri_filter_raw", None)
                delta_cmd = getattr(robot_data, "cri_filter_delta", None)
                if isinstance(raw, torch.Tensor) and isinstance(delta_cmd, torch.Tensor):
                    raw_now = raw.reshape(raw.shape[0], -1).amax(dim=-1)
                    if raw_peak is None:
                        raw_peak = torch.zeros_like(max_cri)
                        sent_over_steps = torch.zeros_like(max_cri)
                        filtered_over_steps = torch.zeros_like(max_cri)
                        filter_delta_max = torch.zeros_like(max_cri)
                    raw_peak[live] = torch.maximum(raw_peak[live], raw_now[live])
                    filter_delta_max[live] = torch.maximum(filter_delta_max[live], delta_cmd[live])
                    sent_over = cri[live] > 0.96
                    changed = delta_cmd[live] > 1.0e-4
                    sent_over_steps[live] += sent_over.to(sent_over_steps.dtype)
                    filtered_over_steps[live] += (sent_over & changed).to(filtered_over_steps.dtype)
                    arm_term = base_env.action_manager.get_term("arm_action")
                    if bool(getattr(arm_term.cfg, "filter_enabled", False)):
                        filter_on_steps += 1
                    else:
                        filter_off_steps += 1
                    passes = getattr(robot_data, "cri_filter_hard_passes", None)
                    if isinstance(passes, torch.Tensor) and passes.numel() == raw_now.shape[0]:
                        if hard_pass_hist is None:
                            hard_pass_hist = torch.zeros(6, dtype=torch.long, device=passes.device)
                        slot = (passes[live].to(torch.int64) + 1).clamp(0, 5)
                        hard_pass_hist += torch.bincount(slot, minlength=6)
                        trace = getattr(robot_data, "cri_filter_cri_trace", None)
                        if isinstance(trace, torch.Tensor) and trace.ndim == 2 and trace.shape[0] == passes.shape[0]:
                            failed = passes[live] == -1
                            if bool(failed.any()):
                                still_over_traces.append(trace[live][failed].detach().to("cpu"))
                            live_trace = trace[live]
                            finite = torch.isfinite(live_trace)
                            hi = torch.where(finite, live_trace, live_trace.new_tensor(-1.0e9))
                            lo = torch.where(finite, live_trace, live_trace.new_tensor(1.0e9))
                            span = hi.amax(dim=1) - lo.amin(dim=1)
                            flat_live = failed & finite[:, 0] & (span <= 1.0e-3)
                            if (
                                os.environ.get("SFD_CRI_STAGE_TIME") != "1"
                                and bool(flat_live.any())
                                and robot_data.cri_filter_q is not None
                            ):
                                full = torch.zeros(passes.shape[0], dtype=torch.bool, device=passes.device)
                                full[live] = flat_live
                                qd_rl = robot_data.cri_filter_qd_rl
                                columns = []
                                for scale in _FLAT_SPEED_SCALES:
                                    peak = robot_data.command_cri_peak(qd_rl * scale)
                                    if peak is None:
                                        columns = []
                                        break
                                    columns.append(peak)
                                if columns:
                                    flat_scale_curves.append(torch.stack(columns, dim=1)[full].detach().to("cpu"))
                                    chosen = live.nonzero(as_tuple=False).view(-1)[flat_live]
                                    flat_scale_index.append(
                                        torch.stack(
                                            (
                                                chosen.detach().to(device="cpu", dtype=torch.int32),
                                                torch.full((chosen.shape[0],), play_step, dtype=torch.int32),
                                            ),
                                            dim=1,
                                        )
                                    )
                last_pos_err[live] = pos_err[live]
                last_ang_err[live] = ang_err[live]
                last_lin_vel[live] = lin_vel[live]
                last_ang_vel[live] = ang_vel[live]
                last_cri[live] = cri[live]
                n_pure[live] += (cri[live] < float(args_cli.ovf_threshold)).to(n_pure.dtype)

                if cri_trace_writer is not None and bool(live.any().item()):
                    live_idx = live.nonzero(as_tuple=False).view(-1)
                    cri_now = cri[live_idx].detach().cpu().tolist()
                    t_now = float(play_step) * dt
                    cri_trace_writer.writerows(
                        {"env_idx": int(i), "sim_time_s": t_now, "max_cri": float(v)}
                        for i, v in zip(live_idx.tolist(), cri_now, strict=True)
                    )

                if write_traj and csv_writers is not None:
                    csv_utils.append_traj_rows(
                        csv_writers,
                        base_env.scene["robot"],
                        play_step,
                        float(play_step) * dt,
                        log_active & attempt_active,
                        reach_ev,
                        command=reach_cmd_snapshot,
                        pos_err=pos_err,
                        ang_err=ang_err,
                        lin_spd=lin_vel,
                        ang_spd=ang_vel,
                        actions=actions,
                    )
                    if csv_files is not None:
                        for handle in csv_files.values():
                            handle.flush()
                    if catch_writer is not None and catch_file is not None:
                        logged = (log_active & attempt_active).nonzero(as_tuple=False).view(-1)
                        flag = getattr(base_env.scene["robot"].data, "_filter_still_over_rows", None)
                        caught_row = None
                        if isinstance(flag, torch.Tensor):
                            caught_row = flag.detach().reshape(-1).to(dtype=torch.bool).cpu()
                        t_catch = float(play_step) * dt
                        catch_rows = []
                        for env_idx in logged.tolist():
                            caught = (
                                caught_row is not None
                                and env_idx < int(caught_row.shape[0])
                                and bool(caught_row[env_idx].item())
                            )
                            catch_rows.append(
                                {"env_idx": int(env_idx), "sim_time_s": t_catch, "caught": int(caught)}
                            )
                        if catch_rows:
                            catch_writer.writerows(catch_rows)
                            catch_file.flush()

                sim_time_s = float(play_step) * dt
                newly_success = attempt_active & reach_ev
                if bool(newly_success.any().item()):
                    for env_idx in newly_success.nonzero(as_tuple=False).view(-1).tolist():
                        csv_utils.record_attempt(
                            episode_reach_writer,
                            episode_reach_file,
                            int(env_idx),
                            int(episode_ids[env_idx].item()),
                            sim_time_s,
                            reached=True,
                            outcome="success",
                            command_pose=reach_cmd_snapshot[int(env_idx)],
                            extras={
                                **_attempt_extras(
                                    int(env_idx),
                                    min_pos_err,
                                    min_ang_err,
                                    last_pos_err,
                                    last_ang_err,
                                    last_lin_vel,
                                    last_ang_vel,
                                    max_cri,
                                    last_cri,
                                ),
                                "pure_duration_s": float(n_pure[int(env_idx)].item()) * float(dt),
                            },
                        )
                    total_episodes += int(newly_success.sum().item())
                    total_reached_episodes += int(newly_success.sum().item())
                    episode_ids[newly_success] += 1
                    attempt_active &= ~newly_success
                    if not args_cli.export_csv_always:
                        log_active &= ~newly_success

                newly_fail = attempt_active & done_mask
                if bool(newly_fail.any().item()):
                    for env_idx in newly_fail.nonzero(as_tuple=False).view(-1).tolist():
                        outcome = csv_utils.classify_failure_outcome(base_env, int(env_idx))
                        csv_utils.record_attempt(
                            episode_reach_writer,
                            episode_reach_file,
                            int(env_idx),
                            int(episode_ids[env_idx].item()),
                            sim_time_s,
                            reached=False,
                            outcome=outcome,
                            command_pose=reach_cmd_snapshot[int(env_idx)],
                            extras={
                                **_attempt_extras(
                                    int(env_idx),
                                    min_pos_err,
                                    min_ang_err,
                                    last_pos_err,
                                    last_ang_err,
                                    last_lin_vel,
                                    last_ang_vel,
                                    max_cri,
                                    last_cri,
                                ),
                                "pure_duration_s": float(n_pure[int(env_idx)].item()) * float(dt),
                            },
                        )
                    total_episodes += int(newly_fail.sum().item())
                    episode_ids[newly_fail] += 1
                    attempt_active &= ~newly_fail
                    log_active &= ~newly_fail

                if not bool(attempt_active.any().item()):
                    pct = csv_utils.reach_percent(total_reached_episodes, total_episodes)
                    print(
                        f"[INFO] seed={eval_seed}: all envs finished 1 attempt; reach rate "
                        f"{total_reached_episodes}/{total_episodes} ({pct:.2f}%)."
                    )
                    break

            if record_video:
                video_step += 1
                if video_step >= args_cli.video_length:
                    break

            if args_cli.max_steps > 0 and play_step >= args_cli.max_steps:
                print(f"[INFO] seed={eval_seed}: reached max_steps={args_cli.max_steps}; stopping.")
                break

            if args_cli.real_time:
                sleep_time = dt - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        if hard_pass_hist is not None:
            _write_hard_pass_counts(export_csv_dir, hard_pass_hist)
        if still_over_traces:
            _write_still_over_cri_flow(export_csv_dir, still_over_traces)
        if flat_scale_curves:
            _write_flat_speed_linearity(export_csv_dir, flat_scale_curves, flat_scale_index)
        if hard_scale_hits is not None and hard_scale_len is not None:
            _write_hard_scale_counts(export_csv_dir, hard_scale_hits, hard_scale_len, None)
        if filter_still_hits is not None and hard_scale_len is not None:
            _write_hard_scale_counts(
                export_csv_dir,
                filter_still_hits,
                hard_scale_len,
                q_trace,
                stem="filter_still_over",
                label="filter still over 0.96",
                rank_by_rate=True,
                still_trace=still_trace,
                n_each=4,
            )
        if filtered_over_steps is not None and raw_peak is not None and filter_delta_max is not None:
            _write_filtered_over_limit(
                export_csv_dir,
                max_cri,
                raw_peak,
                filter_delta_max,
                sent_over_steps,
                filtered_over_steps,
                filter_on_steps,
                filter_off_steps,
            )
    finally:
        if csv_files is not None:
            for handle in csv_files.values():
                handle.close()
            print(f"[INFO] Closed trajectory CSV files under {os.path.abspath(export_csv_dir)}")
        if cri_trace_file is not None:
            cri_trace_file.close()
        if episode_reach_file is not None:
            episode_reach_file.close()

    episode_path = os.path.join(export_csv_dir, "episode_reach.csv")
    latency_stats = csv_utils.success_latency_stats_from_episode_csv(episode_path)
    mean_lat = latency_stats.get("mean_success_latency_s")
    mean_lat_f = None if mean_lat in (None, "") else float(mean_lat)
    summary_path = csv_utils.write_reach_summary_csv(
        export_csv_dir,
        total_reached_episodes,
        total_episodes,
        seed=eval_seed,
        checkpoint=resume_path,
        mean_success_latency_s=mean_lat_f,
        latency_stats=latency_stats,
    )
    keep_over = int(getattr(base_env.scene["robot"].data, "_keep98_over", 0))
    if keep_over:
        keep_held = int(getattr(base_env.scene["robot"].data, "_keep98_held", 0))
        keep_tenth = int(getattr(base_env.scene["robot"].data, "_keep98_tenth", 0))
        keep_stop = int(getattr(base_env.scene["robot"].data, "_keep98_stop", 0))
        print(
            "[INFO] Keep scale: "
            f"over={keep_over} held={keep_held} ({keep_held / keep_over:.6f}) "
            f"sent_0.1={keep_tenth} stopped={keep_stop}",
            flush=True,
        )
        scale_pass = getattr(base_env.scene["robot"].data, "_keep98_scale_pass", None)
        if isinstance(scale_pass, dict) and scale_pass:
            covered = 0
            for keep in sorted(scale_pass, reverse=True):
                tried, passed = scale_pass[keep]
                covered += int(passed)
                print(
                    f"[INFO] Keep scale {keep:.2f}: newly={int(passed)}/{int(tried)} "
                    f"cumulative={covered}/{keep_over} ({covered / keep_over:.6f})",
                    flush=True,
                )
    pct = csv_utils.reach_percent(total_reached_episodes, total_episodes)
    print(
        f"[INFO] seed={eval_seed}: reach rate {total_reached_episodes}/{total_episodes} ({pct:.2f}%). "
        f"fail_timeout={latency_stats['n_fail_timeout']} "
        f"fail_ovf={latency_stats['n_fail_ovf']} "
        f"fail_other={latency_stats['n_fail_other']}"
    )
    if mean_lat_f is None:
        print("[INFO] Success latency: no successful attempts.")
    else:
        print(
            "[INFO] Success latency (s): "
            f"mean={mean_lat_f:.3f} "
            f"median={float(latency_stats['median_success_latency_s']):.3f} "
            f"q1={float(latency_stats['q1_success_latency_s']):.3f} "
            f"q3={float(latency_stats['q3_success_latency_s']):.3f} "
            f"min={float(latency_stats['min_success_latency_s']):.3f} "
            f"max={float(latency_stats['max_success_latency_s']):.3f}"
        )
    print(f"[INFO] Per-episode CSV: {os.path.abspath(episode_path)}")
    print(f"[INFO] Aggregate CSV: {summary_path}")
    if args_cli.khu_zip:
        _write_khu_time_compare(export_csv_dir)
    else:
        _write_scaled_task_compare(export_csv_dir)

    return {
        "seed": eval_seed,
        "checkpoint": resume_path,
        "total_episodes": total_episodes,
        "reached_episodes": total_reached_episodes,
        "failed_episodes": total_episodes - total_reached_episodes,
        "reach_percent": round(pct, 4),
        "mean_success_latency_s": "" if mean_lat_f is None else round(mean_lat_f, 6),
    }


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent and write trajectory CSV under P2P-style one-shot eval."""
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    eval_seeds = _parse_eval_seeds(agent_cfg.seed)
    multi_seed = args_cli.seeds is not None
    # First seed applied at env construction; later seeds via reset(seed=...).
    env_cfg.seed = eval_seeds[0]
    agent_cfg.seed = eval_seeds[0]
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    export_csv_root = args_cli.export_csv_dir or os.path.join(log_dir, "joint_trajectory")
    env_cfg.log_dir = log_dir

    if args_cli.hold_square_max is not None:
        bonus = getattr(getattr(env_cfg, "rewards", None), "reach_success_bonus", None)
        if bonus is None or getattr(bonus, "params", None) is None:
            raise ValueError("--hold_square_max requires rewards.reach_success_bonus.params")
        bonus.params["hold_square_max"] = int(args_cli.hold_square_max)
        # hold_steps==0 means use hold_square_max; keep that so 1-hold is first in-gate step.
        if int(bonus.params.get("hold_steps", 0) or 0) > 0:
            bonus.params["hold_steps"] = int(args_cli.hold_square_max)

    strict_reach_params = csv_utils.strict_reach_params_from_env_cfg(env_cfg)
    if strict_reach_params is None:
        raise ValueError(
            "Could not read strict reach_success_criteria params from env cfg "
            "(expected rewards.reach_success_bonus or events.resample_ee_pose_on_reach)."
        )
    gate_factor = float(args_cli.gate_factor)
    if gate_factor != 1.0:
        for key in ("max_distance", "max_angle_rad", "max_lin_vel", "max_ang_vel"):
            if key in strict_reach_params and strict_reach_params[key] is not None:
                strict_reach_params[key] = float(strict_reach_params[key]) * gate_factor
    if args_cli.ignore_twist:
        strict_reach_params["max_lin_vel"] = float("inf")
        strict_reach_params["max_ang_vel"] = float("inf")

    disable_resample = not args_cli.keep_resample_on_reach
    disable_reach_success_term = not args_cli.keep_reach_success_term
    touch_pose_cri = bool(args_cli.enable_corruption) or args_cli.obs_pose_noise is not None or (
        args_cli.obs_cri_noise is not None
    )
    touch_joints = args_cli.obs_joint_pos_noise is not None or args_cli.obs_joint_vel_noise is not None
    enable_corruption = touch_pose_cri or touch_joints
    policy_obs = getattr(getattr(env_cfg, "observations", None), "policy", None)
    if enable_corruption:
        if policy_obs is None:
            raise ValueError("--enable_corruption requires observations.policy")
        policy_obs.enable_corruption = True
        from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

        if touch_pose_cri:
            pose_n = 0.002 if args_cli.obs_pose_noise is None else float(args_cli.obs_pose_noise)
            cri_n = 0.001 if args_cli.obs_cri_noise is None else float(args_cli.obs_cri_noise)
            policy_obs.ee_pose_error.noise = Unoise(n_min=-pose_n, n_max=pose_n)
            policy_obs.CRI.noise = Unoise(n_min=-cri_n, n_max=cri_n)
        else:
            # Joint-only sweep must not turn on the training pose/CRI noise.
            policy_obs.ee_pose_error.noise = None
            policy_obs.CRI.noise = None
        if args_cli.obs_joint_pos_noise is not None:
            jpos_n = float(args_cli.obs_joint_pos_noise)
            policy_obs.joint_pos.noise = Unoise(n_min=-jpos_n, n_max=jpos_n)
        if args_cli.obs_joint_vel_noise is not None:
            jvel_n = float(args_cli.obs_joint_vel_noise)
            policy_obs.joint_vel.noise = Unoise(n_min=-jvel_n, n_max=jvel_n)
    elif policy_obs is not None and hasattr(policy_obs, "enable_corruption"):
        # Training cfg leaves corruption on. Play scoring is clean unless requested.
        policy_obs.enable_corruption = False
    csv_utils.configure_p2p_style_eval(
        env_cfg,
        disable_resample=disable_resample,
        freeze_finished_envs=disable_reach_success_term,
        deterministic_sim=bool(args_cli.deterministic_sim),
        disable_ovf=bool(args_cli.no_ovf),
        ovf_threshold=float(args_cli.ovf_threshold),
    )
    # Fixed c-spline tasks are compared as continuous motion. A rollback would
    # replace the learned path with the spawn pose.
    if (args_cli.task_traj_dir or args_cli.khu_zip) and hasattr(getattr(env_cfg, "events", None), "rewind_on_cri"):
        if args_cli.keep_rewind:
            env_cfg.events.rewind_on_cri.params["enabled"] = True
            print("[INFO] Fixed-task rollout: rewind_on_cri kept on.", flush=True)
        else:
            env_cfg.events.rewind_on_cri.params["enabled"] = False
            print("[INFO] Fixed-task rollout: rewind_on_cri disabled.", flush=True)

    # Seed before env construction (PhysX / scene spawn paths also read global RNGs).
    _configure_eval_rng(eval_seeds[0])

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play_reach_csv"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        if os.environ.get("SFD_CRI_ERROR_TINT"):
            env = PredictionErrorBorder(env)
            print("[INFO] Blue frame border while |q| or |qd| error is at or above the tint threshold.")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    if args_cli.dump_reset_env is not None:
        base_env = env.unwrapped
        env_id = int(args_cli.dump_reset_env)
        robot = base_env.scene["robot"]
        ee_term = base_env.command_manager.get_term("ee_pose")
        names = list(robot.joint_names)
        q = robot.data.joint_pos[env_id].detach().cpu().tolist()
        cmd = ee_term.pose_command_b[env_id].detach().cpu().tolist()
        os.makedirs(export_csv_root, exist_ok=True)
        dump_path = os.path.join(export_csv_root, f"reset_env_{env_id}.csv")
        with open(dump_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["name", "value"])
            for name, value in zip(names, q, strict=True):
                writer.writerow([f"q_{name}", value])
            for key, value in zip(
                ("cmd_x", "cmd_y", "cmd_z", "cmd_qw", "cmd_qx", "cmd_qy", "cmd_qz"), cmd, strict=True
            ):
                writer.writerow([key, value])
            handle.flush()
        print(f"[INFO] Dumped reset env {env_id} to {dump_path}", flush=True)
        os._exit(0)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")

    resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, installed_version)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    policy_nn = None
    if version.parse(installed_version) < version.parse("4.0.0"):
        if version.parse(installed_version) >= version.parse("2.3.0"):
            policy_nn = runner.alg.policy
        else:
            policy_nn = runner.alg.actor_critic

    base_env = env.unwrapped
    if not isinstance(base_env, ManagerBasedRLEnv):
        raise TypeError(
            f"Trajectory CSV export requires ManagerBasedRLEnv; got {type(base_env).__name__}. "
            "Use a reach Play task (e.g. Isaac-Reach-UR10-Play-v0 or Isaac-Reach-UR10-P2P-Play-v0)."
        )
    csv_utils.apply_strict_reach_params_to_env(base_env, strict_reach_params)

    has_reach_term = "reach_success" in base_env.termination_manager.active_terms
    write_traj = not args_cli.no_traj_csv
    print(f"[INFO] Eval seeds: {eval_seeds}" + (" (multi-seed mode)" if multi_seed else ""))
    print(f"[INFO] Trajectory CSV: {'enabled' if write_traj else 'disabled (--no_traj_csv)'}")
    print(f"[INFO] CSV root: {os.path.abspath(export_csv_root)}")
    print(
        "[INFO] P2P-style one-shot eval: log until first strict reach; "
        "no reach before episode end => failure."
    )
    print(f"[INFO] Env has reach_success termination: {has_reach_term}")
    print(
        "[INFO] Disable reach_success reset: "
        f"{'yes (zip-compatible; policy keeps running after success)' if disable_reach_success_term else 'no (--keep_reach_success_term)'}"
    )
    print(
        "[INFO] Freeze finished actions: "
        f"{'enabled (--freeze_actions)' if args_cli.freeze_actions else 'disabled (default)'}"
    )
    print(
        "[INFO] PhysX deterministic_sim: "
        f"{'enabled (--deterministic_sim)' if args_cli.deterministic_sim else 'disabled (default)'}"
    )
    print(f"[INFO] Mid-episode target resample: {'enabled' if args_cli.keep_resample_on_reach else 'disabled'}")
    if args_cli.no_ovf:
        ovf_msg = "disabled (--no_ovf)"
    else:
        ovf_msg = f"enabled (threshold {float(args_cli.ovf_threshold):g})"
    print(f"[INFO] OVF termination: {ovf_msg}")
    if enable_corruption:
        if touch_pose_cri:
            pose_n = 0.002 if args_cli.obs_pose_noise is None else float(args_cli.obs_pose_noise)
            cri_n = 0.001 if args_cli.obs_cri_noise is None else float(args_cli.obs_cri_noise)
            pose_msg = f"ee_pose_error ±{pose_n:g}, CRI ±{cri_n:g}"
        else:
            pose_msg = "ee_pose_error off, CRI off"
        jpos_msg = "off" if args_cli.obs_joint_pos_noise is None else f"±{float(args_cli.obs_joint_pos_noise):g}"
        jvel_msg = "off" if args_cli.obs_joint_vel_noise is None else f"±{float(args_cli.obs_joint_vel_noise):g}"
        print(f"[INFO] Observation noise: {pose_msg}, joint_pos {jpos_msg}, joint_vel {jvel_msg}")
    else:
        print("[INFO] Observation noise: off (PLAY clean)")
    print(f"[INFO] Policy actions: {'sampled Gaussian' if args_cli.stochastic else 'mean'}")
    print(
        "[INFO] Strict reach thresholds: "
        f"max_distance={strict_reach_params['max_distance']}, "
        f"max_angle_rad={strict_reach_params['max_angle_rad']}, "
        f"max_lin_vel={strict_reach_params['max_lin_vel']}, "
        f"max_ang_vel={strict_reach_params.get('max_ang_vel', 'n/a')}, "
        f"max_lin_acc={strict_reach_params.get('max_lin_acc', float('inf'))}, "
        f"max_ang_acc={strict_reach_params.get('max_ang_acc', float('inf'))}, "
        f"hold_square_max={strict_reach_params.get('hold_square_max', 'cfg')}"
    )
    if args_cli.export_csv_always:
        print("[INFO] export_csv_always: keep traj rows after reach (outcome still one-shot).")
    if args_cli.max_steps > 0:
        print(f"[INFO] Will exit after {args_cli.max_steps} env steps per seed.")

    seed_rows: list[dict[str, Any]] = []
    for seed_idx, eval_seed in enumerate(eval_seeds):
        if multi_seed:
            seed_dir = os.path.join(export_csv_root, f"seed_{eval_seed}")
        else:
            seed_dir = export_csv_root

        if seed_idx > 0:
            print(f"[INFO] Resetting env with seed={eval_seed} ...")
            with torch.no_grad():
                base_env.reset(seed=eval_seed)
                # Clear any recurrent / distributional policy state between seeds.
                if version.parse(installed_version) >= version.parse("4.0.0"):
                    zeros = torch.ones(base_env.num_envs, device=base_env.device, dtype=torch.long)
                    policy.reset(zeros)
                elif policy_nn is not None:
                    zeros = torch.ones(base_env.num_envs, device=base_env.device, dtype=torch.long)
                    policy_nn.reset(zeros)

        record_video = bool(args_cli.video) and seed_idx == 0
        row = _run_one_shot_eval(
            env=env,
            base_env=base_env,
            policy=policy,
            policy_nn=policy_nn,
            strict_reach_params=strict_reach_params,
            export_csv_dir=seed_dir,
            resume_path=resume_path,
            eval_seed=eval_seed,
            write_traj=write_traj,
            record_video=record_video,
        )
        seed_rows.append(row)

        if not simulation_app.is_running():
            break

    if multi_seed and len(seed_rows) == len(eval_seeds):
        multi_path = csv_utils.write_multi_seed_summary_csv(export_csv_root, seed_rows)
        rates = [float(r["reach_percent"]) for r in seed_rows]
        mean_r = sum(rates) / len(rates)
        if len(rates) >= 2:
            std_r = (sum((x - mean_r) ** 2 for x in rates) / (len(rates) - 1)) ** 0.5
        else:
            std_r = 0.0
        print(
            f"[INFO] Multi-seed reach rate: {mean_r:.4f}% ± {std_r:.4f}% "
            f"(n={len(rates)} seeds)"
        )
        print(f"[INFO] Multi-seed summary: {multi_path}")
    elif multi_seed and seed_rows:
        print(
            f"[WARN] Multi-seed run incomplete: {len(seed_rows)}/{len(eval_seeds)} seeds finished; "
            "skipping multi_seed_summary.csv"
        )

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
