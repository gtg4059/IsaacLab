# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""CRI and hand paths for the three median policy traces and their c-splines.

Policy CRI is the logged observation value, ``max_CRI`` in the rollout CSV.
That is the max of ``cri_filter_pre``, the previous command's prediction.
The script does not solve AtMotionState for that series. With ``--case7_dir``,
the c-spline CRI is the Case_7 ``MaxCRI`` and the hand follows those joints.
Without it, the spline is the rest-to-rest cubic and its analytic velocity.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", type=str, default="Isaac-Reach-UR10-CRI-F-Play-v0")
parser.add_argument("--task_traj_dir", type=str, required=True)
parser.add_argument("--rollout_dir", type=str, required=True)
parser.add_argument("--env_ids", type=str, required=True)
parser.add_argument("--tags", type=str, required=True)
parser.add_argument("--labels", type=str, default="빠른 쪽,중간,오래 걸리는 쪽")
parser.add_argument("--out_json", type=str, required=True)
parser.add_argument(
    "--case7_dir",
    type=str,
    default=None,
    help="Case_7 KHU_Example_Output. The c-spline is Path_<id>/KHU_Recommend.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

_CMD = ("cmd_x", "cmd_y", "cmd_z", "cmd_qw", "cmd_qx", "cmd_qy", "cmd_qz")


def _rows(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cubic(q0: np.ndarray, q1: np.ndarray, duration: float, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = int(round(duration / dt))
    times = np.arange(count + 1, dtype=np.float64) * dt
    blend = np.clip(times / duration, 0.0, 1.0)
    # h = 3 s^2 - 2 s^3, dh/dt = (6 s - 6 s^2) / T, s = t / T.
    slope = (6.0 * blend - 6.0 * blend * blend) / duration
    blend = 3.0 * blend * blend - 2.0 * blend * blend * blend
    joints = (1.0 - blend)[:, None] * q0 + blend[:, None] * q1
    velocity = slope[:, None] * (q1 - q0)
    return times, joints, velocity


def _arm(rows: list[dict[str, str]]) -> tuple[list[str], np.ndarray]:
    cols = [key for key in rows[0] if key.startswith("q_") and not key.startswith("qd_")]
    names = [col[2:] for col in cols]
    joints = np.array([[float(row[col]) for col in cols] for row in rows], dtype=np.float64)
    return names, joints


def main() -> None:
    env_ids = [int(part) for part in args_cli.env_ids.split(",") if part.strip()]
    tags = [part.strip() for part in args_cli.tags.split(",")]
    labels = [part.strip() for part in args_cli.labels.split(",")]
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    env.reset()
    robot = base.scene["robot"]
    joint_names = list(robot.joint_names)
    body_names = list(robot.body_names)
    ee = body_names.index("ee_link")
    base_body = body_names.index("base_link")
    dt = float(base.step_dt)
    device = robot.data.joint_pos.device
    dtype = robot.data.joint_pos.dtype

    def write_state(arm_names: list[str], arm_q: np.ndarray, arm_qd: np.ndarray) -> None:
        full_q = robot.data.joint_pos.clone()
        full_qd = torch.zeros_like(full_q)
        q = torch.as_tensor(arm_q, device=device, dtype=dtype)
        qd = torch.as_tensor(arm_qd, device=device, dtype=dtype)
        for index, name in enumerate(arm_names):
            joint = joint_names.index(name)
            full_q[0, joint] = q[index]
            full_qd[0, joint] = qd[index]
        robot.write_joint_state_to_sim(full_q, full_qd)
        robot.write_data_to_sim()
        base.sim.forward()
        robot.update(0.0)

    def hand() -> list[float]:
        pos, _ = subtract_frame_transforms(
            robot.data.body_pos_w[:, base_body],
            robot.data.body_quat_w[:, base_body],
            robot.data.body_pos_w[:, ee],
            robot.data.body_quat_w[:, ee],
        )
        return [round(float(value), 4) for value in pos[0].detach().cpu().tolist()]

    def cri_of(arm_names: list[str], arm_q: np.ndarray, arm_qd: np.ndarray) -> float:
        write_state(arm_names, arm_q, arm_qd)
        q_in = robot.data.joint_pos
        qd_in = robot.data.joint_vel
        floor = qd_in.new_tensor(1.0e-10)
        qd_dll = torch.where(qd_in.abs() < floor, torch.copysign(floor, qd_in), qd_in)
        cri = robot.data.solver.RunSolver_CUDA_CRI_AtMotionState(
            q_in.to(dtype=torch.float64), qd_dll.to(dtype=torch.float64)
        )
        if cri is None:
            raise RuntimeError("AtMotionState returned None")
        return float(cri.amax().item())

    groups = []
    for index, env_id in enumerate(env_ids):
        task_rows = _rows(os.path.join(args_cli.task_traj_dir, f"env_{env_id}_traj.csv"))
        roll_rows = _rows(os.path.join(args_cli.rollout_dir, f"env_{env_id}_traj.csv"))
        names, task_q = _arm(task_rows)
        _, roll_q = _arm(roll_rows)
        logged = np.array([float(row["max_CRI"]) for row in roll_rows], dtype=np.float64)
        times = np.array([float(row["sim_time_s"]) for row in roll_rows], dtype=np.float64)
        goal = [float(task_rows[0][key]) for key in _CMD[:3]]
        duration = float(task_rows[-1]["sim_time_s"])
        scaled_cri = None
        if args_cli.case7_dir:
            scaled_path = os.path.join(
                args_cli.case7_dir,
                f"Path_{env_id}",
                "KHU_Recommend",
                "KHU_Collision_Risk_Analyze_Result.csv",
            )
            scaled_rows = _rows(scaled_path)
            spline_t = np.concatenate(
                [np.zeros(1), np.array([float(row["Time"]) for row in scaled_rows], dtype=np.float64)]
            )
            spline_q = np.vstack(
                [
                    task_q[0],
                    np.array(
                        [[float(row[f"Position_{i}"]) for i in range(2, 8)] for row in scaled_rows],
                        dtype=np.float64,
                    ),
                ]
            )
            scaled_cri = [0.0] + [float(row["MaxCRI"]) for row in scaled_rows]
            duration = float(spline_t[-1])
        else:
            spline_t, spline_q, _spline_qd = _cubic(task_q[0], task_q[-1], duration, dt)

        # The first observation is 0. Each logged max_CRI is the certificate the next observation reads.
        policy_cri = [0.0, *logged.tolist()]
        policy_hand = [hand()]
        policy_t = [0.0]
        for step in range(roll_q.shape[0]):
            write_state(names, roll_q[step], np.zeros(len(names)))
            policy_hand.append(hand())
            policy_t.append(float(times[step]))

        spline_cri = []
        spline_hand = []
        for step in range(spline_q.shape[0]):
            if scaled_cri is None:
                spline_cri.append(cri_of(names, spline_q[step], _spline_qd[step]))
            else:
                write_state(names, spline_q[step], np.zeros(len(names)))
                spline_cri.append(scaled_cri[step])
            spline_hand.append(hand())
        print(
            f"[INFO] {tags[index]} env {env_id} policy_max={max(policy_cri):.4f} "
            f"spline_max={max(spline_cri):.4f}",
            flush=True,
        )
        groups.append(
            {
                "id": tags[index],
                "label": labels[index],
                "env": env_id,
                "goal": [round(value, 4) for value in goal],
                "spline_duration_s": duration,
                "policy": {
                    "t": [round(value, 4) for value in policy_t],
                    "cri": [round(value, 4) for value in policy_cri],
                    "hand": policy_hand,
                },
                "spline": {
                    "t": [round(float(value), 4) for value in spline_t],
                    "cri": [round(value, 4) for value in spline_cri],
                    "hand": spline_hand,
                },
            }
        )
    os.makedirs(os.path.dirname(args_cli.out_json) or ".", exist_ok=True)
    with open(args_cli.out_json, "w", encoding="utf-8") as handle:
        json.dump({"dt_s": dt, "cri_limit": 0.96, "groups": groups}, handle)
    print(f"[INFO] wrote {args_cli.out_json}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
