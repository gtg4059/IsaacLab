# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Fill inverse-dynamics torque into the short-spline expert table.

Each path step writes the stored ``q`` and ``qd``, reads ``M``, ``C``, and
``G``, and stores ``tau = M qdd + C + G``. The reach hold uses ``q_reach``,
``qd = 0``, and ``qdd = 0``. The CRI-F scene has gravity off, so ``G`` is 0.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Fill tau and tau_reach in the spline expert table.")
parser.add_argument("--task", type=str, default="Isaac-Reach-UR10-CRI-F-v0")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument(
    "--table",
    type=Path,
    default=None,
    help="Expert npz. Defaults to the table shipped with isaaclab_tasks.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.manager_based.manipulation.reach.spline_expert_table import (  # noqa: E402
    load_table,
    qdd_from_table_qd,
    table_path,
)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

_ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


def _arm_ids(robot) -> torch.Tensor:
    joint_ids, resolved = robot.find_joints(list(_ARM_JOINTS), preserve_order=True)
    if len(joint_ids) != len(_ARM_JOINTS):
        raise RuntimeError(f"Expert joints {_ARM_JOINTS} resolved to {resolved}.")
    return torch.tensor(joint_ids, device=robot.device, dtype=torch.long)


def _write_arm(robot, arm_ids: torch.Tensor, q: torch.Tensor, qd: torch.Tensor) -> None:
    joint_pos = robot.data.joint_pos.clone()
    joint_vel = robot.data.joint_vel.clone()
    joint_pos[:, arm_ids] = q
    joint_vel[:, arm_ids] = qd
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot._physics_sim_view.update_articulations_kinematic()


def _torque(robot, arm_ids: torch.Tensor, qdd: torch.Tensor) -> torch.Tensor:
    n = int(robot.num_joints)
    qdd_full = torch.zeros(qdd.shape[0], n, device=qdd.device, dtype=qdd.dtype)
    qdd_full[:, arm_ids] = qdd
    mass, bias = robot.data._cbf_mass_bias(n, qdd_full)
    tau_full = torch.bmm(mass, qdd_full.unsqueeze(-1)).squeeze(-1) + bias
    return tau_full[:, arm_ids]


def _fill_batch(
    robot,
    arm_ids: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    qdd: torch.Tensor,
) -> torch.Tensor:
    _write_arm(robot, arm_ids, q, qd)
    return _torque(robot, arm_ids, qdd)


def main() -> None:
    dest = Path(args_cli.table) if args_cli.table is not None else table_path()
    table = load_table(dest)
    lengths = np.asarray(table["lengths"])
    q = np.asarray(table["q"])
    qd = np.asarray(table["qd"])
    if "qdd" in table.files:
        qdd = np.asarray(table["qdd"])
    else:
        qdd = qdd_from_table_qd(qd, lengths)
    q_reach = np.asarray(table["q_reach"] if "q_reach" in table.files else table["q_final"])
    n_path = int(q.shape[0])
    max_len = int(qdd.shape[1])
    tau = np.zeros_like(qdd, dtype=np.float32)
    tau_reach = np.zeros((n_path, qdd.shape[2]), dtype=np.float32)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.commands.ee_pose.expert_fraction = 0.0
    env = gym.make(args_cli.task, cfg=env_cfg)
    base = env.unwrapped
    env.reset()
    robot = base.scene["robot"]
    arm_ids = _arm_ids(robot)
    n_env = int(base.num_envs)
    print(f"[INFO] joints {list(robot.joint_names)} arm {arm_ids.tolist()}", flush=True)

    jobs: list[tuple[int, int]] = []
    for path in range(n_path):
        for step in range(int(lengths[path])):
            jobs.append((path, step))
    print(f"[INFO] path steps {len(jobs)} reach holds {n_path}", flush=True)

    for start in range(0, len(jobs), n_env):
        batch = jobs[start : start + n_env]
        count = len(batch)
        q_b = torch.zeros(n_env, 6, device=base.device)
        qd_b = torch.zeros(n_env, 6, device=base.device)
        qdd_b = torch.zeros(n_env, 6, device=base.device)
        for row, (path, step) in enumerate(batch):
            q_b[row] = torch.as_tensor(q[path, step], device=base.device)
            qd_b[row] = torch.as_tensor(qd[path, step], device=base.device)
            qdd_b[row] = torch.as_tensor(qdd[path, step], device=base.device)
        tau_b = _fill_batch(robot, arm_ids, q_b, qd_b, qdd_b)
        for row, (path, step) in enumerate(batch):
            tau[path, step] = tau_b[row].detach().cpu().numpy()
        if start == 0 or (start // n_env) % 50 == 0:
            print(f"[INFO] filled {min(start + count, len(jobs))} / {len(jobs)}", flush=True)

    zeros = torch.zeros(n_env, 6, device=base.device)
    for start in range(0, n_path, n_env):
        count = min(n_env, n_path - start)
        q_b = torch.zeros(n_env, 6, device=base.device)
        q_b[:count] = torch.as_tensor(q_reach[start : start + count], device=base.device)
        tau_b = _fill_batch(robot, arm_ids, q_b, zeros, zeros)
        tau_reach[start : start + count] = tau_b[:count].detach().cpu().numpy()

    payload = {name: np.array(table[name]) for name in table.files}
    payload["qdd"] = qdd.astype(np.float32)
    payload["tau"] = tau
    payload["q_reach"] = q_reach.astype(np.float32)
    payload["tau_reach"] = tau_reach
    np.savez(dest, **payload)
    print(
        f"[INFO] wrote {dest} tau_abs_max {float(np.max(np.abs(tau))):.3f} "
        f"tau_reach_abs_max {float(np.max(np.abs(tau_reach))):.3f} max_len {max_len}",
        flush=True,
    )
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
