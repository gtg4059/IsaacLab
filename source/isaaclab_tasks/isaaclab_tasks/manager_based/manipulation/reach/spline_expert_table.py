# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Short c-spline expert table for the UR10 CRI-F reach task.

Training reads ``data/ur10_short_spline_expert.npz`` next to this module.
That file is part of the repository, so another machine does not need the
CSV tree. Rebuild it only when the CSVs are available, by passing their root
to :func:`build_table` or ``--root``.

The slowest 20% by the last ``Time`` are left out. A path at or above 6 s is
also left out when the CRI duration is at least 1.5 times the original motion.
The CRI duration is the last ``Time`` minus the first. The original duration is
``Orig_MotionTime_s`` in the Case_7 summary. Each kept path contributes the arm
start state, the final arm joints, and one clipped acceleration command per
environment step.
The CSV samples are not on the 1/15 s step, so joint position and velocity
are interpolated onto that grid from the first sample. ``qdd`` is
``(qd(t+dt) - qd(t)) / dt`` in rad/s², without the 7.5 clip. The stored
``actions`` remain ``clip(qdd / 7.5, -1, 1)``. ``tau`` is the inverse-dynamics
torque of that ``q``, ``qd``, and ``qdd``. ``q_reach`` is the joint angle at
the end of the path. ``tau_reach`` is the torque at ``q_reach``, ``qd = 0``,
``qdd = 0``.
``q`` and ``qd`` keep one extra sample past the last command, the pose at
the end of the path.
Arm joints are ``Position_2``..``Position_7`` and ``Velocity_2``..``Velocity_7``,
in the order shoulder pan, shoulder lift, elbow, wrist 1, wrist 2, wrist 3.
``times`` is the last ``Time`` value, the same duration the reach comparison uses.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

ARM_COLUMNS = 6
# Longest fraction of the spline times, dropped before the 6 s rule.
_SLOWEST_FRACTION = 0.20
# Paths at or above this spline time are dropped when the CRI motion is 1.5 times the original.
_LONG_S = 6.0
# CRI duration / original duration. At this multiple the long motion is left out.
_SLOWDOWN = 1.5
STEP_DT_S = 1.0 / 15.0
ACTION_SCALE = 7.5
_NPZ = Path(__file__).resolve().parent / "data" / "ur10_short_spline_expert.npz"
_ORIG_SUMMARY = Path("/home/robotics/Case_7/KHU_Example_Output/KHU_Example_Summary.csv")
_TIME_COL = 4
_POS_COLS = list(range(6, 12))
_VEL_COLS = list(range(14, 20))
_USECOLS = [_TIME_COL, *_POS_COLS, *_VEL_COLS]


def expert_lambda(
    ratio: float,
    r_ref: float = 3.616,
    lambda_max: float = 1.0,
    lambda_min: float = 0.0,
) -> float:
    """``max(lambda_min, lambda_max * clip((ratio - 1) / (r_ref - 1), 0, 1))``."""
    span = float(r_ref) - 1.0
    floor = float(lambda_min)
    cap = float(lambda_max)
    if floor > cap:
        floor = cap
    if span <= 0.0:
        return floor
    scale = (float(ratio) - 1.0) / span
    if scale < 0.0:
        scale = 0.0
    elif scale > 1.0:
        scale = 1.0
    weight = cap * scale
    if weight < floor:
        return floor
    return weight


def table_path() -> Path:
    return _NPZ


def _load_orig_times(summary: Path) -> dict[int, float]:
    """Original motion duration by path, from the Case_7 summary."""
    if not summary.is_file():
        raise FileNotFoundError(f"Original motion times are missing: {summary}")
    with summary.open(newline="") as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames is None or "Orig_MotionTime_s" not in rows.fieldnames:
            raise RuntimeError(f"{summary} has no Orig_MotionTime_s column.")
        return {int(row["PathIndex"]): float(row["Orig_MotionTime_s"]) for row in rows}


def _spline_clock(csv_path: Path) -> tuple[float, float] | None:
    """Last ``Time`` and CRI duration. ``None`` when the file has fewer than two samples."""
    time = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=_TIME_COL)
    time = np.atleast_1d(time)
    if time.shape[0] < 2 or float(time[-1]) <= float(time[0]):
        return None
    return float(time[-1]), float(time[-1] - time[0])


def _kept_ids(root: Path, orig_times: dict[int, float]) -> tuple[set[int], dict[str, float]]:
    """Paths left after the slowest 20% and the long 1.5x rule."""
    clock: list[tuple[int, float, float]] = []
    for path_id in range(8192):
        csv_path = root / f"Path_{path_id}" / "KHU_Recommend" / "KHU_Collision_Risk_Analyze_Result.csv"
        if not csv_path.is_file():
            continue
        measured = _spline_clock(csv_path)
        if measured is None:
            continue
        last, duration = measured
        orig = orig_times.get(path_id)
        if orig is None or orig <= 0.0:
            raise RuntimeError(f"Path_{path_id} has no original motion time.")
        clock.append((path_id, last, duration / orig))
    if not clock:
        raise RuntimeError(f"No c-spline CSV under {root}.")
    order = sorted(clock, key=lambda row: (row[1], row[0]))
    n_slow = int(round(len(order) * _SLOWEST_FRACTION))
    slow_ids = {row[0] for row in order[-n_slow:]} if n_slow else set()
    kept: set[int] = set()
    long_scaled = 0
    for path_id, last, ratio in clock:
        if path_id in slow_ids:
            continue
        if last >= _LONG_S and ratio >= _SLOWDOWN:
            long_scaled += 1
            continue
        kept.add(path_id)
    stats = {
        "paths": float(len(clock)),
        "dropped_slowest": float(n_slow),
        "slowest_time_s": float(order[-n_slow][1]) if n_slow else float("nan"),
        "dropped_long_scaled": float(long_scaled),
        "kept_ge_6s": float(sum(1 for path_id, last, _ratio in clock if path_id in kept and last >= _LONG_S)),
    }
    return kept, stats


def build_table(root: Path | str, dest: Path | None = None, orig_summary: Path | str | None = None) -> Path:
    """Write the spline table from ``Path_*/KHU_Recommend`` CSV files."""
    root = Path(root)
    dest = Path(dest) if dest is not None else _NPZ
    orig_times = _load_orig_times(Path(orig_summary) if orig_summary is not None else _ORIG_SUMMARY)
    kept_ids, stats = _kept_ids(root, orig_times)
    q0_list: list[np.ndarray] = []
    qd0_list: list[np.ndarray] = []
    q_final_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    q_list: list[np.ndarray] = []
    qd_list: list[np.ndarray] = []
    qdd_list: list[np.ndarray] = []
    length_list: list[int] = []
    time_list: list[float] = []
    path_list: list[int] = []
    clipped = 0
    commands = 0
    for path_id in range(8192):
        if path_id not in kept_ids:
            continue
        csv_path = root / f"Path_{path_id}" / "KHU_Recommend" / "KHU_Collision_Risk_Analyze_Result.csv"
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=_USECOLS)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        time = data[:, 0]
        qd = data[:, 1 + ARM_COLUMNS : 1 + 2 * ARM_COLUMNS]
        raw = _resample_command(time, qd)
        action = np.clip(raw, -1.0, 1.0).astype(np.float32)
        clipped += int(np.count_nonzero(np.abs(raw) > 1.0))
        commands += int(action.size)
        q = data[:, 1 : 1 + ARM_COLUMNS].astype(np.float32)
        qd = qd.astype(np.float32)
        q_grid, qd_grid = _resample_state(time, q, qd)
        q0_list.append(q[0])
        qd0_list.append(qd[0])
        q_final_list.append(q[-1])
        action_list.append(action)
        q_list.append(q_grid)
        qd_list.append(qd_grid)
        qdd_list.append(_qdd_from_qd(qd_grid).astype(np.float32))
        length_list.append(int(action.shape[0]))
        time_list.append(float(time[-1]))
        path_list.append(path_id)
    if not path_list:
        raise RuntimeError(f"No c-spline left after the slowest-20% and 6 s rules in {root}.")
    max_len = max(length_list)
    actions = np.zeros((len(path_list), max_len, ARM_COLUMNS), dtype=np.float32)
    q_grid = np.zeros((len(path_list), max_len + 1, ARM_COLUMNS), dtype=np.float32)
    qd_grid = np.zeros((len(path_list), max_len + 1, ARM_COLUMNS), dtype=np.float32)
    qdd = np.zeros((len(path_list), max_len, ARM_COLUMNS), dtype=np.float32)
    for row, action in enumerate(action_list):
        actions[row, : action.shape[0]] = action
        q_grid[row, : q_list[row].shape[0]] = q_list[row]
        qd_grid[row, : qd_list[row].shape[0]] = qd_list[row]
        qdd[row, : qdd_list[row].shape[0]] = qdd_list[row]
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest,
        q0=np.stack(q0_list),
        qd0=np.stack(qd0_list),
        q_final=np.stack(q_final_list),
        q_reach=np.stack(q_final_list),
        q=q_grid,
        qd=qd_grid,
        qdd=qdd,
        actions=actions,
        lengths=np.asarray(length_list, dtype=np.int64),
        times=np.asarray(time_list, dtype=np.float32),
        path_ids=np.asarray(path_list, dtype=np.int64),
        action_scale=np.float32(ACTION_SCALE),
        step_dt=np.float32(STEP_DT_S),
        clipped=np.int64(clipped),
        commands=np.int64(commands),
        dropped_slowest=np.int64(stats["dropped_slowest"]),
        dropped_long_scaled=np.int64(stats["dropped_long_scaled"]),
    )
    kept = np.asarray(time_list, dtype=np.float64)
    print(
        f"kept {kept.size} of {int(stats['paths'])} "
        f"dropped_slowest {int(stats['dropped_slowest'])} cutoff {stats['slowest_time_s']:.3f} "
        f"dropped_long_scaled {int(stats['dropped_long_scaled'])} "
        f"kept_ge_6s {int(stats['kept_ge_6s'])} "
        f"kept_time_median {float(np.median(kept)):.3f} "
        f"kept_time_mean {float(kept.mean()):.3f} "
        f"kept_time_min {float(kept.min()):.3f} kept_time_max {float(kept.max()):.3f}"
    )
    return dest


def _resample_state(time: np.ndarray, q: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joint position and velocity on the environment step, including the last sample."""
    duration = float(time[-1] - time[0])
    n_steps = int(np.ceil(duration / STEP_DT_S - 1.0e-8))
    query = np.minimum(np.arange(n_steps + 1, dtype=np.float64) * STEP_DT_S, duration)
    local_time = time - time[0]
    q_query = np.stack([np.interp(query, local_time, q[:, joint]) for joint in range(ARM_COLUMNS)], axis=1)
    qd_query = np.stack([np.interp(query, local_time, qd[:, joint]) for joint in range(ARM_COLUMNS)], axis=1)
    return q_query.astype(np.float32), qd_query.astype(np.float32)


def _resample_command(time: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Acceleration commands on the environment step, from the first sample."""
    return _qdd_from_qd(_resample_qd(time, qd)) / ACTION_SCALE


def _resample_qd(time: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Joint velocity on the environment step, including the last sample."""
    duration = float(time[-1] - time[0])
    n_steps = int(np.ceil(duration / STEP_DT_S - 1.0e-8))
    query = np.minimum(np.arange(n_steps + 1, dtype=np.float64) * STEP_DT_S, duration)
    local_time = time - time[0]
    return np.stack([np.interp(query, local_time, qd[:, joint]) for joint in range(ARM_COLUMNS)], axis=1)


def _qdd_from_qd(qd_grid: np.ndarray) -> np.ndarray:
    """Joint acceleration of each command step, in rad/s²."""
    return np.diff(qd_grid, axis=0) / STEP_DT_S


def qdd_from_table_qd(qd: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """``qdd`` for every stored path. Unused tail steps stay 0."""
    qdd = np.zeros((qd.shape[0], qd.shape[1] - 1, qd.shape[2]), dtype=np.float32)
    for row, length in enumerate(lengths):
        n = int(length)
        qdd[row, :n] = _qdd_from_qd(qd[row, : n + 1]).astype(np.float32)
    return qdd


def load_table(path: Path | None = None) -> np.lib.npyio.NpzFile:
    """Load the expert table shipped with the repository."""
    path = Path(path) if path is not None else _NPZ
    if not path.is_file():
        raise FileNotFoundError(
            f"Short-spline expert table is missing: {path}. "
            "Clone the repository that contains this file, or rebuild it with "
            "`python spline_expert_table.py --root <KHU_Example_Output>`."
        )
    return np.load(path)


def _check_one(table: np.lib.npyio.NpzFile, root: Path) -> None:
    """Recompute one stored command from its CSV."""
    row = int(np.where(table["path_ids"] == 3249)[0][0])
    csv_path = root / "Path_3249" / "KHU_Recommend" / "KHU_Collision_Risk_Analyze_Result.csv"
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=_USECOLS)
    raw = _resample_command(data[:, 0], data[:, 1 + ARM_COLUMNS :])
    got = table["actions"][row, : int(table["lengths"][row])]
    if not np.allclose(got, np.clip(raw, -1.0, 1.0), atol=1.0e-6):
        raise RuntimeError("Stored expert command does not match the resampled finite difference.")
    if "q" not in table.files or "qd" not in table.files:
        raise RuntimeError("Expert table is missing the joint path used to match the current state.")
    q_grid, qd_grid = _resample_state(data[:, 0], data[:, 1 : 1 + ARM_COLUMNS], data[:, 1 + ARM_COLUMNS :])
    if not np.allclose(table["q"][row, : q_grid.shape[0]], q_grid, atol=1.0e-5):
        raise RuntimeError("Stored expert position does not match the resampled path.")
    if not np.allclose(table["qd"][row, : qd_grid.shape[0]], qd_grid, atol=1.0e-5):
        raise RuntimeError("Stored expert velocity does not match the resampled path.")
    if "qdd" not in table.files:
        raise RuntimeError("Expert table is missing qdd.")
    qdd = _qdd_from_qd(qd_grid).astype(np.float32)
    if not np.allclose(table["qdd"][row, : qdd.shape[0]], qdd, atol=1.0e-5):
        raise RuntimeError("Stored expert acceleration does not match the resampled path.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the short-spline expert table from KHU CSV files.")
    parser.add_argument(
        "--root",
        default=os.environ.get("CRI_SPLINE_CSV_ROOT"),
        help="Directory that contains Path_*/KHU_Recommend. Defaults to CRI_SPLINE_CSV_ROOT.",
    )
    parser.add_argument("--dest", type=Path, default=_NPZ, help="Output npz path.")
    parser.add_argument(
        "--orig-summary",
        type=Path,
        default=_ORIG_SUMMARY,
        help="Case_7 KHU_Example_Summary.csv. Orig_MotionTime_s is the original duration.",
    )
    args = parser.parse_args()
    if not args.root:
        raise SystemExit("Pass --root or set CRI_SPLINE_CSV_ROOT. Training does not need the CSV tree.")
    out = build_table(args.root, args.dest, args.orig_summary)
    table = np.load(out)
    _check_one(table, Path(args.root))
    times = table["times"]
    print(f"path {out}")
    print(f"paths {len(times)} time_min {float(times.min()):.3f} time_max {float(times.max()):.3f}")
    print(f"max_steps {int(table['lengths'].max())} clipped {int(table['clipped'])} of {int(table['commands'])}")
    print(f"lambda(3.616) {expert_lambda(3.616):.3f} lambda(1) {expert_lambda(1.0):.3f} lambda(2.308) {expert_lambda(2.308):.3f}")
