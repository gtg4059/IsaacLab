# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Short c-spline expert table for the UR10 CRI-F reach task.

Training reads ``data/ur10_short_spline_expert.npz`` next to this module.
That file is part of the repository, so another machine does not need the
CSV tree. Rebuild it only when the CSVs are available, by passing their root
to :func:`build_table` or ``--root``.

Each path whose last ``Time`` is under 6 s contributes the arm start state,
the final arm joints, and one clipped acceleration command per environment step.
Paths under 4 s are kept whole. A path from 4 s up to 6 s is left out when the
end effector binds the speed scale for 40% or more of that duration.
``Scale_9`` is the 2FG7 point. A sample counts when ``Scale_9`` equals
``MinScale`` and ``MinScale`` is below the analysis cap 2. The interval after
a sample belongs to that sample.
The CSV samples are not on the 1/15 s step, so joint velocity is interpolated
onto that grid from the first sample. The command is
``clip((qd(t+dt) - qd(t)) / (dt * 7.5), -1, 1)``.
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
TIME_LIMIT_S = 6.0
# Paths at or above this duration are dropped when the end effector binds the scale.
_EE_FILTER_FROM_S = 4.0
STEP_DT_S = 1.0 / 15.0
ACTION_SCALE = 7.5
# VelocityMaximumMultiple in the Case_7 analysis file. A sample at this cap was not slowed.
_SCALE_CAP = 2.0
# From ``_EE_FILTER_FROM_S`` on, drop a path at or above this duration share.
_EE_SCALE_FRACTION = 0.40
_NPZ = Path(__file__).resolve().parent / "data" / "ur10_short_spline_expert.npz"
_TIME_COL = 4
_POS_COLS = list(range(6, 12))
_VEL_COLS = list(range(14, 20))
_MIN_SCALE_COL = 131
_EE_SCALE_COL = 140
_USECOLS = [_TIME_COL, *_POS_COLS, *_VEL_COLS, _MIN_SCALE_COL, _EE_SCALE_COL]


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


def _end_effector_scale_fraction(time: np.ndarray, min_scale: np.ndarray, ee_scale: np.ndarray) -> float:
    """Duration share whose binding speed scale is the end-effector point."""
    duration = float(time[-1] - time[0])
    if duration <= 0.0:
        return 0.0
    binding = (np.abs(ee_scale - min_scale) <= 1.0e-3) & (ee_scale > 1.0e-6) & (min_scale < _SCALE_CAP - 1.0e-3)
    return float(np.diff(time)[binding[:-1]].sum() / duration)


def _check_scale_columns(csv_path: Path) -> None:
    with csv_path.open(newline="") as handle:
        header = next(csv.reader(handle))
    if header[_MIN_SCALE_COL] != "MinScale" or header[_EE_SCALE_COL] != "Scale_9":
        raise RuntimeError(
            f"{csv_path} scale columns are {header[_MIN_SCALE_COL]!r} and {header[_EE_SCALE_COL]!r}."
        )


def build_table(root: Path | str, dest: Path | None = None) -> Path:
    """Write the short-spline table from ``Path_*/KHU_Recommend`` CSV files."""
    root = Path(root)
    dest = Path(dest) if dest is not None else _NPZ
    q0_list: list[np.ndarray] = []
    qd0_list: list[np.ndarray] = []
    q_final_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    length_list: list[int] = []
    time_list: list[float] = []
    path_list: list[int] = []
    dropped_time: list[float] = []
    clipped = 0
    commands = 0
    columns_checked = False
    for path_id in range(8192):
        csv_path = root / f"Path_{path_id}" / "KHU_Recommend" / "KHU_Collision_Risk_Analyze_Result.csv"
        if not csv_path.is_file():
            continue
        if not columns_checked:
            _check_scale_columns(csv_path)
            columns_checked = True
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=_USECOLS)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[0] < 2:
            continue
        time = data[:, 0]
        last = float(time[-1])
        if last >= TIME_LIMIT_S or last <= float(time[0]):
            continue
        if last >= _EE_FILTER_FROM_S and _end_effector_scale_fraction(time, data[:, -2], data[:, -1]) >= _EE_SCALE_FRACTION:
            dropped_time.append(last)
            continue
        qd = data[:, 1 + ARM_COLUMNS : 1 + 2 * ARM_COLUMNS]
        raw = _resample_command(time, qd)
        action = np.clip(raw, -1.0, 1.0).astype(np.float32)
        clipped += int(np.count_nonzero(np.abs(raw) > 1.0))
        commands += int(action.size)
        q = data[:, 1 : 1 + ARM_COLUMNS].astype(np.float32)
        qd = qd.astype(np.float32)
        q0_list.append(q[0])
        qd0_list.append(qd[0])
        q_final_list.append(q[-1])
        action_list.append(action)
        length_list.append(int(action.shape[0]))
        time_list.append(float(time[-1]))
        path_list.append(path_id)
    if not path_list:
        raise RuntimeError(f"No c-spline under {TIME_LIMIT_S:.1f} s in {root}.")
    max_len = max(length_list)
    actions = np.zeros((len(path_list), max_len, ARM_COLUMNS), dtype=np.float32)
    for row, action in enumerate(action_list):
        actions[row, : action.shape[0]] = action
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest,
        q0=np.stack(q0_list),
        qd0=np.stack(qd0_list),
        q_final=np.stack(q_final_list),
        actions=actions,
        lengths=np.asarray(length_list, dtype=np.int64),
        times=np.asarray(time_list, dtype=np.float32),
        path_ids=np.asarray(path_list, dtype=np.int64),
        action_scale=np.float32(ACTION_SCALE),
        step_dt=np.float32(STEP_DT_S),
        clipped=np.int64(clipped),
        commands=np.int64(commands),
        dropped_ee=np.int64(len(dropped_time)),
    )
    kept = np.asarray(time_list, dtype=np.float64)
    dropped = np.asarray(dropped_time, dtype=np.float64)
    within = kept < _EE_FILTER_FROM_S
    print(
        f"kept {kept.size} within_4s {int(within.sum())} from_4s_to_6s {int((~within).sum())} "
        f"dropped_ee {dropped.size} "
        f"kept_time_median {float(np.median(kept)):.3f} "
        f"within_4s_median {float(np.median(kept[within])):.3f} "
        f"from_4s_to_6s_median {float(np.median(kept[~within])):.3f} "
        f"dropped_time_median {float(np.median(dropped)) if dropped.size else float('nan'):.3f}"
    )
    return dest


def _resample_command(time: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Acceleration commands on the environment step, from the first sample."""
    duration = float(time[-1] - time[0])
    n_steps = int(np.ceil(duration / STEP_DT_S - 1.0e-8))
    query = np.minimum(np.arange(n_steps + 1, dtype=np.float64) * STEP_DT_S, duration)
    local_time = time - time[0]
    qd_query = np.stack([np.interp(query, local_time, qd[:, joint]) for joint in range(ARM_COLUMNS)], axis=1)
    return np.diff(qd_query, axis=0) / (STEP_DT_S * ACTION_SCALE)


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
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=[_TIME_COL, *_VEL_COLS])
    raw = _resample_command(data[:, 0], data[:, 1:])
    got = table["actions"][row, : int(table["lengths"][row])]
    if not np.allclose(got, np.clip(raw, -1.0, 1.0), atol=1.0e-6):
        raise RuntimeError("Stored expert command does not match the resampled finite difference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the short-spline expert table from KHU CSV files.")
    parser.add_argument(
        "--root",
        default=os.environ.get("CRI_SPLINE_CSV_ROOT"),
        help="Directory that contains Path_*/KHU_Recommend. Defaults to CRI_SPLINE_CSV_ROOT.",
    )
    parser.add_argument("--dest", type=Path, default=_NPZ, help="Output npz path.")
    args = parser.parse_args()
    if not args.root:
        raise SystemExit("Pass --root or set CRI_SPLINE_CSV_ROOT. Training does not need the CSV tree.")
    out = build_table(args.root, args.dest)
    table = np.load(out)
    _check_one(table, Path(args.root))
    times = table["times"]
    print(f"path {out}")
    print(f"paths {len(times)} time_min {float(times.min()):.3f} time_max {float(times.max()):.3f}")
    print(f"max_steps {int(table['lengths'].max())} clipped {int(table['clipped'])} of {int(table['commands'])}")
    print(f"lambda(3.616) {expert_lambda(3.616):.3f} lambda(1) {expert_lambda(1.0):.3f} lambda(2.308) {expert_lambda(2.308):.3f}")
