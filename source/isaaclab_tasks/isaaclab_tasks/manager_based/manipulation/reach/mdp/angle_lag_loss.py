# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Delay-only angle gap and the exponential loss on its leaked accumulation.

The path sample is late when the nearest table index is at or behind the
angle-target index. A nearest index past that target is ahead, and the gap
is 0. Hold keeps the gap to ``q_reach``.

``I <- min(I_max, leak * I + lag * dt)``. The behavior-cloning term is
``exp(gain * I) - 1`` while the predicted pose is late, and 0 when that
pose is ahead of the angle target.
"""

from __future__ import annotations

import torch

# Leaked accumulation of the delayed one-step angle gap. Reset and OVF rewind clear it.
ANGLE_I_LEAK = 0.95
ANGLE_I_MAX = 2.0
# I is in rad*s. gain 1 makes a 1 rad*s delay pay e-1.
ANGLE_EXP_GAIN = 1.0


def delayed_angle_gap(
    q: torch.Tensor,
    q_target: torch.Tensor,
    nearest: torch.Tensor,
    target_index: torch.Tensor,
    hold: torch.Tensor,
) -> torch.Tensor:
    """Joint L2 to the angle target when the pose is late. Ahead of the path sample is 0."""
    gap = torch.linalg.norm(q_target - q, dim=-1)
    hold_on = hold if hold.dtype == torch.bool else hold > 0.5
    ahead = (~hold_on) & (nearest > target_index)
    return torch.where(ahead, torch.zeros_like(gap), gap)


def path_ahead(nearest: torch.Tensor, target_index: torch.Tensor, hold: torch.Tensor) -> torch.Tensor:
    """True when the pose is past the path angle target. Hold is never ahead."""
    hold_on = hold if hold.dtype == torch.bool else hold > 0.5
    return (~hold_on) & (nearest > target_index)


def accumulated_delay_loss(
    angle_integral: torch.Tensor,
    lag_pred: torch.Tensor,
    dt: float,
    ahead: torch.Tensor,
) -> torch.Tensor:
    """``exp(gain * I_pred) - 1`` on a late prediction. An ahead prediction has loss 0."""
    integral_pred = (ANGLE_I_LEAK * angle_integral + lag_pred * dt).clamp(max=ANGLE_I_MAX)
    loss = torch.expm1(ANGLE_EXP_GAIN * integral_pred)
    return torch.where(ahead, torch.zeros_like(loss), loss)
