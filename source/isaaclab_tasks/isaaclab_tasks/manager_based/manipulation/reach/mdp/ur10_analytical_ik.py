# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Closed-form UR10 IK. The joint order is shoulder pan, lift, elbow, wrist 1, 2, 3.

The solution is the Universal Robots kinematics in
``ur_kinematics/src/ur_kin.cpp`` (ros-industrial), with the UR10 lengths from
``UR10.json``: d1=0.1273, a2=-0.612, a3=-0.5723, d4=0.163941, d5=0.1157, d6=0.0922.
Position and orientation are the ee_link pose in base_link. The flange solution
is rotated by +90 degrees about its x axis to land on ee_link. Up to eight
solutions are returned; the one nearest the seed is kept when that pose matches.
"""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import matrix_from_quat

_D1 = 0.1273
_A2 = -0.612
_A3 = -0.5723
_D4 = 0.163941
_D5 = 0.1157
_D6 = 0.0922
_ZERO = 1.0e-8
_PI = math.pi
_TWO_PI = 2.0 * math.pi

# A solution is accepted when its own forward kinematics matches the sample.
_ACCEPT_POS = 1.0e-4
_ACCEPT_ROT = 1.0e-3
# ee_link is the flange frame of forward() rotated +90 degrees about the flange x axis.
# The origin is the same point. Measured against the UR10 USD.
_EE_FROM_FLANGE = torch.tensor(
    (
        (1.0, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
    )
)


def _wrap_02pi(q: torch.Tensor) -> torch.Tensor:
    return torch.remainder(q, _TWO_PI)


def _wrap_pi(q: torch.Tensor) -> torch.Tensor:
    return torch.remainder(q + _PI, _TWO_PI) - _PI


def _sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, torch.ones_like(x), torch.where(x < 0, -torch.ones_like(x), torch.zeros_like(x)))


def ur10_forward(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """EE position (..., 3) and rotation (..., 3, 3) of joint angles q (..., 6)."""
    q1, q2, q3, q4, q5, q6 = q.unbind(dim=-1)
    s1, c1 = torch.sin(q1), torch.cos(q1)
    s2, c2 = torch.sin(q2), torch.cos(q2)
    s4, c4 = torch.sin(q4), torch.cos(q4)
    s5, c5 = torch.sin(q5), torch.cos(q5)
    s6, c6 = torch.sin(q6), torch.cos(q6)
    q23 = q2 + q3
    q234 = q23 + q4
    s23, c23 = torch.sin(q23), torch.cos(q23)
    s234, c234 = torch.sin(q234), torch.cos(q234)

    r00 = c234 * c1 * s5 - c5 * s1
    r01 = c6 * (s1 * s5 + c234 * c1 * c5) - s234 * c1 * s6
    r02 = -s6 * (s1 * s5 + c234 * c1 * c5) - s234 * c1 * c6
    px = _D6 * c234 * c1 * s5 - _A3 * c23 * c1 - _A2 * c1 * c2 - _D6 * c5 * s1 - _D5 * s234 * c1 - _D4 * s1
    r10 = c1 * c5 + c234 * s1 * s5
    r11 = -c6 * (c1 * s5 - c234 * c5 * s1) - s234 * s1 * s6
    r12 = s6 * (c1 * s5 - c234 * c5 * s1) - s234 * c6 * s1
    py = _D6 * (c1 * c5 + c234 * s1 * s5) + _D4 * c1 - _A3 * c23 * s1 - _A2 * c2 * s1 - _D5 * s234 * s1
    r20 = -s234 * s5
    r21 = -c234 * s6 - s234 * c5 * c6
    r22 = s234 * c5 * s6 - c234 * c6
    pz = _D1 + _A3 * s23 + _A2 * s2 - _D5 * (c23 * c4 - s23 * s4) - _D6 * s5 * (c23 * s4 + s23 * c4)
    rot = torch.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), dim=-1).reshape(q.shape[:-1] + (3, 3))
    pos = torch.stack((px, py, pz), dim=-1)
    return pos, rot


def _rotation_angle(rot_des: torch.Tensor, rot_fk: torch.Tensor) -> torch.Tensor:
    err = rot_des.transpose(-1, -2) @ rot_fk
    trace = err[..., 0, 0] + err[..., 1, 1] + err[..., 2, 2]
    return torch.acos(((trace - 1.0) * 0.5).clamp(-1.0, 1.0))


def _shoulder(t02, t03, t12, t13) -> tuple[torch.Tensor, torch.Tensor]:
    """Two shoulder angles and a validity mask. Shapes (N, 2)."""
    a = _D6 * t12 - t13
    b = _D6 * t02 - t03
    radius = a * a + b * b
    q = torch.zeros(a.shape[0], 2, device=a.device, dtype=a.dtype)
    valid = torch.ones(a.shape[0], 2, dtype=torch.bool, device=a.device)

    small_a = a.abs() < _ZERO
    small_b = b.abs() < _ZERO
    unreachable = radius < _D4 * _D4

    sqrt_r = radius.clamp(min=1.0e-12).sqrt()
    general_acos = torch.acos((_D4 / sqrt_r).clamp(-1.0, 1.0))
    general_atan = torch.atan2(-b, a)
    q[:, 0] = _wrap_02pi(general_acos + general_atan)
    q[:, 1] = _wrap_02pi(-general_acos + general_atan)
    valid = valid & ~unreachable.unsqueeze(-1)

    b_safe = torch.where(small_b, torch.ones_like(b), b)
    div_a = torch.where((_D4 - b.abs()).abs() < _ZERO, -_sign(b), -_D4 / b_safe)
    asin_ok = div_a.abs() <= 1.0
    arcsin = torch.asin(div_a.clamp(-1.0, 1.0))
    q_a0 = _wrap_02pi(arcsin)
    q_a1 = _PI - arcsin
    q = torch.where(small_a.unsqueeze(-1), torch.stack((q_a0, q_a1), dim=-1), q)
    valid = torch.where(small_a.unsqueeze(-1), asin_ok.unsqueeze(-1).expand_as(valid), valid)

    a_safe = torch.where(small_a, torch.ones_like(a), a)
    div_b = torch.where((_D4 - a.abs()).abs() < _ZERO, _sign(a), _D4 / a_safe)
    acos_ok = div_b.abs() <= 1.0
    arccos = torch.acos(div_b.clamp(-1.0, 1.0))
    use_b = small_b & ~small_a
    q = torch.where(use_b.unsqueeze(-1), torch.stack((arccos, _TWO_PI - arccos), dim=-1), q)
    valid = torch.where(use_b.unsqueeze(-1), acos_ok.unsqueeze(-1).expand_as(valid), valid)
    return q, valid


def _inverse_solutions(pos: torch.Tensor, rot: torch.Tensor, q6_seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """All eight joint solutions. q is (N, 8, 6) in (-pi, pi], valid is (N, 8)."""
    r00, r01, r02 = rot[:, 0, 0], rot[:, 0, 1], rot[:, 0, 2]
    r10, r11, r12 = rot[:, 1, 0], rot[:, 1, 1], rot[:, 1, 2]
    r20, r21, r22 = rot[:, 2, 0], rot[:, 2, 1], rot[:, 2, 2]
    px, py, pz = pos[:, 0], pos[:, 1], pos[:, 2]
    # Same element remap as ur_kinematics::inverse on a row-major forward() matrix.
    t02, t00, t01, t03 = -r00, r01, r02, -px
    t12, t10, t11, t13 = -r10, r11, r12, -py
    t22, t20, t21, t23 = r20, -r21, -r22, pz

    q1, q1_ok = _shoulder(t02, t03, t12, t13)
    s1, c1 = torch.sin(q1), torch.cos(q1)
    numer = t03.unsqueeze(-1) * s1 - t13.unsqueeze(-1) * c1 - _D4
    near_d6 = (numer.abs() - abs(_D6)).abs() < _ZERO
    div5 = torch.where(near_d6, _sign(numer) * (1.0 if _D6 > 0 else -1.0), numer / _D6)
    q5_ok = div5.abs() <= 1.0
    wrist = torch.acos(div5.clamp(-1.0, 1.0))
    q5 = torch.stack((wrist, _TWO_PI - wrist), dim=-1)
    q5_ok = q5_ok.unsqueeze(-1).expand_as(q5)

    s1e, c1e = s1.unsqueeze(-1), c1.unsqueeze(-1)
    s5, c5 = torch.sin(q5), torch.cos(q5)
    axis_a = t01.unsqueeze(-1).unsqueeze(-1) * s1e - t11.unsqueeze(-1).unsqueeze(-1) * c1e
    axis_b = t00.unsqueeze(-1).unsqueeze(-1) * s1e - t10.unsqueeze(-1).unsqueeze(-1) * c1e
    sgn = _sign(s5)
    q6 = _wrap_02pi(torch.atan2(sgn * -axis_a, sgn * axis_b))
    q6 = torch.where(s5.abs() < _ZERO, _wrap_02pi(q6_seed).view(-1, 1, 1).expand_as(q6), q6)
    s6, c6 = torch.sin(q6), torch.cos(q6)

    t02e = t02.unsqueeze(-1).unsqueeze(-1)
    t12e = t12.unsqueeze(-1).unsqueeze(-1)
    t00e = t00.unsqueeze(-1).unsqueeze(-1)
    t10e = t10.unsqueeze(-1).unsqueeze(-1)
    t01e = t01.unsqueeze(-1).unsqueeze(-1)
    t11e = t11.unsqueeze(-1).unsqueeze(-1)
    t03e = t03.unsqueeze(-1).unsqueeze(-1)
    t13e = t13.unsqueeze(-1).unsqueeze(-1)
    mix_x = t00e * c1e + t10e * s1e
    mix_y = t01e * c1e + t11e * s1e
    x04x = -s5 * (t02e * c1e + t12e * s1e) - c5 * (s6 * mix_y - c6 * mix_x)
    x04y = c5 * (t20.unsqueeze(-1).unsqueeze(-1) * c6 - t21.unsqueeze(-1).unsqueeze(-1) * s6) - t22.unsqueeze(-1).unsqueeze(-1) * s5
    p13x = (
        _D5 * (s6 * mix_x + c6 * mix_y)
        - _D6 * (t02e * c1e + t12e * s1e)
        + t03e * c1e
        + t13e * s1e
    )
    p13y = t23.unsqueeze(-1).unsqueeze(-1) - _D1 - _D6 * t22.unsqueeze(-1).unsqueeze(-1) + _D5 * (
        t21.unsqueeze(-1).unsqueeze(-1) * c6 + t20.unsqueeze(-1).unsqueeze(-1) * s6
    )

    c3 = (p13x * p13x + p13y * p13y - _A2 * _A2 - _A3 * _A3) / (2.0 * _A2 * _A3)
    c3 = torch.where((c3.abs() - 1.0).abs() < _ZERO, _sign(c3), c3)
    elbow_ok = c3.abs() <= 1.0
    c3c = c3.clamp(-1.0, 1.0)
    elbow = torch.acos(c3c)
    q3_pair = torch.stack((elbow, _TWO_PI - elbow), dim=-1)
    denom = _A2 * _A2 + _A3 * _A3 + 2.0 * _A2 * _A3 * c3c
    denom_safe = torch.where(denom.abs() < 1.0e-12, torch.ones_like(denom), denom)
    tri_a = _A2 + _A3 * c3c
    tri_b = _A3 * torch.sin(elbow)
    q2_0 = torch.atan2((tri_a * p13y - tri_b * p13x) / denom_safe, (tri_a * p13x + tri_b * p13y) / denom_safe)
    q2_1 = torch.atan2((tri_a * p13y + tri_b * p13x) / denom_safe, (tri_a * p13x - tri_b * p13y) / denom_safe)
    q2_pair = torch.stack((q2_0, q2_1), dim=-1)
    c23 = torch.cos(q2_pair + q3_pair)
    s23 = torch.sin(q2_pair + q3_pair)
    x04x_e = x04x.unsqueeze(-1)
    x04y_e = x04y.unsqueeze(-1)
    q4_pair = torch.atan2(c23 * x04y_e - s23 * x04x_e, x04x_e * c23 + x04y_e * s23)

    q1e = q1.unsqueeze(-1).unsqueeze(-1).expand_as(q2_pair)
    q5e = q5.unsqueeze(-1).expand_as(q2_pair)
    q6e = q6.unsqueeze(-1).expand_as(q2_pair)
    q = torch.stack((q1e, q2_pair, q3_pair, q4_pair, q5e, q6e), dim=-1)
    valid = q1_ok.unsqueeze(-1).unsqueeze(-1) & q5_ok.unsqueeze(-1) & elbow_ok.unsqueeze(-1)
    valid = valid.expand_as(q2_pair)
    q = _wrap_pi(q.reshape(pos.shape[0], 8, 6))
    return q, valid.reshape(pos.shape[0], 8)


def ur10_ee_pose(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ee_link position and rotation in base_link. q is (..., 6)."""
    pos, rot = ur10_forward(q)
    offset = _EE_FROM_FLANGE.to(device=rot.device, dtype=rot.dtype)
    return pos, rot @ offset


def solve_ur10_ik(pos: torch.Tensor, quat: torch.Tensor, q_seed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint angles nearest ``q_seed`` whose ee_link pose matches ``pos`` and ``quat``.

    ``pos`` is (N, 3) and ``quat`` is (N, 4) in wxyz, both in base_link. Returns
    (q, found) with q shaped (N, 6). Rows without a match keep ``q_seed``.
    """
    rot = matrix_from_quat(quat)
    offset = _EE_FROM_FLANGE.to(device=rot.device, dtype=rot.dtype)
    flange = rot @ offset.transpose(-1, -2)
    q_all, valid = _inverse_solutions(pos, flange, q_seed[:, 5])
    flat = q_all.reshape(-1, 6)
    pos_fk, rot_fk = ur10_ee_pose(flat)
    n = pos.shape[0]
    pos_err = torch.linalg.vector_norm(pos_fk - pos.repeat_interleave(8, dim=0), dim=-1)
    rot_err = _rotation_angle(rot.repeat_interleave(8, dim=0), rot_fk)
    ok = valid.reshape(-1) & (pos_err < _ACCEPT_POS) & (rot_err < _ACCEPT_ROT)
    ok = ok.view(n, 8)
    delta = _wrap_pi(q_all - q_seed.unsqueeze(1))
    dist = torch.linalg.vector_norm(delta, dim=-1)
    dist = dist.masked_fill(~ok, float("inf"))
    best = dist.argmin(dim=-1)
    picked = q_all[torch.arange(n, device=pos.device), best]
    found = torch.isfinite(dist.gather(1, best.unsqueeze(-1)).squeeze(-1))
    q = torch.where(found.unsqueeze(-1), picked, q_seed)
    return q, found
