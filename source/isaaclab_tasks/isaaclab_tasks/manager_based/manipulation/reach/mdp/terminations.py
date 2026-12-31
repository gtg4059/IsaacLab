# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from .rewards import ReachSuccessCriteria, reach_success_criteria

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_CRITERIA_KEYS = (
    "command_name",
    "asset_cfg",
    "max_distance",
    "max_angle_rad",
    "max_lin_vel",
    "max_ang_vel",
    "max_lin_acc",
    "max_ang_acc",
)


def reach_success(
    env: ManagerBasedRLEnv,
    reward_term_name: str = "reach_success_bonus",
    enabled: bool | float = True,
) -> torch.Tensor:
    """Terminate when EE satisfies success thresholds from the reach bonus reward term.

    ``enabled`` false keeps the term registered and returns no dones. CRI-F uses that
    to leave the one-shot phase without dropping the term from the manager.
    """
    if not enabled:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    term_cfg = env.reward_manager.get_term_cfg(reward_term_name)
    func = term_cfg.func
    if isinstance(func, ReachSuccessCriteria):
        return func.compute_success(env, **term_cfg.params)
    params = {key: term_cfg.params[key] for key in _CRITERIA_KEYS if key in term_cfg.params}
    return reach_success_criteria(env, **params)


def CRI_OVF(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.96,
) -> torch.Tensor:
    """Terminate when the OVF CRI peak exceeds ``threshold``.

    The peak is ``cri_ovf_peak`` when that buffer exists: the larger of the
    stored CRI and the certificate saved before a play scale. Otherwise the
    peak is the row maximum of ``asset.data.CRI``.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    peak_fn = getattr(asset.data, "cri_ovf_peak", None)
    if callable(peak_fn):
        return peak_fn() > threshold
    cri = asset.data.CRI
    if cri.ndim == 1:
        return cri > threshold
    result, _ = torch.max(cri, dim=1)
    return result > threshold


def cri_boundary_continue(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 0.96,
) -> torch.Tensor:
    """Keep the episode alive when CRI exceeds ``threshold``.

    The threshold stays on this term for the curriculum and for the OVF rollback.
    Crossing does not end the episode. ``rewind_on_cri`` returns the arm when
    the filter certificate exceeds this coefficient, including during play.
    """
    del asset_cfg, threshold
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
