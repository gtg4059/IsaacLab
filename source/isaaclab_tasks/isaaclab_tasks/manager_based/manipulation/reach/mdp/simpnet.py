# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SIMPNet actor trunk for the UR10 reach task.

The trunk embeds six joint-node features and three box obstacles, mixes them
with one cross-attention residual, then runs one message-passing layer on the
kinematic chain. The updated nodes are concatenated with the CRI-F observation
and mapped to joint velocities.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from rsl_rl.models import MLPModel

# 6 joints x 11, then 3 obstacles x 6. The CRI-F vector follows this prefix.
SIMPNET_PREFIX_DIM = 6 * 11 + 3 * 6
_NUM_NODES = 6
_NODE_DIM = 11
_NUM_OBSTACLES = 3
_OBSTACLE_DIM = 6
_EMBED_DIM = 128
# Undirected chain. Each entry lists the neighbors of that joint.
_NEIGHBORS: tuple[tuple[int, ...], ...] = (
    (1,),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4,),
)


class SIMPNetTrunk(nn.Module):
    """Map a flat actor latent to the distribution input."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        if input_dim < SIMPNET_PREFIX_DIM:
            raise ValueError(
                f"SIMPNet latent dim is {input_dim}, which is shorter than the "
                f"{SIMPNET_PREFIX_DIM}-d node and obstacle prefix."
            )
        self.prefix_dim = SIMPNET_PREFIX_DIM
        self.cri_dim = input_dim - SIMPNET_PREFIX_DIM
        self.embed_dim = _EMBED_DIM

        self.mlp_i = nn.Sequential(
            nn.Linear(_NUM_NODES * _NODE_DIM, _EMBED_DIM),
            nn.ELU(),
            nn.Linear(_EMBED_DIM, _EMBED_DIM),
            nn.ELU(),
        )
        self.mlp_ii = nn.Sequential(
            nn.Linear(_NUM_OBSTACLES * _OBSTACLE_DIM, _EMBED_DIM),
            nn.ELU(),
            nn.Linear(_EMBED_DIM, _EMBED_DIM),
            nn.ELU(),
        )
        self.query = nn.Linear(_EMBED_DIM, _EMBED_DIM)
        self.key = nn.Linear(_EMBED_DIM, _EMBED_DIM)
        self.value = nn.Linear(_EMBED_DIM, _EMBED_DIM)
        self.node_proj = nn.Linear(_NODE_DIM, _EMBED_DIM)
        self.phi_e = nn.Sequential(
            nn.Linear(_EMBED_DIM * 2, _EMBED_DIM),
            nn.ELU(),
            nn.Linear(_EMBED_DIM, _EMBED_DIM),
        )
        self.phi_v = nn.Sequential(
            nn.Linear(_EMBED_DIM * 2, _EMBED_DIM),
            nn.ELU(),
            nn.Linear(_EMBED_DIM, _EMBED_DIM),
        )
        self.head = nn.Sequential(
            nn.Linear(_NUM_NODES * _EMBED_DIM + self.cri_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, output_dim),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        nodes = latent[..., : _NUM_NODES * _NODE_DIM].reshape(-1, _NUM_NODES, _NODE_DIM)
        obstacles = latent[..., _NUM_NODES * _NODE_DIM : self.prefix_dim]
        cri = latent[..., self.prefix_dim :]

        config_embed = self.mlp_i(nodes.reshape(-1, _NUM_NODES * _NODE_DIM))
        obstacle_embed = self.mlp_ii(obstacles)
        query = self.query(config_embed)
        key = self.key(obstacle_embed)
        value = self.value(obstacle_embed)
        score = (query * key).sum(dim=-1, keepdim=True) / math.sqrt(self.embed_dim)
        weight = torch.softmax(score, dim=-1)
        attended = weight * value + config_embed

        hidden = self.node_proj(nodes) + attended.unsqueeze(1)
        hidden = self._message_pass(hidden)
        return self.head(torch.cat((hidden.reshape(-1, _NUM_NODES * _EMBED_DIM), cri), dim=-1))

    def _message_pass(self, nodes: torch.Tensor) -> torch.Tensor:
        """One sum-aggregation step along the kinematic chain."""
        messages = []
        for index, neighbors in enumerate(_NEIGHBORS):
            accumulated = None
            for neighbor in neighbors:
                edge = self.phi_e(torch.cat((nodes[:, index], nodes[:, neighbor]), dim=-1))
                accumulated = edge if accumulated is None else accumulated + edge
            messages.append(accumulated)
        stacked = torch.stack(messages, dim=1)
        return self.phi_v(torch.cat((nodes, stacked), dim=-1))


class SIMPNetModel(MLPModel):
    """``MLPModel`` with the SIMPNet trunk in place of the actor MLP.

    Observation normalization and the Gaussian action distribution stay on the
    parent. ``hidden_dims`` still builds the parent MLP, which this class then
    discards.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        output_dim = self.distribution.input_dim if self.distribution is not None else self.mlp[-1].out_features
        self.mlp = SIMPNetTrunk(self._get_latent_dim(), int(output_dim))
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)
