# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 CRI-F reach whose acceleration command is an inverse-dynamics torque.

The policy still commands joint acceleration. The parent scene applies
``tau = M qdd + C + G`` and leaves the integrated pose in place. ``run_cri_filter``
certifies ``q + qd_end * dt`` at that end velocity.
"""

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.reach.cri_F_reach_env_cfg import apply_cri_f_play

from .cri_f_env_cfg import UR10CRIFReachEnvCfg


@configclass
class UR10CRIFAccReachEnvCfg(UR10CRIFReachEnvCfg):
    """UR10 CRI-F with the parent's torque plant.

    ``commit_pose`` and ``match_dll_velocity`` stay off. Joint position stops
    stay at the UR10 model values the parent writes. Gravity stays off, and the
    arm stiffness and damping stay 0, so the applied torque is the joint force.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action.match_dll_velocity = False
        self.actions.arm_action.commit_pose = False
        # Live share starts at fraction_start. The table also loads from
        # fraction_on on expert_bc_enable. On the path the angle
        # target is one sample ahead of the floor sample. A late arm keeps
        # that same floor-plus-one angle. The path loss is the joint L2
        # from the one-step predicted pose to the nearest spline sample.
        # The ee_link term is an exponential pose reward converted to a
        # loss, scaled to 30% of the behavior-cloning sum. On
        # the path the ee_link target is the nearest spline sample. After
        # the path the joint hold is off and the ee_link target is the
        # pose of q_reach.
        self.commands.ee_pose.expert_fraction = 0.2


@configclass
class UR10CRIFAccReachEnvCfg_PLAY(UR10CRIFAccReachEnvCfg):
    """Play for :class:`UR10CRIFAccReachEnvCfg`. One env, filter on, no pose write-back."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.viewer.eye = (4.5, 4.5, 4.5)
        self.observations.policy.enable_corruption = False
        self.commands.ee_pose.debug_vis = True
        apply_cri_f_play(self)
        self.actions.arm_action.match_dll_velocity = False
        self.actions.arm_action.commit_pose = False
