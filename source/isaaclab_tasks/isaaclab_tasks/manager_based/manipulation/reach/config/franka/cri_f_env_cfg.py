# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka CRI-F reach. The robot follows :data:`FRANKA_PANDA_CFG`."""

import math

from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.reach.cri_F_reach_env_cfg import (
    CRIFReachEnvCfg,
    apply_cri_f,
    apply_cri_f_play,
)
from isaaclab_tasks.manager_based.manipulation.reach.mdp.ik_start import use_ee_ik_reset

##
# Pre-defined configs
##
from isaaclab_assets import FRANKA_PANDA_CFG  # isort: skip


# Child link of each Panda revolute joint, then the hand. Fingers stay out.
_PANDA_ARM_LINKS: tuple[str, ...] = (
    "panda_link1",
    "panda_link2",
    "panda_link3",
    "panda_link4",
    "panda_link5",
    "panda_link6",
    "panda_link7",
    "panda_hand",
)


@configclass
class FrankaCRIFReachEnvCfg(CRIFReachEnvCfg):
    """Franka Panda reach with the shared CRI-F filter and curriculum."""

    def __post_init__(self):
        super().__post_init__()
        """Isaac Lab Panda: default pose, hand along +z, arm joints only."""
        # The Panda asset already enables self-collision. State it on this robot config.
        self.scene.robot = FRANKA_PANDA_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=FRANKA_PANDA_CFG.spawn.replace(
                articulation_props=FRANKA_PANDA_CFG.spawn.articulation_props.replace(
                    enabled_self_collisions=True,
                ),
            ),
        )
        hand = ["panda_hand"]
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = hand
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = hand
        self.rewards.reach_success_bonus.params["asset_cfg"].body_names = hand
        self.commands.ee_pose.body_name = "panda_hand"
        self.commands.ee_pose.origin_body_name = "panda_link0"
        self.commands.ee_pose.ranges.pos_r = (0.2, 0.75)
        self.commands.ee_pose.ranges.pos_z = (0.2, 0.75)
        self.commands.ee_pose.ranges.max_pos_norm = 0.8
        self.commands.ee_pose.ranges.pos_th = (-math.pi, math.pi)
        self.commands.ee_pose.ranges.roll = (-math.pi, math.pi)
        self.commands.ee_pose.ranges.pitch = (-math.pi, math.pi)
        self.commands.ee_pose.ranges.yaw = (-math.pi, math.pi)
        # Fresh spawn: one panda_hand pose in the position and angle ranges above, then IK.
        # A timeout draws a new IK pose. A CRI rollback restores this episode's spawn.
        arm = [
            name
            for name in FRANKA_PANDA_CFG.init_state.joint_pos
            if name.startswith("panda_joint") and "*" not in name
        ]
        use_ee_ik_reset(self, arm, "panda_hand")
        # The arm command is inverse-dynamics torque. Zero drive gains so the
        # position and velocity targets do not add a joint force. The hand stays PD.
        actuators = dict(self.scene.robot.actuators)
        actuators["panda_shoulder"] = actuators["panda_shoulder"].replace(stiffness=0.0, damping=0.0)
        actuators["panda_forearm"] = actuators["panda_forearm"].replace(stiffness=0.0, damping=0.0)
        self.scene.robot.actuators = actuators
        apply_cri_f(self, joint_names=["panda_joint.*"], ee_body="panda_hand", arm_links=_PANDA_ARM_LINKS)


@configclass
class FrankaCRIFReachEnvCfg_PLAY(FrankaCRIFReachEnvCfg):
    """Franka play. One env, no observation noise, filter on, rollback above OVF."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        apply_cri_f_play(self)
