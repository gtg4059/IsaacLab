# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 CRI-F reach. Robot, command ranges, and the IK start live here."""

import math
import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.cri_F_reach_env_cfg import (
    CRIFReachEnvCfg,
    apply_cri_f,
    apply_cri_f_play,
)
from isaaclab_tasks.manager_based.manipulation.reach.cri_reach_env_cfg import _spawn_ur10_base_collider_only
from isaaclab_tasks.manager_based.manipulation.reach.mdp.ik_start import use_ee_ik_reset

##
# Pre-defined configs
##
from isaaclab_assets import UR10_CFG  # isort: skip


_UR10_ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# True: one ee_link pose in the command ranges, then IK.
# False: the joint-offset ranges in _UR10_JOINT_POSITION_RANGE.
# UR10_START_IK=0 or 1 overrides this for a single process.
_UR10_START_IK = True
if os.environ.get("UR10_START_IK") in ("0", "1"):
    _UR10_START_IK = os.environ["UR10_START_IK"] == "1"

_UR10_JOINT_POSITION_RANGE: dict[str, tuple[float, float]] = {
    "shoulder_pan_joint": (-math.pi, math.pi),
    "shoulder_lift_joint": (-math.pi, 0.0),
    "elbow_joint": (-math.pi * 2 / 3, math.pi * 2 / 3),
    "wrist_1_joint": (-math.pi, math.pi),
    "wrist_2_joint": (-math.pi, math.pi),
    "wrist_3_joint": (-math.pi, math.pi),
}


@configclass
class UR10CRIFReachEnvCfg(CRIFReachEnvCfg):
    """UR10 reach with the CRI-F filter off until iteration 12000."""

    def __post_init__(self):
        super().__post_init__()

        # Follow the DLL joint-velocity command with no speed or torque cap.
        # UR10_CFG itself is unchanged. Implicit actuators ignore velocity_limit,
        # so velocity_limit_sim is the value written onto the drive.
        self.scene.robot = UR10_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=UR10_CFG.spawn.replace(
                func=_spawn_ur10_base_collider_only,
                articulation_props=UR10_CFG.spawn.articulation_props.replace(
                    solver_velocity_iteration_count=1,
                ),
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    velocity_limit=1.0e9,
                    velocity_limit_sim=1.0e9,
                    effort_limit=1.0e9,
                    effort_limit_sim=1.0e9,
                    stiffness=0.0,
                    damping=1e25,
                ),
            },
        )
        ee = ["ee_link"]
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ee
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ee
        self.rewards.reach_success_bonus.params["asset_cfg"].body_names = ee

        self.commands.ee_pose.body_name = "ee_link"
        self.commands.ee_pose.origin_body_name = "base_link"
        self.commands.ee_pose.ranges.pos_r = (0.4, 1.1)
        self.commands.ee_pose.ranges.pos_z = (0.2, 1.0)
        self.commands.ee_pose.ranges.max_pos_norm = 1.0
        self.commands.ee_pose.ranges.pos_th = (-math.pi, math.pi)
        self.commands.ee_pose.ranges.roll = (-math.pi, math.pi)
        self.commands.ee_pose.ranges.pitch = (-math.pi, math.pi)
        self.commands.ee_pose.ranges.yaw = (-math.pi, math.pi)

        # Timeout and OVF restore that joint spawn in either mode.
        if _UR10_START_IK:
            use_ee_ik_reset(self, _UR10_ARM_JOINTS, "ee_link")
        else:
            self.events.reset_robot_joints.params["position_range"] = dict(_UR10_JOINT_POSITION_RANGE)
            self.events.reset_robot_joints.params["velocity_range"] = {
                name: (0.0, 0.0) for name in _UR10_JOINT_POSITION_RANGE
            }

        apply_cri_f(
            self,
            joint_names=[".*"],
            ee_body="ee_link",
            arm_links=mdp.UR10_ARM_LINK_NAMES,
        )
        self.actions.arm_action.match_dll_velocity = True
        # USD stops cancel a velocity that points further into the limit.
        # The filter certifies that velocity, so the stop has to be open.
        self.events.release_joint_position_limits = EventTerm(
            func=mdp.release_joint_position_limits,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot"), "limit_rad": 1.0e3},
        )


@configclass
class UR10CRIFReachEnvCfg_PLAY(UR10CRIFReachEnvCfg):
    """UR10 play. One env, no observation noise, filter on, no spawn rewind."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.viewer.eye = (4.5, 4.5, 4.5)
        self.observations.policy.enable_corruption = False
        self.commands.ee_pose.debug_vis = True
        apply_cri_f_play(self)
