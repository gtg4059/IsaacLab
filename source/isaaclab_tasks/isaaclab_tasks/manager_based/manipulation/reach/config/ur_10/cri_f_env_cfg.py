# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 CRI-F reach. Robot, command ranges, and the IK start live here."""

import dataclasses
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

# True: one ee_link pose in the command ranges, then the UR10 analytical IK.
# False: the joint-offset ranges in _UR10_JOINT_POSITION_RANGE.
# UR10_START_IK=0 or 1 overrides this for a single process.
_UR10_START_IK = True


def _with_spline_expert(src, fraction: float):
    """Copy the polar command and turn on the short-spline slice."""
    kwargs = {
        field.name: getattr(src, field.name) for field in dataclasses.fields(src) if field.name != "class_type"
    }
    return mdp.SplineExpertPoseCommandCfg(expert_fraction=fraction, **kwargs)


def _analysis_velocity_multiple() -> float:
    """``VelocityMaximumMultiple`` from the Safetics analysis file.

    The DLL rates each joint at ``Joint_Speed_Limit`` and this multiple is the
    analysis cap on that rating.
    """
    import json
    from pathlib import Path

    import isaaclab.assets.articulation as articulation_pkg

    path = Path(articulation_pkg.__file__).resolve().parent / "ST_AnalysisInfo.json"
    basic = json.loads(path.read_text(encoding="utf-8"))["SafeticsAnalysisInfo"]["BasicInfo"]
    multiple = float(basic["VelocityMaximumMultiple"])
    if multiple <= 0.0:
        raise RuntimeError(f"VelocityMaximumMultiple must be positive, got {multiple}")
    return multiple


def _ur10_json_output_limits() -> tuple[dict[str, float], dict[str, float], float]:
    """Joint speed (rad/s), torque (N·m), and the shared position stop (rad).

    Speed is ``Joint_Speed_Limit`` times ``VelocityMaximumMultiple`` from
    ``ST_AnalysisInfo.json``. ``MaxTorque`` in the robot file is N·mm.
    A negative torque entry means no cap. The position stop is
    ``Joint_Max_Limit``; every revolute joint in UR10.json uses the same
    magnitude. Index 0 is the fixed base and is skipped.
    """
    import json
    from pathlib import Path

    import isaaclab.assets.articulation as articulation_pkg

    path = Path(articulation_pkg.__file__).resolve().parent / "Robot_Model" / "UNIVERSAL ROBOTS" / "UR10.json"
    model = json.loads(path.read_text(encoding="utf-8"))["RobotModel"]
    revolute = [i for i, kind in enumerate(model["JointType"]) if kind == "R"]
    if len(revolute) != len(_UR10_ARM_JOINTS):
        raise RuntimeError(
            f"UR10.json has {len(revolute)} revolute joints, expected {len(_UR10_ARM_JOINTS)}"
        )
    multiple = _analysis_velocity_multiple()
    speed: dict[str, float] = {}
    effort: dict[str, float] = {}
    position_stops: list[float] = []
    for name, index in zip(_UR10_ARM_JOINTS, revolute):
        cap = float(model["Joint_Speed_Limit"][index])
        if cap > 0.0:
            speed[name] = cap * multiple
        torque_nmm = float(model["MaxTorque"][index])
        if torque_nmm >= 0.0:
            effort[name] = torque_nmm / 1000.0
        upper = float(model["Joint_Max_Limit"][index])
        lower = float(model["Joint_Min_Limit"][index])
        if upper <= 0.0 or abs(upper + lower) > 1.0e-6:
            raise RuntimeError(f"{name} position limits are not a symmetric stop: {lower}, {upper}")
        position_stops.append(upper)
    if any(abs(stop - position_stops[0]) > 1.0e-6 for stop in position_stops):
        raise RuntimeError(f"UR10 revolute position stops differ: {position_stops}")
    return speed, effort, position_stops[0]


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
    """UR10 reach with the CRI-F filter off until the curriculum turns it on."""

    def __post_init__(self):
        super().__post_init__()

        # The certificate is a torque step at zero gravity, so this scene has no gravity.
        # The rigid-body flag matches, in case a link still carries the USD setting.
        self.sim.gravity = (0.0, 0.0, 0.0)
        # One physics step is the 1/15 s the DLL certifies. This overwrites the
        # base assignment with the same values.
        self.decimation = 1
        self.sim.dt = 1.0 / 15.0
        self.sim.render_interval = self.decimation

        # Joint_Speed_Limit times VelocityMaximumMultiple, and MaxTorque.
        # UR10_CFG itself is unchanged. Implicit actuators ignore velocity_limit,
        # so velocity_limit_sim is the value written onto the drive.
        # Joint friction is cleared so it does not add a torque the inverse dynamics omitted.
        speed_limit, effort_limit, position_stop = _ur10_json_output_limits()
        # PhysX self-collision is off. At the IK pose it pushed wrist_2 by 0.15 rad
        # in one step, which the torque step does not contain. The DLL still
        # evaluates that overlap as CRI.
        self.scene.robot = UR10_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=UR10_CFG.spawn.replace(
                rigid_props=UR10_CFG.spawn.rigid_props.replace(disable_gravity=True),
                articulation_props=UR10_CFG.spawn.articulation_props.replace(
                    enabled_self_collisions=False,
                    # One velocity iteration left the wrist acceleration off the
                    # inverse-dynamics step. Eight iterations close that chain,
                    # the ±2π stop, and the joint speed cap inside this 1/15 s step.
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=8,
                ),
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    velocity_limit=speed_limit,
                    velocity_limit_sim=speed_limit,
                    effort_limit=effort_limit,
                    effort_limit_sim=effort_limit,
                    stiffness=0.0,
                    damping=0.0,
                    friction=0.0,
                    dynamic_friction=0.0,
                    viscous_friction=0.0,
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

        # A timeout or an OVF end draws a new IK pose.
        if _UR10_START_IK:
            use_ee_ik_reset(self, _UR10_ARM_JOINTS, "ee_link", ik_solver="analytical")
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
        # The plant is the inverse-dynamics torque. Writing the end velocity would replace that step.
        self.actions.arm_action.match_dll_velocity = False
        # PhysX keeps the pose it integrated. The certificate is not written back.
        self.actions.arm_action.commit_pose = False
        self.actions.arm_action.joint_speed_limit = speed_limit
        self.actions.arm_action.joint_effort_limit = effort_limit
        # USD stops are replaced by Joint_Min_Limit and Joint_Max_Limit.
        self.events.release_joint_position_limits = EventTerm(
            func=mdp.release_joint_position_limits,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot"), "limit_rad": position_stop},
        )
        # Live share starts at fraction_start. The table also loads from
        # fraction_on on expert_bc_enable.
        self.commands.ee_pose = _with_spline_expert(self.commands.ee_pose, 0.2)
        # Weight starts at lambda_start. expert_bc_enable writes a flat
        # lambda_start, then lambda_on at _FILTER_ON_STEP.
        # On the path the angle target is one sample ahead of the floor
        # sample. A late arm keeps that same floor-plus-one angle. The path
        # loss is the joint L2 from the one-step predicted pose to the
        # nearest spline sample. The ee_link term is an exponential pose
        # reward converted to a loss, scaled to 30% of the
        # behavior-cloning sum. On the path the ee_link target is the
        # nearest spline sample. After the path the joint hold is off and
        # the ee_link target is the pose of q_reach.
        self.commands.ee_pose.expert_lambda_max = 0.2
        self.commands.ee_pose.expert_lambda_min = 0.2
        self.commands.ee_pose.expert_closed_loop = True
        self.commands.ee_pose.expert_path_balance = True
        self.commands.ee_pose.expert_bc_time_gain = 4.0
        self.commands.ee_pose.expert_bc_ee_gain = 0.30


@configclass
class UR10CRIFReachEnvCfg_PLAY(UR10CRIFReachEnvCfg):
    """UR10 play. One env, no observation noise, filter on, episode ends above OVF."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.viewer.eye = (4.5, 4.5, 4.5)
        self.observations.policy.enable_corruption = False
        self.commands.ee_pose.debug_vis = True
        self.commands.ee_pose.expert_fraction = 0.0
        apply_cri_f_play(self)
