# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 CRI-F reach whose policy command is joint velocity.

The parent scene is the CRI-F UR10 reach. This plant writes the sent velocity
onto a stiffness-0, damping-1e25 drive. ``run_cri_filter`` certifies
``q + qd_cmd * dt`` at that velocity. The short-spline expert uses the same
start and goal as the torque plant. On the path the behavior-cloning angle
target is one sample ahead of the floor sample. A late arm keeps that
same floor-plus-one angle.
The path loss is the joint L2 from the one-step predicted pose to the
nearest spline sample. The ee_link term is an exponential pose reward
converted to a loss, scaled to 30% of the behavior-cloning sum. On the
path the ee_link target is the nearest spline
sample. After the path the joint hold is off and the ee_link target is
the pose of ``q_reach``. A late arm whose packed target is already
``q_reach`` keeps that ee_link hold.
On the path the speed loss is the per-joint signed shortfall below the
nearest-sample table speed, and only while the pose stays on that path.
A faster command in the same direction pays 0. After the hold, a
remaining joint gap above 0.05 rad pays the shortfall of the speed
toward ``q_reach`` below the remaining-distance speed floor. Inside that
gap the floor turns off and a joint speed above 0.20 rad/s pays.
The time loss is the path-progress lag behind a clock faster than the
spline, times a gain that exceeds the ``is_alive`` cost of that delay.
The clock is episode elapsed time. An OVF peak above 1.2 ends the episode
and pays ``termination_penalty`` −300. An OVF end at or before 1.0 s pays
2 times that weight. That episode stays out of the path loss and enters
the behavior-cloning OVF loss. A timeout still enters the path loss, the
time loss, and the speed loss and pays no miss penalty.
"""

from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.cri_F_reach_env_cfg import (
    apply_cri_f_play,
    apply_cri_f_vel,
)

from .cri_f_env_cfg import UR10CRIFReachEnvCfg, _ur10_json_output_limits


@configclass
class UR10CRIFVelReachEnvCfg(UR10CRIFReachEnvCfg):
    """UR10 CRI-F with a joint-velocity drive and the library velocity QP."""

    def __post_init__(self):
        super().__post_init__()
        speed_limit, effort_limit, _position_stop = _ur10_json_output_limits()
        # UR10_CFG tracks a velocity target with this damping. The torque plant
        # set damping to 0 so the inverse-dynamics torque was the only joint force.
        self.scene.robot.actuators["arm"] = self.scene.robot.actuators["arm"].replace(
            stiffness=0.0,
            damping=1e25,
        )
        apply_cri_f_vel(
            self,
            joint_names=[".*"],
            ee_body="ee_link",
            arm_links=mdp.UR10_ARM_LINK_NAMES,
        )
        # Write the certified velocity onto the joints before the physics step.
        self.actions.arm_action.match_dll_velocity = True
        # PhysX keeps the pose it integrated. The certificate is not written back.
        self.actions.arm_action.commit_pose = False
        self.actions.arm_action.joint_speed_limit = speed_limit
        self.actions.arm_action.joint_effort_limit = effort_limit
        # Live share starts at fraction_start. The table also loads from
        # fraction_on on expert_bc_enable. On the path the angle
        # target is one sample ahead of the floor sample. A late arm keeps
        # that same floor-plus-one angle. The path loss is the joint L2
        # from the one-step predicted pose to the nearest spline sample.
        # The ee_link term is an exponential pose reward converted to a
        # loss, scaled to 30% of the behavior-cloning sum. On
        # the path the ee_link target is the nearest spline sample. After
        # the path the joint hold is off and the ee_link target is the
        # pose of q_reach. A late arm whose packed target is already
        # q_reach keeps that ee_link hold. On the path the speed
        # loss is the signed shortfall below the nearest-sample table
        # speed, and only while the pose stays on that path. Inside
        # 0.05 rad of q_reach the floor turns off and a joint speed
        # above 0.20 rad/s pays. The time loss is the path-progress lag
        # behind a clock faster than the spline. Episode elapsed is the
        # BC clock. An OVF end stops that episode and enters the OVF
        # loss. A timeout still enters the path loss, the time loss,
        # and the speed loss.
        self.commands.ee_pose.expert_fraction = 0.2


@configclass
class UR10CRIFVelReachEnvCfg_PLAY(UR10CRIFVelReachEnvCfg):
    """Play for :class:`UR10CRIFVelReachEnvCfg`. One env, filter on, no pose write-back."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.viewer.eye = (4.5, 4.5, 4.5)
        self.observations.policy.enable_corruption = False
        self.commands.ee_pose.debug_vis = True
        self.commands.ee_pose.expert_fraction = 0.0
        apply_cri_f_play(self)
        self.actions.arm_action.match_dll_velocity = True
        self.actions.arm_action.commit_pose = False
