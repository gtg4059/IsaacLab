# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 CRI reach. The direction filter stays off until iteration 12000.

Until ``48 * 12000`` the sent command is the policy velocity, and a raw CRI
above 1.2 pays :func:`mdp.ovf_rewind_bonus`. After that step the filter holds
the sent command at 0.96, the pose-tracking penalties go to 0, and the
alive-time penalty doubles from −2 to −4. The OVF term still reads the
unfiltered command, so a raw peak above 1.2 keeps paying.

Scene, robot, commands, rewards, events, and terminations are
:class:`UR10ReachEnvCfg`. The arm action still calls ``run_cri_filter`` so the
CRI observation stays :func:`mdp.cri_filter_pre`. ``filter_enabled`` is False
until the curriculum turns it on, so early joint commands are the policy
velocity. Play applies the filter from the first step.

Launch from the IsaacLab repo root:

* Train: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-CRI-F-v0``
* Play: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-CRI-F-Play-v0 --num_envs 1``
"""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.config.ur_10.joint_pos_env_cfg import (
    UR10ReachEnvCfg,
    UR10ReachEnvCfg_PLAY,
)
from isaaclab_tasks.manager_based.manipulation.reach.cri_reach_env_cfg import CRICurriculumCfg


@configclass
class CRIFObservationsCfg:
    """Policy observation for CRI-F. Actor and critic share this group."""

    @configclass
    class PolicyCfg(ObsGroup):
        ee_pose_error = ObsTerm(
            func=mdp.ee_pose_error_to_command,
            params={"command_name": "ee_pose", "asset_cfg": SceneEntityCfg("robot", body_names="ee_link")},
            noise=Unoise(n_min=-0.002, n_max=0.002),
        )
        # Previous step's CRI of the sent command. Filter off: that is the raw forward.
        CRI = ObsTerm(func=mdp.cri_filter_pre)
        joint_pos = ObsTerm(func=mdp.joint_pos, noise=Unoise(n_min=-0.001, n_max=0.001))
        joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-0.001, n_max=0.001))
        # Base-frame linear velocity of each arm link and the EE. Shape (num_envs, 21).
        link_lin_vel = ObsTerm(
            func=mdp.link_lin_vel_b,
            params={
                "command_name": "ee_pose",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=list(mdp.UR10_ARM_LINK_NAMES),
                    preserve_order=True,
                ),
            },
            noise=Unoise(n_min=-0.001, n_max=0.001),
        )
        pose_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 3

    policy: PolicyCfg = PolicyCfg()


@configclass
class CRIFCurriculumCfg(CRICurriculumCfg):
    """Parent CRI schedule, plus the velocity filter after iteration 12000.

    One iteration is 48 env steps, so the switch is ``48 * 12000``. At that
    same step the pose-tracking penalties go to 0 and the alive-time penalty
    doubles from −2 to −4.
    """

    cri_filter_enabled = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "actions.arm_action.filter_enabled",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": 48 * 12000,
                "initial_weight": 0.0,
                "final_weight": 1.0,
            },
        },
    )
    # Same step as cri_filter_enabled. Position and orientation tracking
    # stay at their reward-cfg weights until the filter turns on.
    end_effector_position_tracking_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.end_effector_position_tracking.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": 48 * 12000,
                "initial_weight": -0.2,
                "final_weight": 0.0,
            },
        },
    )
    end_effector_orientation_tracking_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.end_effector_orientation_tracking.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": 48 * 12000,
                "initial_weight": -0.1,
                "final_weight": 0.0,
            },
        },
    )
    # Replaces the parent schedule. −2 from iteration 6000, then twice that
    # when the filter turns on.
    is_alive_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.is_alive.weight",
            "modify_fn": mdp.reward_weight_two_steps,
            "modify_params": {
                "first_step": 48 * 6000,
                "second_step": 48 * 12000,
                "initial_weight": 0.0,
                "mid_weight": -2.0,
                "final_weight": -4.0,
            },
        },
    )


def _use_direction_filter(cfg) -> None:
    """Solve the CRI-level QP on every force and pressure row."""
    cfg.actions.arm_action = mdp.JointVelocityCriFilterActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=2.0,
        use_default_offset=True,
        cri_limit=0.96,
        direction_gain=0.9,
        speed_enabled=False,
        strong_cri=0.92,
        strong_target=0.0095,
        filter_enabled=False,
    )


@configclass
class CRIFReachEnvCfg(UR10ReachEnvCfg):
    """:class:`UR10ReachEnvCfg` with the filter off until iteration 25000."""

    observations: CRIFObservationsCfg = CRIFObservationsCfg()
    curriculum: CRIFCurriculumCfg = CRIFCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_direction_filter(self)


@configclass
class CRIFReachEnvCfg_PLAY(UR10ReachEnvCfg_PLAY):
    """Play variant. The hard CRI filter is applied. No spawn rewind."""

    observations: CRIFObservationsCfg = CRIFObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_direction_filter(self)
        self.actions.arm_action.filter_enabled = True
        # Soft regime: a CRI crossing does not pull the arm back to the spawn,
        # and a timeout does not restore that spawn.
        if hasattr(self.events, "rewind_on_cri"):
            self.events.rewind_on_cri.params["enabled"] = False
        self.events.reset_robot_joints.params["keep_failed_spawn"] = False
