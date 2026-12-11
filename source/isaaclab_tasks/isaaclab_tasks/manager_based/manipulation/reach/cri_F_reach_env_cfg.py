# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared CRI-F reach. Robot, EE body, and arm joints live in the robot configs.

Until ``48 * 8000`` the sent command is the policy velocity, and a raw CRI
above 1.2 pays :func:`mdp.ovf_rewind_bonus`. After that step the filter holds
the sent command at 0.96 and the pose-tracking penalties go to 0. ``is_alive``
stays 0. A reach pays 400 and draws a new target in the same ranges; the arm
stays. The next IK is the timeout that starts the following episode. The OVF
term still reads the unfiltered command, so a raw peak above 1.2 keeps paying. The sent
command is a shortened QP step along the approach gradient. A step that
is still over 0.96 is multiplied once by that step's approach-gradient
scale. The stored CRI is the prediction ``CRI(q + qd_cmd * dt, qd_cmd)``.
The observation is that prediction from the previous step. The current
joint state is the same prediction, so it is not scored again, and
``Episode_CRI_Filter/filtered_ovf`` stays 0. A predicted CRI above 0.96 is
stored as-is during training: the command is not scaled, and that value is
the next observation. Rewind waits until the prediction exceeds 1.99.
Play, and only play, multiplies such a command by 0.1 and stores
``CRI(q + qd_scaled * dt, qd_scaled)``. The episode keeps its goal. Play
records the attempt that starts at a 1.99 rewind.

The arm action calls ``run_cri_filter`` so the CRI observation stays
:func:`mdp.cri_filter_pre`. ``filter_enabled`` is False until the curriculum
turns it on, so early joint commands are the policy velocity. Play applies
the filter from the first step.

UR10: :class:`~isaaclab_tasks.manager_based.manipulation.reach.config.ur_10.cri_f_env_cfg.UR10CRIFReachEnvCfg`
Franka: :class:`~isaaclab_tasks.manager_based.manipulation.reach.config.franka.cri_f_env_cfg.FrankaCRIFReachEnvCfg`

Launch from the IsaacLab repo root:

* Train UR10: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-CRI-F-v0``
* Play UR10: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-CRI-F-Play-v0 --num_envs 1``
* Train Franka: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-Franka-CRI-F-v0``
* Play Franka: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-Franka-CRI-F-Play-v0 --num_envs 1``
"""

from dataclasses import MISSING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.cri_reach_env_cfg import (
    CRIActionsCfg,
    CRIEventCfg,
    CRIReachSceneCfg,
    CRIRewardsCfg,
    CRITerminationsCfg,
)


@configclass
class CRIFObservationsCfg:
    """Policy observation for CRI-F. Actor and critic share this group.

    EE and arm-link names are the UR10 defaults. Each robot config replaces them.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        ee_pose_error = ObsTerm(
            func=mdp.ee_pose_error_to_command,
            params={"command_name": "ee_pose", "asset_cfg": SceneEntityCfg("robot", body_names="ee_link")},
            noise=Unoise(n_min=-0.002, n_max=0.002),
        )
        # Previous step's prediction CRI(q + qd_cmd * dt, qd_cmd).
        CRI = ObsTerm(func=mdp.cri_filter_pre)
        joint_pos = ObsTerm(func=mdp.joint_pos, noise=Unoise(n_min=-0.001, n_max=0.001))
        joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-0.001, n_max=0.001))
        # Base-frame linear velocity of each arm link and the EE.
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
class CRIFCommandsCfg:
    """Polar pose commands. Body names and angle ranges depend on the robot."""

    ee_pose = mdp.UniformPoseTrigCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        origin_body_name=MISSING,
        debug_vis=False,
        resampling_time_range=(48, 48),
        # The timer is longer than the episode. A reach resamples below.
        keep_command_until_success=True,
        ranges=mdp.UniformPoseTrigCommandCfg.PolarRanges(
            pos_th=MISSING,
            # Horizontal cylinder r<0.35 is excluded via pos_r min. max_pos_norm clips
            # the (r, z) box to a 1 m ball about the origin body. pos_z is metres above
            # that body (mount).
            pos_r=(0.4, 1.1),
            pos_z=(0.2, 1.0),
            max_pos_norm=1.0,
            roll=MISSING,
            pitch=MISSING,
            yaw=MISSING,
        ),
    )


@configclass
class CRIFCurriculumCfg:
    """CRI-F schedule. One iteration is 48 env steps.

    The filter turns on at ``48 * 8000``. At that step the pose-tracking
    penalties go to 0. ``is_alive`` stays 0 for the whole run.
    """

    ovf_rewind_bonus_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.ovf_rewind_bonus.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": 48 * 4000,
                "initial_weight": -0.02,
                "final_weight": -10.0,
            },
        },
    )
    cri_filter_enabled = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "actions.arm_action.filter_enabled",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": 48 * 8000,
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
                "switch_step": 48 * 8000,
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
                "switch_step": 48 * 8000,
                "initial_weight": -0.1,
                "final_weight": 0.0,
            },
        },
    )
    # Held at 0. Reaching resamples the target instead of charging alive time.
    is_alive_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.is_alive.weight",
            "modify_fn": mdp.reward_weight_two_steps,
            "modify_params": {
                "first_step": 48 * 6000,
                "second_step": 48 * 8000,
                "initial_weight": 0.0,
                "mid_weight": 0.0,
                "final_weight": 0.0,
            },
        },
    )


def apply_cri_f(cfg, *, joint_names: list[str], ee_body: str, arm_links: list[str] | tuple[str, ...]) -> None:
    """Solve the CRI-level QP on every force and pressure row.

    ``filter_enabled`` stays false so training sends the policy velocity until
    the curriculum turns the filter on. ``ee_body`` and ``arm_links`` replace
    the observation defaults for this robot.
    """
    cfg.actions.arm_action = mdp.JointVelocityCriFilterActionCfg(
        asset_name="robot",
        joint_names=list(joint_names),
        scale=2.0,
        use_default_offset=True,
        cri_limit=0.96,
        realized_cri_limit=0.96,
        direction_gain=0.9,
        speed_enabled=False,
        strong_cri=0.92,
        strong_target=0.0095,
        filter_enabled=False,
    )
    cfg.observations.policy.ee_pose_error.params["asset_cfg"].body_names = [ee_body]
    cfg.observations.policy.link_lin_vel.params["asset_cfg"].body_names = list(arm_links)
    # A timeout is a new episode, so it draws a new arm. A reach does not.
    cfg.events.reset_robot_joints.params["keep_failed_spawn"] = False
    cfg.events.resample_ee_pose_on_reach = EventTerm(
        func=mdp.resample_ee_pose_command_on_reach,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "command_name": "ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=[ee_body]),
            "max_distance": 0.05,
            "max_angle_rad": 0.05,
            "max_lin_vel": float("inf"),
        },
    )


def apply_cri_f_play(cfg) -> None:
    """Play: filter from the first step, and rewind when predicted CRI exceeds 1.99.

    A prediction at or above 0.96 is sent at 10% speed and its CRI is computed
    again. Training does not take that branch. The episode keeps its goal. A
    later timeout is a failed attempt.
    """
    cfg.actions.arm_action.filter_enabled = True
    cfg.actions.arm_action.hard_scale_check = True
    # One filmed attempt. The log stops at the first reach; a later target is not recorded.
    cfg.terminations.reach_success = DoneTerm(
        func=mdp.reach_success,
        params={"reward_term_name": "reach_success_bonus"},
        time_out=False,
    )
    cfg.events.resample_ee_pose_on_reach = None
    # The train schedule writes 0 until iteration 12000. Leave it out of play
    # so the filter stays on from the first reset.
    if cfg.curriculum is not None and hasattr(cfg.curriculum, "cri_filter_enabled"):
        cfg.curriculum.cri_filter_enabled = None
    if hasattr(cfg.events, "rewind_on_cri"):
        cfg.events.rewind_on_cri.params["enabled"] = True
    # A timeout does not restore the attempt's spawn. The 1.99 event does.
    cfg.events.reset_robot_joints.params["keep_failed_spawn"] = False


@configclass
class CRIFReachEnvCfg(ManagerBasedRLEnvCfg):
    """CRI-F reach. The robot is unset.

    Scene, rewards, events, and terminations are the CRI reach managers used
    as fields. Commands are :class:`CRIFCommandsCfg`. Subclasses set the
    tracked body, the origin body, and the angle ranges.
    """

    scene: CRIReachSceneCfg = CRIReachSceneCfg(num_envs=8192, env_spacing=2.5)
    observations: CRIFObservationsCfg = CRIFObservationsCfg()
    actions: CRIActionsCfg = CRIActionsCfg()
    commands: CRIFCommandsCfg = CRIFCommandsCfg()
    rewards: CRIRewardsCfg = CRIRewardsCfg()
    terminations: CRITerminationsCfg = CRITerminationsCfg()
    events: CRIEventCfg = CRIEventCfg()
    curriculum: CRIFCurriculumCfg = CRIFCurriculumCfg()

    def __post_init__(self):
        self.rewards.reach_success_bonus.weight = 400.0
        self.rewards.is_alive.weight = 0.0
        # A reach draws a new target and leaves the arm. Only a timeout runs IK.
        self.terminations.reach_success = None
        self.k = 3.2
        self.decimation = 1
        self.sim.render_interval = self.decimation
        self.episode_length_s = 10 * self.k
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 15.0
