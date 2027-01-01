# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared CRI-F reach. Robot, EE body, and arm joints live in the robot configs.

A reach ends the episode and pays 600 until ``_FILTER_ON_STEP``. At that
step the success bonus goes to 0. A horizon timeout ends the episode and
pays no miss penalty. The target is not redrawn inside
that episode. The next target is the one drawn for the following episode.
``is_alive`` is 0 until iteration 6000, then −2, and −6 at ``_FILTER_ON_STEP``.

Until ``_FILTER_ON_STEP`` the sent command is the inverse-dynamics torque of the
policy acceleration, and a raw CRI above 0.96 pays :func:`mdp.ovf_rewind_bonus`.
After that step the pose-tracking penalties go to 0. The filter curriculum
is off, so training still sends the unfiltered command. Play turns the
filter on and holds the sent command at 0.96. The OVF term still reads the
unfiltered command, so a raw peak above 0.96 keeps paying. The sent command
is a shortened QP step along the approach gradient. A step that is still over
0.96 is multiplied once by that step's approach-gradient scale.
A prediction that is still at or above 0.96 is sent at 10% speed in training,
without another forward. Play forwards 0.12 speed once and sends it only when
that forward is at or under 0.96. Play replaces the stored CRI with
``CRI(q_sent, qd_scaled)`` and keeps the certificate peak from before that
replacement. ``q_sent`` is ``q + qd_end * dt`` for that scaled end velocity.
From the same step, ``action_rate`` is 0 and each 10% step pays weight −2
once the filter is on.
The stored CRI in training is the DLL certificate of that end state. A QP
step that changes the end velocity stores ``AtMotionState(q_sent, qd_sent)``.
A 10% step does not replace it. The observation is that prediction from the
previous step. OVF, in training and in play, uses the larger of the stored
CRI and that certificate peak, and ends the episode when it exceeds
``terminations.OVF``. That termination pays ``termination_penalty`` −300.
An OVF end at or before 1.0 s pays 10 times that weight. The penalty reads
only the OVF term, so a reach and a horizon timeout do not pay it.
``Episode_CRI_Filter/filtered_ovf`` stays 0.
The episode keeps its goal until a reach. An OVF reset keeps that goal and
draws a new arm.

The arm action calls ``run_cri_filter`` so the CRI observation stays
:func:`mdp.cri_filter_pre`. ``filter_enabled`` is False until the curriculum
turns it on, so early joint commands are the torque of the policy
acceleration. Play applies the filter from the first step and always ends on
the first reach.

UR10: :class:`~isaaclab_tasks.manager_based.manipulation.reach.config.ur_10.cri_f_env_cfg.UR10CRIFReachEnvCfg`
Franka: :class:`~isaaclab_tasks.manager_based.manipulation.reach.config.franka.cri_f_env_cfg.FrankaCRIFReachEnvCfg`

Launch from the IsaacLab repo root:

* Train UR10: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-CRI-F-v0``
* Play UR10: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-CRI-F-Play-v0 --num_envs 1``
* Train UR10, drive integrates the acceleration: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-CRI-F-Acc-v0``
* Play that plant: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-CRI-F-Acc-Play-v0 --num_envs 1``
* Train UR10 velocity plant: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-CRI-F-Vel-v0``
* Play that plant: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-CRI-F-Vel-Play-v0 --num_envs 1``
* Train Franka: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-Franka-CRI-F-v0``
* Play Franka: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-Franka-CRI-F-Play-v0 --num_envs 1``
"""

from dataclasses import MISSING

from pxr import Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.config.ur_10.agents.rsl_rl_ppo_cfg import (
    NUM_STEPS_PER_ENV,
)

# One PPO collection. Curriculum switch steps are this times the iteration.
_PPO_STEPS_PER_ENV = int(NUM_STEPS_PER_ENV)
# The raw-CRI penalty switches at this step.
# A reach keeps ending the episode after it. The success bonus goes to 0
# at _FILTER_ON_STEP, which is this same step.
_ONE_SHOT_UNTIL = _PPO_STEPS_PER_ENV * 6000
# The filter, the tracking penalties, the success bonus, and the timeout
# penalty switch together.
_FILTER_ON_STEP = _PPO_STEPS_PER_ENV * 6000
# Expert share and BC weight start at fraction_start and lambda_start.
_FIRST_STEP = _PPO_STEPS_PER_ENV * 6000
# At this step they become fraction_on and lambda_on.
_EXPERT_BC_ON_STEP = _PPO_STEPS_PER_ENV * 6000
# After the flat lambda_on, the floor becomes 0. The cap stays.
# _EXPERT_BC_RELEASE_STEP = _PPO_STEPS_PER_ENV * 24000


def _deactivate_colliders(prim_path: str, keep_suffixes: tuple[str, ...] = ()) -> int:
    """Remove colliders from the physics scene without flattening visual instances.

    Leaving shapes in place with ``collisionEnabled`` false keeps them in the GPU
    collision pipeline and hangs ``sim.reset``. Deactivated prims are skipped.
    """
    stage = sim_utils.get_current_stage()
    root = stage.GetPrimAtPath(prim_path)
    pending = [root]
    while pending:
        child = pending.pop()
        if child.IsInstance():
            if "collision" in child.GetName().lower():
                child.SetInstanceable(False)
                pending.extend(child.GetChildren())
            continue
        pending.extend(child.GetChildren())
    colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    deactivated = 0
    for prim in colliders:
        path = prim.GetPath().pathString
        if any(path.endswith(suffix) for suffix in keep_suffixes):
            continue
        prim.SetActive(False)
        deactivated += 1
    if not colliders:
        raise RuntimeError(f"No collision prim found under '{prim_path}'.")
    return deactivated


@sim_utils.clone
def _spawn_usd_no_collision(
    prim_path: str,
    cfg: sim_utils.UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a USD asset and drop its colliders before physics is created."""
    prim = sim_utils.spawn_from_usd.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    _deactivate_colliders(prim_path)
    return prim


@configclass
class CRIFReachSceneCfg(InteractiveSceneCfg):
    """Ground, light, and a visual stand. The robot is set by the robot config."""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )

    # Visual stand only. The collision cube is deactivated so PhysX never cooks it.
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/Stand/stand_instanceable.usd",
            scale=(2.0, 2.0, 2.0),
            func=_spawn_usd_no_collision,
        ),
    )

    robot: ArticulationCfg = MISSING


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
        # Previous step's prediction CRI(q_sent, qd_sent).
        CRI = ObsTerm(func=mdp.cri_filter_pre)
        joint_pos = ObsTerm(func=mdp.joint_pos, noise=Unoise(n_min=-0.001, n_max=0.001))
        joint_vel = ObsTerm(func=mdp.joint_vel, noise=Unoise(n_min=-0.001, n_max=0.001))
        joint_acc = ObsTerm(func=mdp.joint_acc, noise=Unoise(n_min=-0.001, n_max=0.001))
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
            self.history_length = 5

    @configclass
    class ExpertCfg(ObsGroup):
        """Current state, spline targets, inverse dynamics, mask, hold, delayed angle integral, path, target sample, elapsed time, and spline duration. The actor does not read this group."""

        target = ObsTerm(func=mdp.spline_expert_target, params={"command_name": "ee_pose"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    policy: PolicyCfg = PolicyCfg()
    expert: ExpertCfg = ExpertCfg()


@configclass
class CRIFCommandsCfg:
    """Polar pose commands. Body names and angle ranges depend on the robot."""

    ee_pose = mdp.UniformPoseTrigCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        origin_body_name=MISSING,
        debug_vis=False,
        resampling_time_range=(_PPO_STEPS_PER_ENV, _PPO_STEPS_PER_ENV),
        # The timer is longer than the episode, so it never redraws mid-episode.
        # A reach ends the episode. The target is not redrawn while the arm stays.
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
class CRIFActionsCfg:
    """Arm acceleration. The robot config fills the term through :func:`apply_cri_f`."""

    arm_action: ActionTerm = MISSING
    gripper_action: ActionTerm | None = None


@configclass
class CRIFRewardsCfg:
    """CRI-F rewards. Tracking stays until the filter turns on.

    A reach that resets the episode pays 600 until ``_FILTER_ON_STEP``.
    A horizon timeout pays no miss penalty.
    """

    end_effector_position_tracking = RewTerm(
        func=mdp.position_command_error,
        weight=-0.6,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="ee_link"), "command_name": "ee_pose"},
    )
    end_effector_orientation_tracking = RewTerm(
        func=mdp.orientation_command_error,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="ee_link"), "command_name": "ee_pose"},
    )
    # Soft line at 0.96 on the raw CRI of the policy command. y = 0 at or below it.
    # Above it, y = max raw CRI - 0.96. Weight is -0.02, then -1.
    # Crossing terminations.OVF ends the episode. The arm is not rolled back.
    ovf_rewind_bonus = RewTerm(
        func=mdp.ovf_rewind_bonus,
        weight=-0.02,
        params={"threshold": 0.96},
    )
    # Pays on OVF only. Reach stays a true terminal and does not pay this term.
    # Horizon timeout is time_out, so this term does not charge a miss.
    # After 1.0 s the weight is −300. At or before 1.0 s the term multiplies
    # that weight by 10. −300 makes the late paid cost larger than the
    # remaining is_alive cost of a 15 s attempt.
    termination_penalty = RewTerm(
        func=mdp.ovf_termination_penalty,
        weight=-300.0,
        params={"term_keys": "OVF", "early_s": 3.0, "early_scale": 10.0},
    )
    # −0.1 until _FILTER_ON_STEP, then 0.
    action_rate = RewTerm(func=mdp.action_rate_l2_clamped, weight=-0.01)
    # 0 until _FILTER_ON_STEP, then −2. y = 1 only on a 10% step.
    hard_scale_penalty = RewTerm(func=mdp.hard_scale_penalty, weight=0.0)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    # 0 until iteration 6000, then −2, then −6 at _FILTER_ON_STEP.
    is_alive = RewTerm(
        func=mdp.is_alive_time_ramp,
        weight=0.0,
        params={"ramp_start_s": 8.0, "ramp_end_s": 16.0, "initial": 1.0, "final": 1.0},
    )
    clean_attempt_time = RewTerm(func=mdp.clean_attempt_time_bonus, weight=0.0)
    # One-shot +1 on the arrival step. weight * dt is the paid bonus.
    # That arrival resets the episode and pays 600 until _FILTER_ON_STEP.
    # Then the curriculum sets the weight to 0. Staying in the gate does
    # not keep paying. The term still runs at weight 0 so the success
    # gate and the arrival logs stay live.
    reach_success_bonus = RewTerm(
        func=mdp.ReachSuccessCriteria,
        weight=600.0,
        run_at_zero_weight=True,
        params={
            "command_name": "ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names="ee_link"),
            "max_distance": 0.05,
            "max_angle_rad": 0.05,
            "max_lin_vel": 0.2,
            "max_ang_vel": 0.2,
            "hold_square_max": 1,
        },
    )
    # Horizon timeout that never reached. Weight stays 0, so the miss pays
    # nothing. The term still runs so a reach on the timeout step is not
    # marked as a miss.
    timeout_no_reach = RewTerm(
        func=mdp.timeout_no_reach_penalty,
        weight=0.0,
        run_at_zero_weight=True,
        params={"reward_term_name": "reach_success_bonus"},
    )


@configclass
class CRIFTerminationsCfg:
    """Timeout, a one-shot reach, and a CRI line that ends the episode."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # A reach ends the episode. The term stays enabled for the whole run.
    reach_success = DoneTerm(
        func=mdp.reach_success,
        params={"reward_term_name": "reach_success_bonus", "enabled": True},
        time_out=False,
    )
    # Ends the episode when the OVF peak exceeds this line.
    # 1.6 until _OVF_THRESHOLD_STEP, then 1.2.
    OVF = DoneTerm(
        func=mdp.CRI_OVF,
        params={"threshold": 1.2},
    )


@configclass
class CRIFEventCfg:
    """A fresh arm on every reset. A reach does not redraw the target."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_robot_joints_by_name_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": {
                "shoulder_pan_joint": (0.0, 0.0),
                "shoulder_lift_joint": (0.0, 0.0),
                "elbow_joint": (0.0, 0.0),
                "wrist_1_joint": (0.0, 0.0),
                "wrist_2_joint": (0.0, 0.0),
                "wrist_3_joint": (0.0, 0.0),
            },
            "velocity_range": {
                "shoulder_pan_joint": (0.0, 0.0),
                "shoulder_lift_joint": (0.0, 0.0),
                "elbow_joint": (0.0, 0.0),
                "wrist_1_joint": (0.0, 0.0),
                "wrist_2_joint": (0.0, 0.0),
                "wrist_3_joint": (0.0, 0.0),
            },
            # A timeout or an OVF end is a new episode, so it draws a new arm.
            "keep_failed_spawn": False,
        },
    )
    rewind_on_cri = EventTerm(
        func=mdp.rewind_arm_on_cri_limit,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"enabled": False},
    )
    # Stays off. The robot config sets the tracked body. Play can turn it on.
    resample_ee_pose_on_reach = EventTerm(
        func=mdp.resample_ee_pose_command_on_reach,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "command_name": "ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names=["ee_link"]),
            "max_distance": 0.05,
            "max_angle_rad": 0.05,
            "max_lin_vel": float("inf"),
            "enabled": False,
        },
    )


@configclass
class CRIFCurriculumCfg:
    """CRI-F schedule. One iteration is ``_PPO_STEPS_PER_ENV`` env steps.

    A reach ends the episode and pays 600 until ``_FILTER_ON_STEP``. At that
    step the success bonus goes to 0. A horizon timeout ends the episode
    and pays no miss penalty. The target is not
    redrawn inside the episode. At ``_FILTER_ON_STEP`` the pose-tracking
    penalties go to 0. ``action_rate`` goes to 0, and a 10% step pays −2
    once the filter is on. ``ovf_rewind_bonus`` is −0.02, then −1.
    ``is_alive`` is 0, then −2, then −6. ``terminations.OVF`` ends the
    episode at 1.2 and pays ``termination_penalty`` −300. An OVF end at
    or before 1.0 s pays 10 times that weight. From the first step the expert
    share is ``fraction_start`` and the loss weight is ``lambda_start``.
    At ``_FILTER_ON_STEP`` ``expert_fraction`` is ``fraction_on`` and the
    loss weight is ``lambda_on``. While that weight is 1 every collected
    trajectory enters the behavior-cloning loss, and the reward losses
    stay in the update. The expert command follows the c-spline
    sample, the mask stays on until the episode resets, and each path has
    the same weight. Below weight 1 the behavior-cloning loss uses only
    trajectories that reach. A timeout or an OVF end drops that episode
    from the path loss. A timeout still enters the time loss.
    The angle target is one sample ahead of the floor
    sample. A late arm keeps that same floor-plus-one angle. On both
    plants the path loss matches ``q``.
    The path loss is the joint L2 from the one-step predicted pose to the
    nearest spline sample. After the path the loss holds ``q_reach``.
    The time loss is the path-progress lag behind a clock faster than the
    spline, times a gain that exceeds the ``is_alive`` cost of that delay.
    """

    # −0.02 until iteration 4000, then −1.
    # ovf_rewind_bonus_weight = CurrTerm(
    #     func=mdp.modify_term_cfg,
    #     params={
    #         "address": "rewards.ovf_rewind_bonus.weight",
    #         "modify_fn": mdp.reward_weight_two_steps,
    #         "modify_params": {
    #             "first_step": _ONE_SHOT_UNTIL,
    #             "second_step": _FILTER_ON_STEP,
    #             "initial_weight": -0.02,
    #             "mid_weight": -0.2,
    #             "final_weight": -0.2,
    #         },
    #     },
    # )
    # cri_filter_enabled = CurrTerm(
    #     func=mdp.modify_term_cfg,
    #     params={
    #         "address": "actions.arm_action.filter_enabled",
    #         "modify_fn": mdp.reward_weight_step_by_step,
    #         "modify_params": {
    #             "switch_step": _FILTER_ON_STEP,
    #             "initial_weight": 0.0,
    #             "final_weight": 1.0,
    #         },
    #     },
    # )
    
    # # 600 until _FILTER_ON_STEP, then 0. Same step as the tracking penalties.
    # reach_success_bonus_weight = CurrTerm(
    #     func=mdp.modify_term_cfg,
    #     params={
    #         "address": "rewards.reach_success_bonus.weight",
    #         "modify_fn": mdp.reward_weight_step_by_step,
    #         "modify_params": {
    #             "switch_step": _FILTER_ON_STEP,
    #             "initial_weight": 600.0,
    #             "final_weight": 0.0,
    #         },
    #     },
    # )
    
    # # Stays off. A horizon timeout pays no miss penalty.
    # timeout_no_reach_weight = CurrTerm(
    #     func=mdp.modify_term_cfg,
    #     params={
    #         "address": "rewards.timeout_no_reach.weight",
    #         "modify_fn": mdp.reward_weight_step_by_step,
    #         "modify_params": {
    #             "switch_step": _FILTER_ON_STEP,
    #             "initial_weight": 0.0,
    #             "final_weight": -200.0,
    #         },
    #     },
    # )
    
    # Same step as cri_filter_enabled.
    end_effector_position_tracking_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.end_effector_position_tracking.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _FILTER_ON_STEP,
                "initial_weight": -0.6,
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
                "switch_step": _FILTER_ON_STEP,
                "initial_weight": -0.3,
                "final_weight": 0.0,
            },
        },
    )
    action_rate_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.action_rate.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _FILTER_ON_STEP,
                "initial_weight": -0.01,
                "final_weight": 0.0,
            },
        },
    )
    # −2 on a step the 0.1 scale actually sent. Same step as the filter.
    hard_scale_penalty_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.hard_scale_penalty.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _FILTER_ON_STEP,
                "initial_weight": 0.0,
                "final_weight": -2.0,
            },
        },
    )
    # −2 from iteration 6000, then −6 at _FILTER_ON_STEP.
    is_alive_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.is_alive.weight",
            "modify_fn": mdp.reward_weight_two_steps,
            "modify_params": {
                "first_step": _FIRST_STEP,
                "second_step": _FILTER_ON_STEP,
                "initial_weight": -0.5,
                "mid_weight": -0.5,
                "final_weight": -1.0,
            },
        },
    )
    # Share and weight start at ``fraction_start`` and ``lambda_start``.
    # At the filter step they become ``fraction_on`` and ``lambda_on``.
    # ``lambda_start`` 1 puts every collected trajectory into the BC loss.
    # Reward losses stay in the update.
    # A live share follows the next c-spline sample on every control step.
    # Listed before the release so a later step can drop the floor after
    # this term writes the weight.
    expert_bc_enable = CurrTerm(
        func=mdp.expert_bc_enable_curriculum,
        params={
            "switch_step": _FILTER_ON_STEP,
            "command_name": "ee_pose",
            "lambda_start": 0.0,
            "fraction_start": 0.0,
            "lambda_on": 0.8,
            "fraction_on": 0.4,
        },
    )
    # 1.6 until iteration 16000, then 1.2.
    # CRI_OVF reads this line and ends the episode.
    # ovf_threshold = CurrTerm(
    #     func=mdp.modify_term_cfg,
    #     params={
    #         "address": "terminations.OVF.params.threshold",
    #         "modify_fn": mdp.reward_weight_step_by_step,
    #         "modify_params": {
    #             "switch_step": _OVF_THRESHOLD_STEP,
    #             "initial_weight": 1.4,
    #             "final_weight": 1.2,
    #         },
    #     },
    # )
    # # At this step the expert floor becomes 0. The lambda_on cap stays.
    # expert_bc_release = CurrTerm(
    #     func=mdp.expert_bc_release_curriculum,
    #     params={
    #         "switch_step": _EXPERT_BC_RELEASE_STEP,
    #         "command_name": "ee_pose",
    #     },
    # )


def apply_cri_f(cfg, *, joint_names: list[str], ee_body: str, arm_links: list[str] | tuple[str, ...]) -> None:
    """Solve the CRI-level QP on every force and pressure row.

    ``filter_enabled`` stays false so training sends the inverse-dynamics torque
    of the policy acceleration until the curriculum turns the filter on. The
    filter decision variable is joint torque. ``AtMotionState`` supplies
    the forward difference of each collision-point CRI at ``q + qd_end * dt``.
    Once that flag is on, a certificate still at or above 0.96 is sent at 10% speed.
    ``scale`` is 15 rad/s², which changes joint speed by 1 rad/s in one
    1/15 s step. ``ee_body`` and ``arm_links`` replace the observation and
    reach-resample defaults for this robot.
    """
    cfg.actions.arm_action = mdp.JointAccelerationCriFilterActionCfg(
        asset_name="robot",
        joint_names=list(joint_names),
        scale=15.0,
        use_default_offset=False,
        cri_limit=0.96,
        realized_cri_limit=0.96,
        direction_gain=0.9,
        speed_enabled=False,
        strong_cri=0.92,
        strong_target=0.0095,
        filter_enabled=False,
        hard_scale_check=True,
    )
    cfg.observations.policy.ee_pose_error.params["asset_cfg"].body_names = [ee_body]
    cfg.observations.policy.link_lin_vel.params["asset_cfg"].body_names = list(arm_links)
    cfg.events.resample_ee_pose_on_reach.params["asset_cfg"].body_names = [ee_body]
    # A timeout or an OVF end is a new episode, so it draws a new arm.
    cfg.events.reset_robot_joints.params["keep_failed_spawn"] = False


def apply_cri_f_vel(cfg, *, joint_names: list[str], ee_body: str, arm_links: list[str] | tuple[str, ...]) -> None:
    """Send a joint-velocity command through the library CRI filter.

    The policy output is joint velocity. ``scale`` is 2 rad/s. ``run_cri_filter``
    takes that velocity, and with the filter on the library QP returns ``qd_cmd``.
    ``filter_enabled`` stays false until the curriculum or play turns it on.
    ``ee_body`` and ``arm_links`` replace the observation and reach-resample
    defaults.
    """
    cfg.actions.arm_action = mdp.JointVelocityCriFilterActionCfg(
        asset_name="robot",
        joint_names=list(joint_names),
        scale=2.0,
        use_default_offset=False,
        cri_limit=0.96,
        realized_cri_limit=0.96,
        direction_gain=0.9,
        speed_enabled=False,
        strong_cri=0.92,
        strong_target=0.0095,
        filter_enabled=False,
        hard_scale_check=True,
    )
    cfg.observations.policy.ee_pose_error.params["asset_cfg"].body_names = [ee_body]
    cfg.observations.policy.link_lin_vel.params["asset_cfg"].body_names = list(arm_links)
    cfg.events.resample_ee_pose_on_reach.params["asset_cfg"].body_names = [ee_body]
    cfg.events.reset_robot_joints.params["keep_failed_spawn"] = False


def apply_cri_f_play(cfg) -> None:
    """Play: filter from the first step, end on the first reach, end above OVF.

    A prediction at or above 0.96 is forwarded once at 0.12 of the end velocity.
    That forward is AtMotionState at ``q + qd_end * dt`` of the
    scaled command. Play sends that command only when the forward is at or under
    0.96, and otherwise forwards 0.1 of the end velocity. Training still sends
    0.1 and does not recompute. A reach still ends the episode. An OVF peak
    above ``terminations.OVF`` also ends the episode. Play starts
    at step 0, so the success bonus stays 600, and the target is not redrawn.
    """
    cfg.actions.arm_action.filter_enabled = True
    cfg.actions.arm_action.hard_scale_check = True
    cfg.actions.arm_action.hard_scale_recompute = True
    cfg.terminations.reach_success.params["enabled"] = True
    cfg.events.resample_ee_pose_on_reach.params["enabled"] = False
    if cfg.curriculum is not None:
        cfg.curriculum.cri_filter_enabled = None
        cfg.curriculum.ovf_threshold = None
    if hasattr(cfg.events, "rewind_on_cri"):
        cfg.events.rewind_on_cri.params["enabled"] = False
    # A timeout or an OVF end draws a new arm.
    cfg.events.reset_robot_joints.params["keep_failed_spawn"] = False


@configclass
class CRIFReachEnvCfg(ManagerBasedRLEnvCfg):
    """CRI-F reach. The robot is unset.

    Subclasses set the tracked body, the origin body, and the angle ranges.
    """

    scene: CRIFReachSceneCfg = CRIFReachSceneCfg(num_envs=8192, env_spacing=2.5)
    observations: CRIFObservationsCfg = CRIFObservationsCfg()
    actions: CRIFActionsCfg = CRIFActionsCfg()
    commands: CRIFCommandsCfg = CRIFCommandsCfg()
    rewards: CRIFRewardsCfg = CRIFRewardsCfg()
    terminations: CRIFTerminationsCfg = CRIFTerminationsCfg()
    events: CRIFEventCfg = CRIFEventCfg()
    curriculum: CRIFCurriculumCfg = CRIFCurriculumCfg()

    def __post_init__(self):
        self.k = 1.6
        self.decimation = 1
        self.sim.render_interval = self.decimation
        self.episode_length_s = 10 * self.k
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 15.0
