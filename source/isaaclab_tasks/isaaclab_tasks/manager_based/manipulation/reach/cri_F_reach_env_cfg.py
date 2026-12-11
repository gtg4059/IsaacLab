# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared CRI-F reach. Robot, EE body, and arm joints live in the robot configs.

Until ``48 * 4000`` a reach ends the episode and pays 600. The target is not
redrawn inside that episode. After that step a reach pays 200, draws a new
target in the same ranges, and the arm stays. The next IK is the timeout that
starts the following episode. ``is_alive`` stays 0.

Until ``48 * 8000`` the sent command is the policy velocity, and a raw CRI
above 1.2 pays :func:`mdp.ovf_rewind_bonus`. After that step the filter holds
the sent command at 0.96 and the pose-tracking penalties go to 0. The OVF term
still reads the unfiltered command, so a raw peak above 1.2 keeps paying. The
sent command is a shortened QP step along the approach gradient. A step that
is still over 0.96 is multiplied once by that step's approach-gradient scale.
The stored CRI is the prediction ``CRI(q + qd_cmd * dt, qd_cmd)``. The
observation is that prediction from the previous step. The current joint state
is the same prediction, so it is not scored again, and
``Episode_CRI_Filter/filtered_ovf`` stays 0. A predicted CRI above 0.96 is
stored as-is during training: the command is not scaled, and that value is the
next observation. Rewind waits until the prediction exceeds 1.99. Play, and
only play, multiplies such a command by 0.1 and stores
``CRI(q + qd_scaled * dt, qd_scaled)``. The episode keeps its goal. Play
records the attempt that starts at a 1.99 rewind.

The arm action calls ``run_cri_filter`` so the CRI observation stays
:func:`mdp.cri_filter_pre`. ``filter_enabled`` is False until the curriculum
turns it on, so early joint commands are the policy velocity. Play applies
the filter from the first step and always ends on the first reach.

UR10: :class:`~isaaclab_tasks.manager_based.manipulation.reach.config.ur_10.cri_f_env_cfg.UR10CRIFReachEnvCfg`
Franka: :class:`~isaaclab_tasks.manager_based.manipulation.reach.config.franka.cri_f_env_cfg.FrankaCRIFReachEnvCfg`

Launch from the IsaacLab repo root:

* Train UR10: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-CRI-F-v0``
* Play UR10: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-CRI-F-Play-v0 --num_envs 1``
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

# One PPO collection is 48 steps. A reach ends the episode until this step.
_ONE_SHOT_UNTIL = 48 * 4000
# The filter and the tracking penalties switch together.
_FILTER_ON_STEP = 48 * 8000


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
        # The timer is longer than the episode, so it never redraws mid-episode.
        # Until _ONE_SHOT_UNTIL a reach ends the episode. After that, the interval
        # event redraws this command and the arm stays.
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
    """Arm velocity. The robot config fills the term through :func:`apply_cri_f`."""

    arm_action: ActionTerm = MISSING
    gripper_action: ActionTerm | None = None


@configclass
class CRIFRewardsCfg:
    """CRI-F rewards. Tracking stays until the filter turns on.

    A reach that resets the episode pays 600. After ``_ONE_SHOT_UNTIL`` a reach
    redraws the target and pays 200.
    """

    end_effector_position_tracking = RewTerm(
        func=mdp.position_command_error,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="ee_link"), "command_name": "ee_pose"},
    )
    end_effector_orientation_tracking = RewTerm(
        func=mdp.orientation_command_error,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="ee_link"), "command_name": "ee_pose"},
    )
    # Soft line at 1.2 on the raw CRI of the policy command. y = 0 at or below it.
    # Above it, y = max raw CRI - 1.2. Weight is -0.02 until _ONE_SHOT_UNTIL, then -10.
    # Crossing 1.99 rewinds the arm and does not end the episode.
    ovf_rewind_bonus = RewTerm(
        func=mdp.ovf_rewind_bonus,
        weight=-0.02,
        params={"threshold": 1.2},
    )
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=0.0)
    action_rate = RewTerm(func=mdp.action_rate_l2_clamped, weight=-0.1)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    # Held at 0. A reach pays the bonus below instead of charging alive time.
    is_alive = RewTerm(
        func=mdp.is_alive_time_ramp,
        weight=0.0,
        params={"ramp_start_s": 8.0, "ramp_end_s": 16.0, "initial": 1.0, "final": 1.0},
    )
    clean_attempt_time = RewTerm(func=mdp.clean_attempt_time_bonus, weight=0.0)
    # One-shot +1 on the arrival step. weight * dt is the paid bonus.
    # 600 while that arrival resets the episode, then 200 once a reach redraws
    # the target. Staying in the gate does not keep paying.
    reach_success_bonus = RewTerm(
        func=mdp.ReachSuccessCriteria,
        weight=600.0,
        params={
            "command_name": "ee_pose",
            "asset_cfg": SceneEntityCfg("robot", body_names="ee_link"),
            "max_distance": 0.05,
            "max_angle_rad": 0.05,
            "max_lin_vel": float("inf"),
            "hold_square_max": 1,
        },
    )


@configclass
class CRIFTerminationsCfg:
    """Timeout, a one-shot reach, and a CRI line that does not end the episode."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Enabled until _ONE_SHOT_UNTIL. After that the term stays registered and
    # returns no dones, so the episode continues and the target is redrawn.
    reach_success = DoneTerm(
        func=mdp.reach_success,
        params={"reward_term_name": "reach_success_bonus", "enabled": True},
        time_out=False,
    )
    # Not an episode end. rewind_on_cri reads this threshold.
    OVF = DoneTerm(
        func=mdp.cri_boundary_continue,
        params={"threshold": 1.99},
    )


@configclass
class CRIFEventCfg:
    """A fresh arm on every reset. A reach redraws the target only after the one-shot phase."""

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
            # A timeout is a new episode, so it draws a new arm. A 1.99 rewind
            # restores this episode's spawn and does not run this event.
            "keep_failed_spawn": False,
        },
    )
    rewind_on_cri = EventTerm(
        func=mdp.rewind_arm_on_cri_limit,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={"enabled": True},
    )
    # Off until _ONE_SHOT_UNTIL. The robot config sets the tracked body.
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
    """CRI-F schedule. One iteration is 48 env steps.

    Until ``_ONE_SHOT_UNTIL`` a reach ends the episode and pays 600. After that
    step the reach termination turns off, a reach redraws the target, and the
    bonus falls to 200. The filter turns on at ``_FILTER_ON_STEP``, and the
    pose-tracking penalties go to 0. ``is_alive`` stays 0 for the whole run.
    """

    ovf_rewind_bonus_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.ovf_rewind_bonus.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _ONE_SHOT_UNTIL,
                "initial_weight": -0.02,
                "final_weight": -10.0,
            },
        },
    )
    # 1 until the one-shot phase ends, then 0. The term stays in the manager.
    reach_success_enabled = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "terminations.reach_success.params.enabled",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _ONE_SHOT_UNTIL,
                "initial_weight": 1.0,
                "final_weight": 0.0,
            },
        },
    )
    # 600 while a reach resets the episode, then 200 while a reach redraws the target.
    reach_success_bonus_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.reach_success_bonus.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _ONE_SHOT_UNTIL,
                "initial_weight": 600.0,
                "final_weight": 200.0,
            },
        },
    )
    # 0 during the one-shot phase, then 1. A reach draws a new target and the arm stays.
    resample_on_reach_enabled = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "events.resample_ee_pose_on_reach.params.enabled",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _ONE_SHOT_UNTIL,
                "initial_weight": 0.0,
                "final_weight": 1.0,
            },
        },
    )
    cri_filter_enabled = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "actions.arm_action.filter_enabled",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _FILTER_ON_STEP,
                "initial_weight": 0.0,
                "final_weight": 1.0,
            },
        },
    )
    # Same step as cri_filter_enabled.
    end_effector_position_tracking_weight = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "rewards.end_effector_position_tracking.weight",
            "modify_fn": mdp.reward_weight_step_by_step,
            "modify_params": {
                "switch_step": _FILTER_ON_STEP,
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
                "switch_step": _FILTER_ON_STEP,
                "initial_weight": -0.1,
                "final_weight": 0.0,
            },
        },
    )


def apply_cri_f(cfg, *, joint_names: list[str], ee_body: str, arm_links: list[str] | tuple[str, ...]) -> None:
    """Solve the CRI-level QP on every force and pressure row.

    ``filter_enabled`` stays false so training sends the policy velocity until
    the curriculum turns the filter on. ``ee_body`` and ``arm_links`` replace
    the observation and reach-resample defaults for this robot.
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
    cfg.events.resample_ee_pose_on_reach.params["asset_cfg"].body_names = [ee_body]
    # A timeout is a new episode, so it draws a new arm. A 1.99 rewind does not.
    cfg.events.reset_robot_joints.params["keep_failed_spawn"] = False


def apply_cri_f_play(cfg) -> None:
    """Play: filter from the first step, end on the first reach, rewind above 1.99.

    A prediction at or above 0.96 is sent at 10% speed and its CRI is computed
    again. Training does not take that branch. The one-shot curriculum is left
    out, so a long play does not start redrawing the target.
    """
    cfg.actions.arm_action.filter_enabled = True
    cfg.actions.arm_action.hard_scale_check = True
    cfg.terminations.reach_success.params["enabled"] = True
    cfg.events.resample_ee_pose_on_reach.params["enabled"] = False
    if cfg.curriculum is not None:
        cfg.curriculum.cri_filter_enabled = None
        cfg.curriculum.reach_success_enabled = None
        cfg.curriculum.resample_on_reach_enabled = None
        cfg.curriculum.reach_success_bonus_weight = None
    if hasattr(cfg.events, "rewind_on_cri"):
        cfg.events.rewind_on_cri.params["enabled"] = True
    # A timeout does not restore the attempt's spawn. The 1.99 event does.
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
        self.k = 3.2
        self.decimation = 1
        self.sim.render_interval = self.decimation
        self.episode_length_s = 10 * self.k
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 15.0
