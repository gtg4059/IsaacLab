# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10 CRI reach with three boxes placed around the anti-target heading.

Scene, rewards, events, terminations, and curriculum are :class:`UR10ReachEnvCfg`.
The arm action calls ``run_cri_filter`` with ``filter_enabled`` False, so the
joint command is the policy velocity and ``cri_filter_pre`` is that command's
CRI. Observations have no history. The three visual boxes are 120 deg apart,
measured from the direction opposite the current target. A sampled target closer
than 15 cm to a box surface is drawn again. Arm-box overlap is a tube of 8 cm
around the links: a hit during the episode rewinds the arm to its spawn, and a
hit at the moment the target is drawn samples another target so the boxes move.

Launch from the IsaacLab repo root:

* Train: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Reach-UR10-SIMPNet-v0``
* Play: ``./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Reach-UR10-SIMPNet-Play-v0 --num_envs 1``
"""

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs.mdp.commands.pose_command import UniformPoseTrigCommand
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.config.ur_10.joint_pos_env_cfg import UR10ReachEnvCfg
from isaaclab_tasks.manager_based.manipulation.reach.cri_reach_env_cfg import CRIReachSceneCfg

# Spawn pose for a target on +x. The live pose is rewritten from the current
# target: yaw 0 is opposite that target, then +120 deg and +240 deg.
_OBSTACLE_SIZE = mdp.SIMPNET_OBSTACLE_SIZE
_OBSTACLE_POSES = tuple(
    (
        mdp.SIMPNET_OBSTACLE_RADIUS[index] * math.cos(math.pi + mdp.SIMPNET_OBSTACLE_YAW_OFFSET[index]),
        mdp.SIMPNET_OBSTACLE_RADIUS[index] * math.sin(math.pi + mdp.SIMPNET_OBSTACLE_YAW_OFFSET[index]),
        mdp.SIMPNET_OBSTACLE_Z[index],
    )
    for index in range(3)
)
_OBSTACLE_COLORS = (
    (0.85, 0.35, 0.15),
    (0.15, 0.45, 0.85),
    (0.15, 0.65, 0.30),
)


def _visual_obstacle(index: int) -> AssetBaseCfg:
    """A cuboid with no collision API."""
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Obstacle{index}",
        spawn=sim_utils.CuboidCfg(
            size=_OBSTACLE_SIZE,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_OBSTACLE_COLORS[index]),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_OBSTACLE_POSES[index]),
    )


class SIMPNetPoseCommand(UniformPoseTrigCommand):
    """Polar reach target that stays 15 cm clear of the three boxes."""

    def _position_rejected(self, pos: torch.Tensor) -> torch.Tensor:
        return mdp.simpnet_target_too_close(pos)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        pos = self.pose_command_b[env_ids, :3]
        pending = self._position_rejected(pos)
        if pending.any():
            # Short radius, above the boxes, inside the 1 m ball. Used only if redraws fail.
            fixed = pos.clone()
            fixed[pending, 0] = 0.4
            fixed[pending, 1] = 0.0
            fixed[pending, 2] = 0.9
            self.pose_command_b[env_ids, :3] = fixed

    def _resample(self, env_ids):
        super()._resample(env_ids)
        if not self.robot.is_initialized:
            return
        if isinstance(env_ids, torch.Tensor):
            ids = env_ids.to(device=self.device, dtype=torch.long)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        # The arm pose is already written. Move the target, and the boxes with it,
        # until that arm is clear of the boxes.
        link_points = mdp.simpnet_arm_sample_points(mdp.simpnet_arm_link_positions_b(self._env, self.robot, ids))
        for _ in range(32):
            hit = mdp.simpnet_points_hit_obstacles(link_points, self.pose_command_b[ids, :2])
            if not bool(hit.any()):
                return
            self._resample_command(ids[hit])

    def _debug_vis_callback(self, event):
        super()._debug_vis_callback(event)
        if not self.robot.is_initialized:
            return
        mdp.sync_simpnet_obstacle_visuals(self._env, "ee_pose", self.robot)


def _use_direction_filter(cfg) -> None:
    """Solve CRI on the sent velocity and leave the joint command unchanged."""
    cfg.actions.arm_action = mdp.JointVelocityCriFilterActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=2.0,
        use_default_offset=True,
        # QP barrier and the maximum CRI accepted for a sent command.
        cri_limit=0.955,
        direction_gain=0.9,
        speed_enabled=False,
        strong_cri=0.92,
        strong_target=0.0095,
        filter_enabled=False,
    )


@configclass
class SIMPNetReachSceneCfg(CRIReachSceneCfg):
    """CRI reach scene plus three fixed visual boxes."""

    obstacle_0 = _visual_obstacle(0)
    obstacle_1 = _visual_obstacle(1)
    obstacle_2 = _visual_obstacle(2)


@configclass
class _SIMPNetNodesCfg(ObsGroup):
    """Joint-node features and the three boxes. No history."""

    node_features = ObsTerm(
        func=mdp.simpnet_node_features,
        params={
            "command_name": "ee_pose",
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=list(mdp.UR10_SIMPNET_LINK_NAMES),
                joint_names=list(mdp.UR10_SIMPNET_JOINT_NAMES),
                preserve_order=True,
            ),
        },
    )
    obstacles = ObsTerm(
        func=mdp.simpnet_obstacles,
        params={"command_name": "ee_pose", "asset_cfg": SceneEntityCfg("robot")},
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True
        self.history_length = 0


@configclass
class _CRIFCurrentCfg(ObsGroup):
    """CRI-F policy terms for the current step only."""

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


@configclass
class _SIMPNetCriticCfg(_CRIFCurrentCfg):
    """CRI-F terms plus the three boxes. The critic MLP reads this group."""

    obstacles = ObsTerm(
        func=mdp.simpnet_obstacles,
        params={"command_name": "ee_pose", "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class SIMPNetObservationsCfg:
    """Actor reads ``simpnet`` then ``cri``. Critic reads ``critic``. No history."""

    simpnet: _SIMPNetNodesCfg = _SIMPNetNodesCfg()
    cri: _CRIFCurrentCfg = _CRIFCurrentCfg()
    critic: _SIMPNetCriticCfg = _SIMPNetCriticCfg()


@configclass
class SIMPNetReachEnvCfg(UR10ReachEnvCfg):
    """UR10 CRI reach with fixed boxes. The filter is wired and left off."""

    scene: SIMPNetReachSceneCfg = SIMPNetReachSceneCfg(num_envs=8192, env_spacing=2.5)
    observations: SIMPNetObservationsCfg = SIMPNetObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        _use_direction_filter(self)
        self.commands.ee_pose.class_type = SIMPNetPoseCommand
        # Goal frame and the current EE frame.
        self.commands.ee_pose.debug_vis = True
        # Link tubes against the boxes. PhysX shapes stay off: the arm colliders
        # are removed, and putting them back hangs sim.reset at 8192 envs.
        self.events.rewind_on_obstacle = EventTerm(
            func=mdp.rewind_arm_on_obstacle_collision,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={
                "command_name": "ee_pose",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=list(mdp.SIMPNET_COLLISION_LINKS),
                    preserve_order=True,
                ),
                "enabled": True,
            },
        )


@configclass
class SIMPNetReachEnvCfg_PLAY(SIMPNetReachEnvCfg):
    """One environment, no observation noise, filter left off."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5
        self.viewer.eye = (4.5, 4.5, 4.5)
        self.observations.simpnet.enable_corruption = False
        self.observations.cri.enable_corruption = False
        self.observations.critic.enable_corruption = False
        # Same rollback line as training. 1.2 is only the soft penalty, and that weight is 0 here.
        self.terminations.OVF.params["threshold"] = 1.99
        if self.curriculum is not None and hasattr(self.curriculum, "ovf_threshold"):
            self.curriculum.ovf_threshold = None
        if self.curriculum is not None and hasattr(self.curriculum, "rewind_on_cri"):
            self.curriculum.rewind_on_cri = None
        if self.curriculum is not None and hasattr(self.curriculum, "ovf_rewind_bonus_weight"):
            self.curriculum.ovf_rewind_bonus_weight = None
        if self.curriculum is not None and hasattr(self.curriculum, "keep_failed_spawn"):
            self.curriculum.keep_failed_spawn = None
        if hasattr(self.events, "rewind_on_cri"):
            self.events.rewind_on_cri.params["enabled"] = True
        if hasattr(self.rewards, "ovf_rewind_bonus"):
            self.rewards.ovf_rewind_bonus.weight = 0.0
        self.commands.ee_pose.keep_command_until_success = True
        self.events.reset_robot_joints.params["keep_failed_spawn"] = True
        if self.curriculum is not None and hasattr(self.curriculum, "resample_on_reset"):
            self.curriculum.resample_on_reset.params["switch_step"] = 0
        if hasattr(self.events, "early_spline_velocity_offset"):
            self.events.early_spline_velocity_offset.params["std"] = 0.0
        if self.curriculum is not None and hasattr(self.curriculum, "early_spline_velocity_offset"):
            spline = self.curriculum.early_spline_velocity_offset.params["modify_params"]
            spline["amplitude"] = 0.0
        self.commands.ee_pose.debug_vis = True
        if hasattr(self.rewards, "CRI_OVF"):
            self.rewards.CRI_OVF.params["limit"] = 0.96
