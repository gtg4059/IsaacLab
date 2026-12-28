# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import logging
import os
import time
import weakref
from pathlib import Path

import torch

import omni.physics.tensors.impl.api as physx
from isaacsim.core.simulation_manager import SimulationManager

import isaaclab.utils.math as math_utils
from isaaclab.utils.buffers import TimestampedBuffer

# import logger
logger = logging.getLogger(__name__)

import sfd_coreservice

_cudacri_dir = Path(__file__).resolve().parent


def acceleration_cbf_delta(
    cri: torch.Tensor, jac: torch.Tensor, limit: float, passes: int = 4
) -> torch.Tensor:
    """Minimum-norm acceleration change for the level set ``cri <= limit``.

    ``cri`` has shape (N, P) and ``jac`` is ``∂cri/∂qdd`` with shape (N, P, J).
    Each pass removes the worst point's excess with one step along that row.
    """
    delta = cri.new_zeros(cri.shape[0], jac.shape[-1])
    rows = torch.arange(cri.shape[0], device=cri.device)
    for _ in range(int(passes)):
        pred = cri + torch.einsum("npj,nj->np", jac, delta)
        excess = pred - float(limit)
        worst, index = excess.max(dim=-1)
        gradient = jac[rows, index]
        denom = gradient.pow(2).sum(dim=-1).clamp_min(1.0e-8)
        step = torch.where(worst > 0.0, worst / denom, torch.zeros_like(worst))
        delta = delta - step.unsqueeze(-1) * gradient
    return delta


def torque_cbf_delta(
    cri: torch.Tensor,
    jac: torch.Tensor,
    limit: float,
    tau: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    passes: int = 4,
) -> torch.Tensor:
    """Minimum-norm torque change for ``cri <= limit`` inside the torque box.

    ``jac`` is ``∂cri/∂τ`` with shape (N, P, J). A joint already on a torque
    bound is left out of the step when the correction would leave the box.
    The returned change keeps ``tau + delta`` inside ``[lower, upper]``.
    """
    # The box projection below promotes ``delta`` to ``tau``'s dtype. The
    # Jacobian is built in the certificate dtype, so the level-set step uses
    # ``tau``'s dtype for every pass.
    work = tau.dtype
    cri_w = cri.to(device=tau.device, dtype=work)
    jac_w = jac.to(device=tau.device, dtype=work)
    delta = cri_w.new_zeros(cri_w.shape[0], jac_w.shape[-1])
    rows = torch.arange(cri_w.shape[0], device=cri_w.device)
    lower = lower.to(device=tau.device, dtype=work)
    upper = upper.to(device=tau.device, dtype=work)
    for _ in range(int(passes)):
        pred = cri_w + torch.einsum("npj,nj->np", jac_w, delta)
        excess = pred - float(limit)
        worst, index = excess.max(dim=-1)
        gradient = jac_w[rows, index]
        held = tau + delta
        # The correcting step is ``-(excess / ||g||^2) g``, so a positive
        # component of ``g`` decreases that joint's torque.
        blocked = ((held >= upper - 1.0e-6) & (gradient < 0.0)) | ((held <= lower + 1.0e-6) & (gradient > 0.0))
        free = torch.where(blocked, torch.zeros_like(gradient), gradient)
        denom = free.pow(2).sum(dim=-1)
        active = (worst > 0.0) & (denom > 1.0e-8)
        step = torch.where(active, worst / denom.clamp_min(1.0e-8), torch.zeros_like(worst))
        delta = delta - step.unsqueeze(-1) * free
        delta = torch.maximum(torch.minimum(tau + delta, upper), lower) - tau
    return delta


class ArticulationData:
    """Data container for an articulation.

    This class contains the data for an articulation in the simulation. The data includes the state of
    the root rigid body, the state of all the bodies in the articulation, and the joint state. The data is
    stored in the simulation world frame unless otherwise specified.

    An articulation is comprised of multiple rigid bodies or links. For a rigid body, there are two frames
    of reference that are used:

    - Actor frame: The frame of reference of the rigid body prim. This typically corresponds to the Xform prim
      with the rigid body schema.
    - Center of mass frame: The frame of reference of the center of mass of the rigid body.

    Depending on the settings, the two frames may not coincide with each other. In the robotics sense, the actor frame
    can be interpreted as the link frame.
    """

    def __init__(self, root_physx_view: physx.ArticulationView, device: str):
        """Initializes the articulation data.

        Args:
            root_physx_view: The root articulation view.
            device: The device used for processing.
        """
        # Set the parameters
        self.device = device
        # Set the root articulation view
        # note: this is stored as a weak reference to avoid circular references between the asset class
        #  and the data container. This is important to avoid memory leaks.
        self._root_physx_view: physx.ArticulationView = weakref.proxy(root_physx_view)

        # Set initial time stamp
        self._sim_timestamp = 0.0

        # obtain global simulation view
        self._physics_sim_view = SimulationManager.get_physics_sim_view()
        gravity = self._physics_sim_view.get_gravity()
        # Convert to direction vector
        gravity_dir = torch.tensor((gravity[0], gravity[1], gravity[2]), device=self.device)
        gravity_dir = math_utils.normalize(gravity_dir.unsqueeze(0)).squeeze(0)

        # Initialize constants
        self.GRAVITY_VEC_W = gravity_dir.repeat(self._root_physx_view.count, 1)
        self.FORWARD_VEC_B = torch.tensor((1.0, 0.0, 0.0), device=self.device).repeat(self._root_physx_view.count, 1)

        # Initialize history for finite differencing
        self._previous_joint_vel = self._root_physx_view.get_dof_velocities().clone()

        # -- CRI (buffers before solver warm-up)
        self._CRI = TimestampedBuffer()
        self._CRI_float = TimestampedBuffer()
        self._cri_q_f64: torch.Tensor | None = None
        self._cri_qd_f64: torch.Tensor | None = None
        # First CRI eval at the current sim timestamp (survives mid-step joint writes / env reset).
        self._traj_cri_timestamp = -1.0
        self._traj_q: torch.Tensor | None = None
        self._traj_qd: torch.Tensor | None = None
        self._traj_cri: torch.Tensor | None = None
        self._cri_inference_time_s = 0.0
        self._cri_inference_count = 0
        self._cri_inference_time_total_s = 0.0
        self._cri_inference_time_min_s = float("inf")
        self._cri_inference_time_max_s = 0.0
        self._cri_inference_samples_s: list[float] = []
        self._cri_cuda_start_evt: torch.cuda.Event | None = None
        self._cri_cuda_end_evt: torch.cuda.Event | None = None
        # Mid-step env reset: keep pre-reset CRI for non-reset envs; refresh only dirty rows.
        self._cri_dirty: torch.Tensor | None = None
        self._cri_last_batch_rows: int = 0
        # Last physics timestamp that ran RunSolver_CUDA_CRI_AtMotionState (once-per-step guard).
        self._cri_solved_timestamp: float = -1.0
        # Pose → CRI row from a full-N TRT solve (batch=1 ≠ batch=N numerically).
        self._cri_nbatch_row_cache: dict[tuple, torch.Tensor] = {}
        # Path counters for once-per-step verification (printed when SFD_CRI_TIMING=1).
        self._cri_path_full: int = 0
        self._cri_path_dirty_full: int = 0
        self._cri_path_dirty_cache: int = 0
        self._cri_path_dirty_identical_solve: int = 0
        self._cri_path_dirty_skip: int = 0
        # Opt-in CRI-F path (Isaac-Reach-UR10-CRI-F-v0 only). Off by default:
        # Isaac-Reach-UR10-v0 and every other env keep AtMotionState.
        self._cri_f_obs: bool = False
        self._cri_filter_mode: bool = False
        self._cri_filter_delta: torch.Tensor | None = None
        self._cri_filter_cri_out: torch.Tensor | None = None
        # Forward of the policy command, before the filter replaces it.
        self._cri_filter_raw: torch.Tensor | None = None
        self._cri_filter_qd_cmd: torch.Tensor | None = None
        self._cri_filter_qd_rl: torch.Tensor | None = None
        # Joint position the last filter call actually forwarded.
        self._cri_filter_q: torch.Tensor | None = None
        # Start of a torque step. None keeps the constant-velocity pose.
        self._cri_accel_q_start: torch.Tensor | None = None
        self._cri_accel_qd_start: torch.Tensor | None = None
        # 0 already under the limit, 1..4 the pass that crossed under, -1 still over.
        self._cri_filter_hard_passes: torch.Tensor | None = None
        # {env, 5}. Column 0 is CRI entering the loop. Column k is held CRI after pass k.
        self._cri_filter_cri_trace: torch.Tensor | None = None
        # h(x) = 0 at this CRI. The sent command is the library projection.
        self._cri_filter_limit: float = 0.96
        self._cri_filter_cbf_alpha: float = 0.02
        self._cri_filter_approach_limit: float = 0.96 * (1.0 - 0.02)
        self._cri_filter_enabled: bool = False
        self._cri_filter_direction_gain: float = 0.9
        self._cri_filter_speed_enabled: bool = False
        self._cri_filter_strong_cri: float = 0.92
        self._cri_filter_strong_target: float = 0.0095
        # Last-dim of the policy CRI vector. Filter on and off must share it.
        self._cri_point_count: int | None = None
        # Policy sees this on the next observation. The trajectory filter does not change it.
        self._cri_obs_hold: torch.Tensor | None = None
        self._cri_obs_hold_step: int | None = None
        self._cri_obs_hold_return: torch.Tensor | None = None
        self._cri_atmotion_warmed: bool = False
        self._cri_f_runtime_ready: bool = False
        self._cri_f_control_steps: int = 0
        self._cri_f_runtime_solves: int = 0
        self._cri_f_last_solve_timestamp: float = -1.0

        self.solver = sfd_coreservice.CoreService(str(_cudacri_dir), self._root_physx_view.count)
        self.solver.RunSolver_CUDA_LoadAnalysisForCRI(str(_cudacri_dir))
        # AtMotionState warmup is deferred to the first AtMotionState CRI access so
        # Isaac-Reach-UR10-CRI-F-v0 never runs that solver.
        
        # Initialize the lazy buffers.
        # -- link frame w.r.t. world frame
        self._root_link_pose_w = TimestampedBuffer()
        self._root_link_vel_w = TimestampedBuffer()
        self._body_link_pose_w = TimestampedBuffer()
        self._body_link_vel_w = TimestampedBuffer()
        # -- com frame w.r.t. link frame
        self._body_com_pose_b = TimestampedBuffer()
        # -- com frame w.r.t. world frame
        self._root_com_pose_w = TimestampedBuffer()
        self._root_com_vel_w = TimestampedBuffer()
        self._body_com_pose_w = TimestampedBuffer()
        self._body_com_vel_w = TimestampedBuffer()
        self._body_com_acc_w = TimestampedBuffer()
        # -- combined state (these are cached as they concatenate)
        self._root_state_w = TimestampedBuffer()
        self._root_link_state_w = TimestampedBuffer()
        self._root_com_state_w = TimestampedBuffer()
        self._body_state_w = TimestampedBuffer()
        self._body_link_state_w = TimestampedBuffer()
        self._body_com_state_w = TimestampedBuffer()
        # -- joint state
        self._joint_pos = TimestampedBuffer()
        self._joint_vel = TimestampedBuffer()
        self._joint_acc = TimestampedBuffer()
        self._body_incoming_joint_wrench_b = TimestampedBuffer()

    def update(self, dt: float):
        self._dt = dt
        # update the simulation timestamp
        self._sim_timestamp += dt
        # Trigger an update of the joint acceleration buffer at a higher frequency
        # since we do finite differencing.
        self.joint_acc

    ##
    # Names.
    ##

    body_names: list[str] = None
    """Body names in the order parsed by the simulation view."""

    joint_names: list[str] = None
    """Joint names in the order parsed by the simulation view."""

    fixed_tendon_names: list[str] = None
    """Fixed tendon names in the order parsed by the simulation view."""

    spatial_tendon_names: list[str] = None
    """Spatial tendon names in the order parsed by the simulation view."""

    ##
    # Defaults - Initial state.
    ##

    default_root_state: torch.Tensor = None
    """Default root state ``[pos, quat, lin_vel, ang_vel]`` in the local environment frame.
    Shape is (num_instances, 13).

    The position and quaternion are of the articulation root's actor frame. Meanwhile, the linear and angular
    velocities are of its center of mass frame.

    This quantity is configured through the :attr:`isaaclab.assets.ArticulationCfg.init_state` parameter.
    """

    default_joint_pos: torch.Tensor = None
    """Default joint positions of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the :attr:`isaaclab.assets.ArticulationCfg.init_state` parameter.
    """

    default_joint_vel: torch.Tensor = None
    """Default joint velocities of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the :attr:`isaaclab.assets.ArticulationCfg.init_state` parameter.
    """

    ##
    # Defaults - Physical properties.
    ##

    default_mass: torch.Tensor = None
    """Default mass for all the bodies in the articulation. Shape is (num_instances, num_bodies).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_inertia: torch.Tensor = None
    """Default inertia for all the bodies in the articulation. Shape is (num_instances, num_bodies, 9).

    The inertia tensor should be given with respect to the center of mass, expressed in the articulation links'
    actor frame. The values are stored in the order
    :math:`[I_{xx}, I_{yx}, I_{zx}, I_{xy}, I_{yy}, I_{zy}, I_{xz}, I_{yz}, I_{zz}]`. However, due to the
    symmetry of inertia tensors, row- and column-major orders are equivalent.

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_joint_stiffness: torch.Tensor = None
    """Default joint stiffness of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the actuator model's :attr:`isaaclab.actuators.ActuatorBaseCfg.stiffness`
    parameter. If the parameter's value is None, the value parsed from the USD schema, at the time of initialization,
    is used.

    .. attention::
        The default stiffness is the value configured by the user or the value parsed from the USD schema.
        It should not be confused with :attr:`joint_stiffness`, which is the value set into the simulation.
    """

    default_joint_damping: torch.Tensor = None
    """Default joint damping of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the actuator model's :attr:`isaaclab.actuators.ActuatorBaseCfg.damping`
    parameter. If the parameter's value is None, the value parsed from the USD schema, at the time of initialization,
    is used.

    .. attention::
        The default stiffness is the value configured by the user or the value parsed from the USD schema.
        It should not be confused with :attr:`joint_damping`, which is the value set into the simulation.
    """

    default_joint_armature: torch.Tensor = None
    """Default joint armature of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the actuator model's :attr:`isaaclab.actuators.ActuatorBaseCfg.armature`
    parameter. If the parameter's value is None, the value parsed from the USD schema, at the time of initialization,
    is used.
    """

    default_joint_friction_coeff: torch.Tensor = None
    """Default joint static friction coefficient of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the actuator model's :attr:`isaaclab.actuators.ActuatorBaseCfg.friction`
    parameter. If the parameter's value is None, the value parsed from the USD schema, at the time of initialization,
    is used.

    Note:
        In Isaac Sim 4.5, this parameter is modeled as a coefficient. In Isaac Sim 5.0 and later,
        it is modeled as an effort (torque or force).
    """

    default_joint_dynamic_friction_coeff: torch.Tensor = None
    """Default joint dynamic friction coefficient of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the actuator model's
    :attr:`isaaclab.actuators.ActuatorBaseCfg.dynamic_friction` parameter. If the parameter's value is None,
    the value parsed from the USD schema, at the time of initialization, is used.

    Note:
        In Isaac Sim 4.5, this parameter is modeled as a coefficient. In Isaac Sim 5.0 and later,
        it is modeled as an effort (torque or force).
    """

    default_joint_viscous_friction_coeff: torch.Tensor = None
    """Default joint viscous friction coefficient of all joints. Shape is (num_instances, num_joints).

    This quantity is configured through the actuator model's
    :attr:`isaaclab.actuators.ActuatorBaseCfg.viscous_friction` parameter. If the parameter's value is None,
    the value parsed from the USD schema, at the time of initialization, is used.
    """

    default_joint_pos_limits: torch.Tensor = None
    """Default joint position limits of all joints. Shape is (num_instances, num_joints, 2).

    The limits are in the order :math:`[lower, upper]`. They are parsed from the USD schema at the
    time of initialization.
    """

    default_fixed_tendon_stiffness: torch.Tensor = None
    """Default tendon stiffness of all fixed tendons. Shape is (num_instances, num_fixed_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_fixed_tendon_damping: torch.Tensor = None
    """Default tendon damping of all fixed tendons. Shape is (num_instances, num_fixed_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_fixed_tendon_limit_stiffness: torch.Tensor = None
    """Default tendon limit stiffness of all fixed tendons. Shape is (num_instances, num_fixed_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_fixed_tendon_rest_length: torch.Tensor = None
    """Default tendon rest length of all fixed tendons. Shape is (num_instances, num_fixed_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_fixed_tendon_offset: torch.Tensor = None
    """Default tendon offset of all fixed tendons. Shape is (num_instances, num_fixed_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_fixed_tendon_pos_limits: torch.Tensor = None
    """Default tendon position limits of all fixed tendons. Shape is (num_instances, num_fixed_tendons, 2).

    The position limits are in the order :math:`[lower, upper]`. They are parsed from the USD schema at the time of
    initialization.
    """

    default_spatial_tendon_stiffness: torch.Tensor = None
    """Default tendon stiffness of all spatial tendons. Shape is (num_instances, num_spatial_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_spatial_tendon_damping: torch.Tensor = None
    """Default tendon damping of all spatial tendons. Shape is (num_instances, num_spatial_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_spatial_tendon_limit_stiffness: torch.Tensor = None
    """Default tendon limit stiffness of all spatial tendons. Shape is (num_instances, num_spatial_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    default_spatial_tendon_offset: torch.Tensor = None
    """Default tendon offset of all spatial tendons. Shape is (num_instances, num_spatial_tendons).

    This quantity is parsed from the USD schema at the time of initialization.
    """

    ##
    # Joint commands -- Set into simulation.
    ##

    joint_pos_target: torch.Tensor = None
    """Joint position targets commanded by the user. Shape is (num_instances, num_joints).

    For an implicit actuator model, the targets are directly set into the simulation.
    For an explicit actuator model, the targets are used to compute the joint torques (see :attr:`applied_torque`),
    which are then set into the simulation.
    """

    joint_vel_target: torch.Tensor = None
    """Joint velocity targets commanded by the user. Shape is (num_instances, num_joints).

    For an implicit actuator model, the targets are directly set into the simulation.
    For an explicit actuator model, the targets are used to compute the joint torques (see :attr:`applied_torque`),
    which are then set into the simulation.
    """

    joint_effort_target: torch.Tensor = None
    """Joint effort targets commanded by the user. Shape is (num_instances, num_joints).

    For an implicit actuator model, the targets are directly set into the simulation.
    For an explicit actuator model, the targets are used to compute the joint torques (see :attr:`applied_torque`),
    which are then set into the simulation.
    """

    ##
    # Joint commands -- Explicit actuators.
    ##

    computed_torque: torch.Tensor = None
    """Joint torques computed from the actuator model (before clipping). Shape is (num_instances, num_joints).

    This quantity is the raw torque output from the actuator mode, before any clipping is applied.
    It is exposed for users who want to inspect the computations inside the actuator model.
    For instance, to penalize the learning agent for a difference between the computed and applied torques.
    """

    applied_torque: torch.Tensor = None
    """Joint torques applied from the actuator model (after clipping). Shape is (num_instances, num_joints).

    These torques are set into the simulation, after clipping the :attr:`computed_torque` based on the
    actuator model.
    """

    ##
    # Joint properties.
    ##

    joint_stiffness: torch.Tensor = None
    """Joint stiffness provided to the simulation. Shape is (num_instances, num_joints).

    In the case of explicit actuators, the value for the corresponding joints is zero.
    """

    joint_damping: torch.Tensor = None
    """Joint damping provided to the simulation. Shape is (num_instances, num_joints)

    In the case of explicit actuators, the value for the corresponding joints is zero.
    """

    joint_armature: torch.Tensor = None
    """Joint armature provided to the simulation. Shape is (num_instances, num_joints)."""

    joint_friction_coeff: torch.Tensor = None
    """Joint static friction coefficient provided to the simulation. Shape is (num_instances, num_joints).

    Note: In Isaac Sim 4.5, this parameter is modeled as a coefficient. In Isaac Sim 5.0 and later,
    it is modeled as an effort (torque or force).
    """

    joint_dynamic_friction_coeff: torch.Tensor = None
    """Joint dynamic friction coefficient provided to the simulation. Shape is (num_instances, num_joints).

    Note: In Isaac Sim 4.5, this parameter is modeled as a coefficient. In Isaac Sim 5.0 and later,
    it is modeled as an effort (torque or force).
    """

    joint_viscous_friction_coeff: torch.Tensor = None
    """Joint viscous friction coefficient provided to the simulation. Shape is (num_instances, num_joints)."""

    joint_pos_limits: torch.Tensor = None
    """Joint position limits provided to the simulation. Shape is (num_instances, num_joints, 2).

    The limits are in the order :math:`[lower, upper]`.
    """

    joint_vel_limits: torch.Tensor = None
    """Joint maximum velocity provided to the simulation. Shape is (num_instances, num_joints)."""

    joint_effort_limits: torch.Tensor = None
    """Joint maximum effort provided to the simulation. Shape is (num_instances, num_joints)."""

    ##
    # Joint properties - Custom.
    ##

    soft_joint_pos_limits: torch.Tensor = None
    r"""Soft joint positions limits for all joints. Shape is (num_instances, num_joints, 2).

    The limits are in the order :math:`[lower, upper]`.The soft joint position limits are computed as
    a sub-region of the :attr:`joint_pos_limits` based on the
    :attr:`~isaaclab.assets.ArticulationCfg.soft_joint_pos_limit_factor` parameter.

    Consider the joint position limits :math:`[lower, upper]` and the soft joint position limits
    :math:`[soft_lower, soft_upper]`. The soft joint position limits are computed as:

    .. math::

        soft\_lower = (lower + upper) / 2 - factor * (upper - lower) / 2
        soft\_upper = (lower + upper) / 2 + factor * (upper - lower) / 2

    The soft joint position limits help specify a safety region around the joint limits. It isn't used by the
    simulation, but is useful for learning agents to prevent the joint positions from violating the limits.
    """

    soft_joint_vel_limits: torch.Tensor = None
    """Soft joint velocity limits for all joints. Shape is (num_instances, num_joints).

    These are obtained from the actuator model. It may differ from :attr:`joint_vel_limits` if the actuator model
    has a variable velocity limit model. For instance, in a variable gear ratio actuator model.
    """

    gear_ratio: torch.Tensor = None
    """Gear ratio for relating motor torques to applied Joint torques. Shape is (num_instances, num_joints)."""

    ##
    # Fixed tendon properties.
    ##

    fixed_tendon_stiffness: torch.Tensor = None
    """Fixed tendon stiffness provided to the simulation. Shape is (num_instances, num_fixed_tendons)."""

    fixed_tendon_damping: torch.Tensor = None
    """Fixed tendon damping provided to the simulation. Shape is (num_instances, num_fixed_tendons)."""

    fixed_tendon_limit_stiffness: torch.Tensor = None
    """Fixed tendon limit stiffness provided to the simulation. Shape is (num_instances, num_fixed_tendons)."""

    fixed_tendon_rest_length: torch.Tensor = None
    """Fixed tendon rest length provided to the simulation. Shape is (num_instances, num_fixed_tendons)."""

    fixed_tendon_offset: torch.Tensor = None
    """Fixed tendon offset provided to the simulation. Shape is (num_instances, num_fixed_tendons)."""

    fixed_tendon_pos_limits: torch.Tensor = None
    """Fixed tendon position limits provided to the simulation. Shape is (num_instances, num_fixed_tendons, 2)."""

    ##
    # Spatial tendon properties.
    ##

    spatial_tendon_stiffness: torch.Tensor = None
    """Spatial tendon stiffness provided to the simulation. Shape is (num_instances, num_spatial_tendons)."""

    spatial_tendon_damping: torch.Tensor = None
    """Spatial tendon damping provided to the simulation. Shape is (num_instances, num_spatial_tendons)."""

    spatial_tendon_limit_stiffness: torch.Tensor = None
    """Spatial tendon limit stiffness provided to the simulation. Shape is (num_instances, num_spatial_tendons)."""

    spatial_tendon_offset: torch.Tensor = None
    """Spatial tendon offset provided to the simulation. Shape is (num_instances, num_spatial_tendons)."""

    ##
    # Root state properties.
    ##

    @property
    def root_link_pose_w(self) -> torch.Tensor:
        """Root link pose ``[pos, quat]`` in simulation world frame. Shape is (num_instances, 7).

        This quantity is the pose of the articulation root's actor frame relative to the world.
        The orientation is provided in (w, x, y, z) format.
        """
        if self._root_link_pose_w.timestamp < self._sim_timestamp:
            # read data from simulation
            pose = self._root_physx_view.get_root_transforms().clone()
            pose[:, 3:7] = math_utils.convert_quat(pose[:, 3:7], to="wxyz")
            # set the buffer data and timestamp
            self._root_link_pose_w.data = pose
            self._root_link_pose_w.timestamp = self._sim_timestamp

        return self._root_link_pose_w.data

    @property
    def root_link_vel_w(self) -> torch.Tensor:
        """Root link velocity ``[lin_vel, ang_vel]`` in simulation world frame. Shape is (num_instances, 6).

        This quantity contains the linear and angular velocities of the articulation root's actor frame
        relative to the world.
        """
        if self._root_link_vel_w.timestamp < self._sim_timestamp:
            # read the CoM velocity
            vel = self.root_com_vel_w.clone()
            # adjust linear velocity to link from center of mass
            vel[:, :3] += torch.linalg.cross(
                vel[:, 3:], math_utils.quat_apply(self.root_link_quat_w, -self.body_com_pos_b[:, 0]), dim=-1
            )
            # set the buffer data and timestamp
            self._root_link_vel_w.data = vel
            self._root_link_vel_w.timestamp = self._sim_timestamp

        return self._root_link_vel_w.data

    @property
    def root_com_pose_w(self) -> torch.Tensor:
        """Root center of mass pose ``[pos, quat]`` in simulation world frame. Shape is (num_instances, 7).

        This quantity is the pose of the articulation root's center of mass frame relative to the world.
        The orientation is provided in (w, x, y, z) format.
        """
        if self._root_com_pose_w.timestamp < self._sim_timestamp:
            # apply local transform to center of mass frame
            pos, quat = math_utils.combine_frame_transforms(
                self.root_link_pos_w, self.root_link_quat_w, self.body_com_pos_b[:, 0], self.body_com_quat_b[:, 0]
            )
            # set the buffer data and timestamp
            self._root_com_pose_w.data = torch.cat((pos, quat), dim=-1)
            self._root_com_pose_w.timestamp = self._sim_timestamp

        return self._root_com_pose_w.data

    @property
    def root_com_vel_w(self) -> torch.Tensor:
        """Root center of mass velocity ``[lin_vel, ang_vel]`` in simulation world frame. Shape is (num_instances, 6).

        This quantity contains the linear and angular velocities of the articulation root's center of mass frame
        relative to the world.
        """
        if self._root_com_vel_w.timestamp < self._sim_timestamp:
            self._root_com_vel_w.data = self._root_physx_view.get_root_velocities()
            self._root_com_vel_w.timestamp = self._sim_timestamp

        return self._root_com_vel_w.data

    @property
    def root_state_w(self):
        """Root state ``[pos, quat, lin_vel, ang_vel]`` in simulation world frame. Shape is (num_instances, 13).

        The position and quaternion are of the articulation root's actor frame relative to the world. Meanwhile,
        the linear and angular velocities are of the articulation root's center of mass frame.
        """
        if self._root_state_w.timestamp < self._sim_timestamp:
            self._root_state_w.data = torch.cat((self.root_link_pose_w, self.root_com_vel_w), dim=-1)
            self._root_state_w.timestamp = self._sim_timestamp

        return self._root_state_w.data

    @property
    def root_link_state_w(self):
        """Root state ``[pos, quat, lin_vel, ang_vel]`` in simulation world frame. Shape is (num_instances, 13).

        The position, quaternion, and linear/angular velocity are of the articulation root's actor frame relative to the
        world.
        """
        if self._root_link_state_w.timestamp < self._sim_timestamp:
            self._root_link_state_w.data = torch.cat((self.root_link_pose_w, self.root_link_vel_w), dim=-1)
            self._root_link_state_w.timestamp = self._sim_timestamp

        return self._root_link_state_w.data

    @property
    def root_com_state_w(self):
        """Root center of mass state ``[pos, quat, lin_vel, ang_vel]`` in simulation world frame.
        Shape is (num_instances, 13).

        The position, quaternion, and linear/angular velocity are of the articulation root link's center of mass frame
        relative to the world. Center of mass frame is assumed to be the same orientation as the link rather than the
        orientation of the principle inertia.
        """
        if self._root_com_state_w.timestamp < self._sim_timestamp:
            self._root_com_state_w.data = torch.cat((self.root_com_pose_w, self.root_com_vel_w), dim=-1)
            self._root_com_state_w.timestamp = self._sim_timestamp

        return self._root_com_state_w.data

    ##
    # Body state properties.
    ##

    @property
    def body_link_pose_w(self) -> torch.Tensor:
        """Body link pose ``[pos, quat]`` in simulation world frame.
        Shape is (num_instances, num_bodies, 7).

        This quantity is the pose of the articulation links' actor frame relative to the world.
        The orientation is provided in (w, x, y, z) format.
        """
        if self._body_link_pose_w.timestamp < self._sim_timestamp:
            # perform forward kinematics (shouldn't cause overhead if it happened already)
            self._physics_sim_view.update_articulations_kinematic()
            # read data from simulation
            poses = self._root_physx_view.get_link_transforms().clone()
            poses[..., 3:7] = math_utils.convert_quat(poses[..., 3:7], to="wxyz")
            # set the buffer data and timestamp
            self._body_link_pose_w.data = poses
            self._body_link_pose_w.timestamp = self._sim_timestamp

        return self._body_link_pose_w.data

    @property
    def body_link_vel_w(self) -> torch.Tensor:
        """Body link velocity ``[lin_vel, ang_vel]`` in simulation world frame.
        Shape is (num_instances, num_bodies, 6).

        This quantity contains the linear and angular velocities of the articulation links' actor frame
        relative to the world.
        """
        if self._body_link_vel_w.timestamp < self._sim_timestamp:
            # read data from simulation
            velocities = self.body_com_vel_w.clone()
            # adjust linear velocity to link from center of mass
            velocities[..., :3] += torch.linalg.cross(
                velocities[..., 3:], math_utils.quat_apply(self.body_link_quat_w, -self.body_com_pos_b), dim=-1
            )
            # set the buffer data and timestamp
            self._body_link_vel_w.data = velocities
            self._body_link_vel_w.timestamp = self._sim_timestamp

        return self._body_link_vel_w.data

    @property
    def body_com_pose_w(self) -> torch.Tensor:
        """Body center of mass pose ``[pos, quat]`` in simulation world frame.
        Shape is (num_instances, num_bodies, 7).

        This quantity is the pose of the center of mass frame of the articulation links relative to the world.
        The orientation is provided in (w, x, y, z) format.
        """
        if self._body_com_pose_w.timestamp < self._sim_timestamp:
            # apply local transform to center of mass frame
            pos, quat = math_utils.combine_frame_transforms(
                self.body_link_pos_w, self.body_link_quat_w, self.body_com_pos_b, self.body_com_quat_b
            )
            # set the buffer data and timestamp
            self._body_com_pose_w.data = torch.cat((pos, quat), dim=-1)
            self._body_com_pose_w.timestamp = self._sim_timestamp

        return self._body_com_pose_w.data

    @property
    def body_com_vel_w(self) -> torch.Tensor:
        """Body center of mass velocity ``[lin_vel, ang_vel]`` in simulation world frame.
        Shape is (num_instances, num_bodies, 6).

        This quantity contains the linear and angular velocities of the articulation links' center of mass frame
        relative to the world.
        """
        if self._body_com_vel_w.timestamp < self._sim_timestamp:
            self._body_com_vel_w.data = self._root_physx_view.get_link_velocities()
            self._body_com_vel_w.timestamp = self._sim_timestamp

        return self._body_com_vel_w.data

    @property
    def body_state_w(self):
        """State of all bodies `[pos, quat, lin_vel, ang_vel]` in simulation world frame.
        Shape is (num_instances, num_bodies, 13).

        The position and quaternion are of all the articulation links' actor frame. Meanwhile, the linear and angular
        velocities are of the articulation links's center of mass frame.
        """
        if self._body_state_w.timestamp < self._sim_timestamp:
            self._body_state_w.data = torch.cat((self.body_link_pose_w, self.body_com_vel_w), dim=-1)
            self._body_state_w.timestamp = self._sim_timestamp

        return self._body_state_w.data

    @property
    def body_link_state_w(self):
        """State of all bodies' link frame`[pos, quat, lin_vel, ang_vel]` in simulation world frame.
        Shape is (num_instances, num_bodies, 13).

        The position, quaternion, and linear/angular velocity are of the body's link frame relative to the world.
        """
        if self._body_link_state_w.timestamp < self._sim_timestamp:
            self._body_link_state_w.data = torch.cat((self.body_link_pose_w, self.body_link_vel_w), dim=-1)
            self._body_link_state_w.timestamp = self._sim_timestamp

        return self._body_link_state_w.data

    @property
    def body_com_state_w(self):
        """State of all bodies center of mass `[pos, quat, lin_vel, ang_vel]` in simulation world frame.
        Shape is (num_instances, num_bodies, 13).

        The position, quaternion, and linear/angular velocity are of the body's center of mass frame relative to the
        world. Center of mass frame is assumed to be the same orientation as the link rather than the orientation of the
        principle inertia.
        """
        if self._body_com_state_w.timestamp < self._sim_timestamp:
            self._body_com_state_w.data = torch.cat((self.body_com_pose_w, self.body_com_vel_w), dim=-1)
            self._body_com_state_w.timestamp = self._sim_timestamp

        return self._body_com_state_w.data

    @property
    def body_com_acc_w(self):
        """Acceleration of all bodies center of mass ``[lin_acc, ang_acc]``.
        Shape is (num_instances, num_bodies, 6).

        All values are relative to the world.
        """
        if self._body_com_acc_w.timestamp < self._sim_timestamp:
            # read data from simulation and set the buffer data and timestamp
            self._body_com_acc_w.data = self._root_physx_view.get_link_accelerations()
            self._body_com_acc_w.timestamp = self._sim_timestamp

        return self._body_com_acc_w.data

    @property
    def body_com_pose_b(self) -> torch.Tensor:
        """Center of mass pose ``[pos, quat]`` of all bodies in their respective body's link frames.
        Shape is (num_instances, 1, 7).

        This quantity is the pose of the center of mass frame of the rigid body relative to the body's link frame.
        The orientation is provided in (w, x, y, z) format.

        The link-frame COM does not change with the physics step. It is read
        again only when the cache is empty or a COM write marks the timestamp
        negative.
        """
        if self._body_com_pose_b.data is None or self._body_com_pose_b.timestamp < 0.0:
            # read data from simulation
            pose = self._root_physx_view.get_coms().to(self.device)
            pose[..., 3:7] = math_utils.convert_quat(pose[..., 3:7], to="wxyz")
            # set the buffer data and timestamp
            self._body_com_pose_b.data = pose
        self._body_com_pose_b.timestamp = self._sim_timestamp

        return self._body_com_pose_b.data

    @property
    def body_incoming_joint_wrench_b(self) -> torch.Tensor:
        """Joint reaction wrench applied from body parent to child body in parent body frame.

        Shape is (num_instances, num_bodies, 6). All body reaction wrenches are provided including the root body to the
        world of an articulation.

        For more information on joint wrenches, please check the`PhysX documentation`_ and the underlying
        `PhysX Tensor API`_.

        .. _`PhysX documentation`: https://nvidia-omniverse.github.io/PhysX/physx/5.5.1/docs/Articulations.html#link-incoming-joint-force
        .. _`PhysX Tensor API`: https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physics.tensors/docs/api/python.html#omni.physics.tensors.impl.api.ArticulationView.get_link_incoming_joint_force
        """

        if self._body_incoming_joint_wrench_b.timestamp < self._sim_timestamp:
            self._body_incoming_joint_wrench_b.data = self._root_physx_view.get_link_incoming_joint_force()
            self._body_incoming_joint_wrench_b.time_stamp = self._sim_timestamp
        return self._body_incoming_joint_wrench_b.data

    ##
    # Joint state properties.
    ##

    @property
    def joint_pos(self):
        """Joint positions of all joints. Shape is (num_instances, num_joints)."""
        if self._joint_pos.timestamp < self._sim_timestamp:
            self._refresh_joint_kinematics()
        return self._joint_pos.data

    @property
    def joint_vel(self):
        """Joint velocities of all joints. Shape is (num_instances, num_joints)."""
        if self._joint_vel.timestamp < self._sim_timestamp:
            self._refresh_joint_kinematics()
        return self._joint_vel.data

    def _refresh_joint_kinematics(self) -> None:
        """Read DOF state from PhysX once; keep float64 cache for CRI hot path."""
        q = self._root_physx_view.get_dof_positions()
        qd = self._root_physx_view.get_dof_velocities()
        self._joint_pos.data = q
        self._joint_vel.data = qd
        self._joint_pos.timestamp = self._sim_timestamp
        self._joint_vel.timestamp = self._sim_timestamp
        # PhysX DOF 텐서와 storage 공유(alias)하면 GPU CRI 계산 중 in-place 갱신으로 0/깨진 값이 난다.
        if self._cri_q_f64 is None or self._cri_q_f64.shape != q.shape:
            self._cri_q_f64 = torch.empty(q.shape, device=q.device, dtype=torch.float64)
        self._cri_q_f64.copy_(q)
        if self._cri_qd_f64 is None or self._cri_qd_f64.shape != qd.shape:
            self._cri_qd_f64 = torch.empty(qd.shape, device=qd.device, dtype=torch.float64)
        self._cri_qd_f64.copy_(qd)

    @staticmethod
    def _cri_dll_qd(qd: torch.Tensor) -> torch.Tensor:
        """Joint velocity handed to the CRI DLL.

        Each element keeps its sign. Absolute values below 1e-10 become 1e-10.
        The tensor that drives the robot is left unchanged.
        """
        floor = qd.new_tensor(1.0e-10)
        return torch.where(qd.abs() < floor, torch.copysign(floor, qd), qd)

    def _cri_input_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._joint_pos.timestamp < self._sim_timestamp:
            self._refresh_joint_kinematics()
        if self._cri_q_f64 is None or self._cri_qd_f64 is None:
            raise RuntimeError("CRI input buffers are not initialized")
        return self._cri_q_f64, self._cri_qd_f64

    def _sync_cri_inputs_from_joint_buffers(self) -> None:
        """Copy current joint buffers into float64 CRI inputs after an in-place joint write."""
        q = self._joint_pos.data
        qd = self._joint_vel.data
        if q is None or qd is None:
            return
        if self._cri_q_f64 is None or self._cri_q_f64.shape != q.shape:
            self._cri_q_f64 = torch.empty(q.shape, device=q.device, dtype=torch.float64)
        self._cri_q_f64.copy_(q)
        if self._cri_qd_f64 is None or self._cri_qd_f64.shape != qd.shape:
            self._cri_qd_f64 = torch.empty(qd.shape, device=qd.device, dtype=torch.float64)
        self._cri_qd_f64.copy_(qd)

    @property
    def joint_acc(self):
        """Joint acceleration of all joints. Shape is (num_instances, num_joints)."""
        if self._joint_acc.timestamp < self._sim_timestamp:
            # note: we use finite differencing to compute acceleration
            time_elapsed = self._sim_timestamp - self._joint_acc.timestamp
            self._joint_acc.data = (self.joint_vel - self._previous_joint_vel) / time_elapsed
            self._joint_acc.timestamp = self._sim_timestamp
            # update the previous joint velocity
            self._previous_joint_vel[:] = self.joint_vel
        return self._joint_acc.data

    ##
    # Derived Properties.
    ##

    @property
    def projected_gravity_b(self):
        """Projection of the gravity direction on base frame. Shape is (num_instances, 3)."""
        return math_utils.quat_apply_inverse(self.root_link_quat_w, self.GRAVITY_VEC_W)

    @property
    def heading_w(self):
        """Yaw heading of the base frame (in radians). Shape is (num_instances,).

        Note:
            This quantity is computed by assuming that the forward-direction of the base
            frame is along x-direction, i.e. :math:`(1, 0, 0)`.
        """
        forward_w = math_utils.quat_apply(self.root_link_quat_w, self.FORWARD_VEC_B)
        return torch.atan2(forward_w[:, 1], forward_w[:, 0])

    @property
    def root_link_lin_vel_b(self) -> torch.Tensor:
        """Root link linear velocity in base frame. Shape is (num_instances, 3).

        This quantity is the linear velocity of the articulation root's actor frame with respect to the
        its actor frame.
        """
        return math_utils.quat_apply_inverse(self.root_link_quat_w, self.root_link_lin_vel_w)

    @property
    def root_link_ang_vel_b(self) -> torch.Tensor:
        """Root link angular velocity in base world frame. Shape is (num_instances, 3).

        This quantity is the angular velocity of the articulation root's actor frame with respect to the
        its actor frame.
        """
        return math_utils.quat_apply_inverse(self.root_link_quat_w, self.root_link_ang_vel_w)

    @property
    def root_com_lin_vel_b(self) -> torch.Tensor:
        """Root center of mass linear velocity in base frame. Shape is (num_instances, 3).

        This quantity is the linear velocity of the articulation root's center of mass frame with respect to the
        its actor frame.
        """
        return math_utils.quat_apply_inverse(self.root_link_quat_w, self.root_com_lin_vel_w)

    @property
    def root_com_ang_vel_b(self) -> torch.Tensor:
        """Root center of mass angular velocity in base world frame. Shape is (num_instances, 3).

        This quantity is the angular velocity of the articulation root's center of mass frame with respect to the
        its actor frame.
        """
        return math_utils.quat_apply_inverse(self.root_link_quat_w, self.root_com_ang_vel_w)

    ##
    # Sliced properties.
    ##

    @property
    def root_link_pos_w(self) -> torch.Tensor:
        """Root link position in simulation world frame. Shape is (num_instances, 3).

        This quantity is the position of the actor frame of the root rigid body relative to the world.
        """
        return self.root_link_pose_w[:, :3]

    @property
    def root_link_quat_w(self) -> torch.Tensor:
        """Root link orientation (w, x, y, z) in simulation world frame. Shape is (num_instances, 4).

        This quantity is the orientation of the actor frame of the root rigid body.
        """
        return self.root_link_pose_w[:, 3:7]

    @property
    def root_link_lin_vel_w(self) -> torch.Tensor:
        """Root linear velocity in simulation world frame. Shape is (num_instances, 3).

        This quantity is the linear velocity of the root rigid body's actor frame relative to the world.
        """
        return self.root_link_vel_w[:, :3]

    @property
    def root_link_ang_vel_w(self) -> torch.Tensor:
        """Root link angular velocity in simulation world frame. Shape is (num_instances, 3).

        This quantity is the angular velocity of the actor frame of the root rigid body relative to the world.
        """
        return self.root_link_vel_w[:, 3:6]

    @property
    def root_com_pos_w(self) -> torch.Tensor:
        """Root center of mass position in simulation world frame. Shape is (num_instances, 3).

        This quantity is the position of the actor frame of the root rigid body relative to the world.
        """
        return self.root_com_pose_w[:, :3]

    @property
    def root_com_quat_w(self) -> torch.Tensor:
        """Root center of mass orientation (w, x, y, z) in simulation world frame. Shape is (num_instances, 4).

        This quantity is the orientation of the actor frame of the root rigid body relative to the world.
        """
        return self.root_com_pose_w[:, 3:7]

    @property
    def root_com_lin_vel_w(self) -> torch.Tensor:
        """Root center of mass linear velocity in simulation world frame. Shape is (num_instances, 3).

        This quantity is the linear velocity of the root rigid body's center of mass frame relative to the world.
        """
        return self.root_com_vel_w[:, :3]

    @property
    def root_com_ang_vel_w(self) -> torch.Tensor:
        """Root center of mass angular velocity in simulation world frame. Shape is (num_instances, 3).

        This quantity is the angular velocity of the root rigid body's center of mass frame relative to the world.
        """
        return self.root_com_vel_w[:, 3:6]

    @property
    def body_link_pos_w(self) -> torch.Tensor:
        """Positions of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the position of the articulation bodies' actor frame relative to the world.
        """
        return self.body_link_pose_w[..., :3]

    @property
    def body_link_quat_w(self) -> torch.Tensor:
        """Orientation (w, x, y, z) of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 4).

        This quantity is the orientation of the articulation bodies' actor frame relative to the world.
        """
        return self.body_link_pose_w[..., 3:7]

    @property
    def body_link_lin_vel_w(self) -> torch.Tensor:
        """Linear velocity of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the linear velocity of the articulation bodies' center of mass frame relative to the world.
        """
        return self.body_link_vel_w[..., :3]

    @property
    def body_link_ang_vel_w(self) -> torch.Tensor:
        """Angular velocity of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the angular velocity of the articulation bodies' center of mass frame relative to the world.
        """
        return self.body_link_vel_w[..., 3:6]

    @property
    def body_com_pos_w(self) -> torch.Tensor:
        """Positions of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the position of the articulation bodies' actor frame.
        """
        return self.body_com_pose_w[..., :3]

    @property
    def body_com_quat_w(self) -> torch.Tensor:
        """Orientation (w, x, y, z) of the principle axis of inertia of all bodies in simulation world frame.
        Shape is (num_instances, num_bodies, 4).

        This quantity is the orientation of the articulation bodies' actor frame.
        """
        return self.body_com_pose_w[..., 3:7]

    @property
    def body_com_lin_vel_w(self) -> torch.Tensor:
        """Linear velocity of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the linear velocity of the articulation bodies' center of mass frame.
        """
        return self.body_com_vel_w[..., :3]

    @property
    def body_com_ang_vel_w(self) -> torch.Tensor:
        """Angular velocity of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the angular velocity of the articulation bodies' center of mass frame.
        """
        return self.body_com_vel_w[..., 3:6]

    @property
    def body_com_lin_acc_w(self) -> torch.Tensor:
        """Linear acceleration of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the linear acceleration of the articulation bodies' center of mass frame.
        """
        return self.body_com_acc_w[..., :3]

    @property
    def body_com_ang_acc_w(self) -> torch.Tensor:
        """Angular acceleration of all bodies in simulation world frame. Shape is (num_instances, num_bodies, 3).

        This quantity is the angular acceleration of the articulation bodies' center of mass frame.
        """
        return self.body_com_acc_w[..., 3:6]

    @property
    def body_com_pos_b(self) -> torch.Tensor:
        """Center of mass position of all of the bodies in their respective link frames.
        Shape is (num_instances, num_bodies, 3).

        This quantity is the center of mass location relative to its body'slink frame.
        """
        return self.body_com_pose_b[..., :3]

    @property
    def body_com_quat_b(self) -> torch.Tensor:
        """Orientation (w, x, y, z) of the principle axis of inertia of all of the bodies in their
        respective link frames. Shape is (num_instances, num_bodies, 4).

        This quantity is the orientation of the principles axes of inertia relative to its body's link frame.
        """
        return self.body_com_pose_b[..., 3:7]

    def _cri_motion_tensors_f64(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Contiguous float64 q/qd for pybind (updated with joint_pos/joint_vel refresh)."""
        return self._cri_input_tensors()

    def warmup_cri_solver_rounds(self, rounds: int | None = None) -> None:
        """Extra GPU warm-up after env reset (tail-spike mitigation)."""
        if self._cri_f_obs:
            return
        self._ensure_atmotion_warmup()
        if rounds is None:
            rounds = int(os.environ.get("SFD_ALLOC_WARMUP_ROUNDS", "15"))
        if rounds <= 0:
            return
        q_in, qd_in = self._cri_input_tensors()
        for _ in range(rounds):
            self.solver.RunSolver_CUDA_CRI_AtMotionState(q_in, self._cri_dll_qd(qd_in))
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        print(f"[CRI] warm-up complete: {rounds} rounds", flush=True)

    def _ensure_atmotion_warmup(self) -> None:
        """Warm AtMotionState only for non-CRI-F envs, on first use."""
        if self._cri_f_obs or self._cri_atmotion_warmed:
            return
        self._warmup_cri_solver()
        self._cri_atmotion_warmed = True

    def _warmup_cri_solver(self) -> None:
        """Allocator/TRT tail-spike mitigation for AtMotionState envs."""
        if self._cri_f_obs:
            return
        rounds = int(os.environ.get("SFD_ALLOC_WARMUP_ROUNDS", "15"))
        if rounds <= 0:
            return
        q = self._root_physx_view.get_dof_positions()
        qd = self._root_physx_view.get_dof_velocities()
        if q.dtype != torch.float64 or not q.is_contiguous():
            q = q.to(dtype=torch.float64).contiguous()
        if qd.dtype != torch.float64 or not qd.is_contiguous():
            qd = qd.to(dtype=torch.float64).contiguous()
        self._cri_q_f64 = q
        self._cri_qd_f64 = qd
        for _ in range(rounds):
            self.solver.RunSolver_CUDA_CRI_AtMotionState(q, self._cri_dll_qd(qd))
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        print(f"[CRI] init warm-up: {rounds} rounds (SFD_ALLOC_WARMUP_ROUNDS)", flush=True)
    
    def _invalidate_cri_cache(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Invalidate CRI after joint writes / env reset.

        If a CRI result already exists for the current ``_sim_timestamp`` (typical path:
        termination ``CRI_OVF`` then reset), only ``env_ids`` are marked dirty so the next
        access refreshes those rows at the post-reset ``(q, qd)`` while non-reset envs keep
        the pre-reset CRI. That matches a full re-solve on the mixed batch (independent robots)
        without a second 4096-wide solve — and avoids the old bug where obs kept pre-reset CRI
        while ``qd`` was already 0.

        CRI-F: no solver on reset. Those rows become CRI=0, s=1 (spec t=0, qd≈0).
        The value the policy reads stays one step behind, so a reset shows 0
        on the observation that follows it.
        """
        self._clear_cri_obs_hold(env_ids)
        if self._cri_f_obs:
            self._reset_cri_filter_rows(env_ids)
            if self._CRI.data is not None:
                self._CRI.timestamp = self._sim_timestamp
            self._clear_cri_dirty()
            return
        has_fresh = self._CRI.data is not None and self._CRI.timestamp >= self._sim_timestamp
        if not has_fresh:
            self._CRI.timestamp = -1.0
            if self._cri_dirty is not None:
                self._cri_dirty.zero_()
            return

        n = self._root_physx_view.count
        if self._cri_dirty is None:
            self._cri_dirty = torch.zeros(n, device=self.device, dtype=torch.bool)

        if env_ids is None or env_ids == slice(None):
            self._cri_dirty[:] = True
            return

        if isinstance(env_ids, slice):
            self._cri_dirty[env_ids] = True
            return

        ids = env_ids.reshape(-1).to(device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        self._cri_dirty[ids] = True

    def _clear_cri_dirty(self) -> None:
        if self._cri_dirty is not None:
            self._cri_dirty.zero_()

    def _store_cri_traj_snapshot(self, q_in: torch.Tensor, qd_in: torch.Tensor, cri_float: torch.Tensor) -> None:
        """Keep the first (q, qd, CRI) at this sim timestamp for trajectory CSV export."""
        if self._traj_cri_timestamp >= self._sim_timestamp:
            return
        if self._traj_q is None or self._traj_q.shape != q_in.shape:
            self._traj_q = q_in.detach().to(dtype=torch.float32).clone()
            self._traj_qd = qd_in.detach().to(dtype=torch.float32).clone()
            self._traj_cri = cri_float.detach().clone()
        else:
            self._traj_q.copy_(q_in.detach().to(dtype=torch.float32))
            self._traj_qd.copy_(qd_in.detach().to(dtype=torch.float32))
            self._traj_cri.copy_(cri_float.detach())
        self._traj_cri_timestamp = self._sim_timestamp

    def get_cri_trajectory_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (q, qd, CRI) from the first CRI eval at the current physics step.

        Env reset may rewrite joint buffers after termination/reward CRI is computed. Trajectory
        export must use this snapshot so CSV rows stay consistent with the CRI that triggered
        OVF / logging, not the post-reset ``qd=0`` state.

        Hot-path CRI skips the snapshot unless ``SFD_CRI_TRAJ_SNAPSHOT=1``; this getter forces
        a snapshot so CSV export still works.
        """
        if self._traj_cri_timestamp < self._sim_timestamp or self._traj_cri is None:
            _ = self.CRI
            if self._traj_cri_timestamp < self._sim_timestamp or self._traj_cri is None:
                q_in, qd_in = self._cri_input_tensors()
                self._store_cri_traj_snapshot(q_in, qd_in, self._CRI_float.data)
        assert self._traj_q is not None and self._traj_qd is not None and self._traj_cri is not None
        return self._traj_q, self._traj_qd, self._traj_cri

    def _ensure_cri_cuda_events(self) -> None:
        if self._cri_cuda_start_evt is None:
            self._cri_cuda_start_evt = torch.cuda.Event(enable_timing=True)
            self._cri_cuda_end_evt = torch.cuda.Event(enable_timing=True)

    def _record_cri_inference_time(self, elapsed_s: float) -> None:
        self._cri_inference_time_s = elapsed_s
        self._cri_inference_count += 1
        self._cri_inference_time_total_s += elapsed_s
        self._cri_inference_time_min_s = min(self._cri_inference_time_min_s, elapsed_s)
        self._cri_inference_time_max_s = max(self._cri_inference_time_max_s, elapsed_s)
        self._cri_inference_samples_s.append(elapsed_s)
        # Print once per PPO collect (default 24 env steps) when SFD_CRI_TIMING=1.
        period = int(os.environ.get("SFD_CRI_TIMING_PRINT_EVERY", "24"))
        if period > 0 and self._cri_inference_count % period == 0:
            n = min(period, len(self._cri_inference_samples_s))
            window = self._cri_inference_samples_s[-n:]
            mean_ms = (sum(window) / n) * 1000.0
            last_ms = elapsed_s * 1000.0
            est_collect_s = mean_ms * 24.0 / 1000.0
            print(
                f"[CRI timing] n={self._cri_inference_count} "
                f"batch={self._cri_last_batch_rows} "
                f"last={last_ms:.2f}ms mean_last{n}={mean_ms:.2f}ms "
                f"est_24calls={est_collect_s:.3f}s "
                f"paths(full={self._cri_path_full} dirty_full={self._cri_path_dirty_full} "
                f"dirty_ident_solve={self._cri_path_dirty_identical_solve} "
                f"dirty_cache={self._cri_path_dirty_cache} dirty_skip={self._cri_path_dirty_skip})",
                flush=True,
            )

    def _store_cri_output_buffers(self, cri_gpu: torch.Tensor | None) -> None:
        """Write solver output into preallocated CRI / float caches (no alloc on steady path)."""
        if cri_gpu is not None:
            points = int(cri_gpu.shape[-1]) if cri_gpu.ndim > 1 else 1
            if points > 1:
                self._cri_point_count = points
            if self._CRI.data is None or self._CRI.data.shape != cri_gpu.shape:
                self._CRI.data = torch.empty_like(cri_gpu)
            self._CRI.data.copy_(cri_gpu)
        else:
            self._CRI.data = cri_gpu
        if self._CRI.data is None:
            return
        if self._CRI_float.data is None or self._CRI_float.data.shape != self._CRI.data.shape:
            self._CRI_float.data = torch.clamp(self._CRI.data.float(), min=0.0, max=2.0)
        else:
            self._CRI_float.data.copy_(self._CRI.data)
            self._CRI_float.data.clamp_(min=0.0, max=2.0)

    def _cri_once_per_step_enabled(self) -> bool:
        return os.environ.get("SFD_CRI_ONCE_PER_STEP", "1") == "1"

    def _invoke_cri_solver(self, q_in: torch.Tensor, qd_in: torch.Tensor) -> torch.Tensor | None:
        """Run CRI solver (+ optional timing / sync). Returns GPU CRI or None.

        When ``SFD_CRI_ONCE_PER_STEP=1`` (default), a second full-batch call at the same
        ``_sim_timestamp`` returns the cached tensor instead of invoking the DLL again.

        AtMotionState path only. CRI-F (``Isaac-Reach-UR10-CRI-F-v0``) must not call this.
        """
        if self._cri_f_obs:
            return self._CRI.data
        self._ensure_atmotion_warmup()
        n = self._root_physx_view.count
        if (
            self._cri_once_per_step_enabled()
            and self._cri_solved_timestamp == self._sim_timestamp
            and self._CRI.data is not None
            and q_in.shape[0] == n
        ):
            self._cri_path_dirty_skip += 1
            self._cri_last_batch_rows = 0
            return self._CRI.data

        self._cri_last_batch_rows = int(q_in.shape[0])
        track_timing = os.environ.get("SFD_CRI_TIMING", "0") == "1"
        use_cuda = self.device.startswith("cuda")
        if track_timing and use_cuda and os.environ.get("SFD_CRI_TIMING_EVENTS", "0") == "1":
            self._ensure_cri_cuda_events()
            assert self._cri_cuda_start_evt is not None and self._cri_cuda_end_evt is not None
            self._cri_cuda_start_evt.record()
            cri_gpu = self.solver.RunSolver_CUDA_CRI_AtMotionState(q_in, self._cri_dll_qd(qd_in))
            self._cri_cuda_end_evt.record()
            self._cri_cuda_end_evt.synchronize()
            self._record_cri_inference_time(self._cri_cuda_start_evt.elapsed_time(self._cri_cuda_end_evt) * 1e-3)
            if cri_gpu is not None and q_in.shape[0] == n:
                self._cri_solved_timestamp = self._sim_timestamp
            return cri_gpu
        wall0 = time.perf_counter() if track_timing else 0.0
        cri_gpu = self.solver.RunSolver_CUDA_CRI_AtMotionState(q_in, self._cri_dll_qd(qd_in))
        if use_cuda:
            torch.cuda.synchronize()
        if track_timing:
            self._record_cri_inference_time(time.perf_counter() - wall0)
        if cri_gpu is not None and q_in.shape[0] == n:
            self._cri_solved_timestamp = self._sim_timestamp
        return cri_gpu

    def _index_copy_cri_rows(self, env_ids: torch.Tensor, cri_rows: torch.Tensor) -> None:
        """Scatter solved CRI rows into the full-env cache (raw + clamped float)."""
        assert self._CRI.data is not None
        self._CRI.data.index_copy_(0, env_ids, cri_rows)
        cri_f = torch.clamp(cri_rows.float(), min=0.0, max=2.0)
        if self._CRI_float.data is None or self._CRI_float.data.shape != self._CRI.data.shape:
            self._CRI_float.data = torch.clamp(self._CRI.data.float(), min=0.0, max=2.0)
        else:
            self._CRI_float.data.index_copy_(0, env_ids, cri_f)

    def _cri_pose_cache_key(self, q_row: torch.Tensor, qd_row: torch.Tensor) -> tuple:
        """Stable CPU key for a single-robot (q, qd) pose (micro-rad / micro-rad/s)."""
        q_i = torch.round(q_row.detach().reshape(-1).float() * 1e6).to(dtype=torch.int64).cpu().tolist()
        qd_i = torch.round(qd_row.detach().reshape(-1).float() * 1e6).to(dtype=torch.int64).cpu().tolist()
        return (tuple(q_i), tuple(qd_i))

    def _cri_row_from_full_n_batch(self, q_row: torch.Tensor, qd_row: torch.Tensor) -> torch.Tensor | None:
        """Return one CRI row solved at full env count (TRT batch = num_envs), with caching.

        TensorRT paths are batch-size sensitive: a batch=1 solve is not bit-identical to the
        corresponding row of a batch=num_envs solve. Cache entries are always produced with
        a full-N solve so post-reset obs match the previous double-full-solve semantics.
        """
        key = self._cri_pose_cache_key(q_row, qd_row)
        cached = self._cri_nbatch_row_cache.get(key)
        if cached is not None:
            self._cri_last_batch_rows = 0  # cache hit: no solver
            self._cri_path_dirty_cache += 1
            return cached

        n = self._root_physx_view.count
        q_fill = q_row.reshape(1, -1).expand(n, -1).contiguous()
        qd_fill = qd_row.reshape(1, -1).expand(n, -1).contiguous()
        cri_full = self._invoke_cri_solver(q_fill, qd_fill)
        if cri_full is None:
            return None
        self._cri_path_dirty_identical_solve += 1
        row = cri_full[0].detach().clone()
        self._cri_nbatch_row_cache[key] = row
        return row

    def _refresh_dirty_cri_rows(self) -> None:
        """Recompute CRI only for envs marked dirty after a mid-step joint write / reset.

        Default (``SFD_CRI_ONCE_PER_STEP=1``): no second DLL at this physics timestamp.
        :meth:`_apply_cri_zero_vel_filter` then forces CRI=0 where ``qd≈0`` (post-reset).
        Set ``SFD_CRI_ONCE_PER_STEP=0`` to restore identical-home cache / mixed-batch re-solve.
        """
        assert self._cri_dirty is not None and self._CRI.data is not None
        ids = self._cri_dirty.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return
        # Training default: never a second DLL at this physics timestamp. Reset rows keep the
        # pre-reset cache; :meth:`_apply_cri_zero_vel_filter` then forces CRI=0 where ``qd≈0``.
        # This also covers the 1-env / identical-home path, which used to do a full-N solve.
        if self._cri_once_per_step_enabled():
            self._cri_path_dirty_skip += 1
            self._clear_cri_dirty()
            return

        q_in, qd_in = self._cri_input_tensors()
        q_d = q_in.index_select(0, ids)
        qd_d = qd_in.index_select(0, ids)
        # Single-env / identical home reset: free (or one-time) full-N cached row, no mixed re-solve.
        if ids.numel() >= 1 and torch.allclose(q_d, q_d[0:1]) and torch.allclose(qd_d, qd_d[0:1]):
            row = self._cri_row_from_full_n_batch(q_d[0], qd_d[0])
            if row is None:
                self._CRI.timestamp = -1.0
                self._clear_cri_dirty()
                return
            cri_rows = row.unsqueeze(0).expand(ids.numel(), -1).contiguous()
            self._index_copy_cri_rows(ids, cri_rows)
            self._clear_cri_dirty()
            return

        # Legacy: match post-reset obs with a second full-batch solve.
        self._cri_path_dirty_full += 1
        cri_gpu = self._invoke_cri_solver(q_in, qd_in)
        if cri_gpu is None:
            self._CRI.timestamp = -1.0
            self._clear_cri_dirty()
            return
        self._store_cri_output_buffers(cri_gpu)
        self._clear_cri_dirty()

    def _recompute_cri_full(self) -> None:
        """Full-batch CRI for a new physics timestamp."""
        self._cri_path_full += 1
        q_in, qd_in = self._cri_input_tensors()
        cri_gpu = self._invoke_cri_solver(q_in, qd_in)
        self._store_cri_output_buffers(cri_gpu)
        if os.environ.get("SFD_CRI_TRAJ_SNAPSHOT", "0") == "1":
            self._store_cri_traj_snapshot(q_in, qd_in, self._CRI_float.data)
        self._CRI.timestamp = self._sim_timestamp
        self._clear_cri_dirty()

    def run_cri_at_motion_state_hot(self, *, record_timing: bool = False) -> torch.Tensor:
        """Native-like CRI call: solver + one ``cuda.synchronize`` (SFD_CoreService_Test hot-loop).

        Skips CUDA Event sandwich used by :attr:`CRI` when ``SFD_CRI_TIMING=1``. Always
        recomputes (ignores cache) so callers can pair with :meth:`_invalidate_cri_cache`
        for discard-flush patterns. Not used by CRI-F.
        """
        if self._cri_f_obs:
            if self._CRI_float.data is None:
                n = self._root_physx_view.count
                self._CRI_float.data = torch.zeros(n, 1, device=self.device)
            return self._CRI_float.data
        q_in, qd_in = self._cri_input_tensors()
        wall0 = time.perf_counter() if record_timing else 0.0
        cri_gpu = self.solver.RunSolver_CUDA_CRI_AtMotionState(q_in, self._cri_dll_qd(qd_in))
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        if record_timing:
            self._record_cri_inference_time(time.perf_counter() - wall0)
        self._store_cri_output_buffers(cri_gpu)
        if os.environ.get("SFD_CRI_TRAJ_SNAPSHOT", "0") == "1":
            self._store_cri_traj_snapshot(q_in, qd_in, self._CRI_float.data)
        self._CRI.timestamp = self._sim_timestamp
        self._clear_cri_dirty()
        return self._CRI_float.data

    def invalidate_cri_cache(self) -> None:
        """Public full-cache wipe for :meth:`_invalidate_cri_cache` (bench discard-flush)."""
        self._CRI.timestamp = -1.0
        self._clear_cri_dirty()

    def enable_cri_filter_mode(
        self,
        cri_limit: float = 0.96,
        filter_enabled: bool = True,
        cbf_alpha: float = 0.02,
        direction_gain: float = 0.9,
        speed_enabled: bool = False,
        strong_cri: float = 0.92,
        strong_target: float = 0.0095,
    ) -> None:
        """Prepare CRI-F: one ``run_cri_filter`` per tick, then send its ``qd_cmd``.

        ``cri_limit`` is where ``h(u)`` is zero: ``h = limit - F/F_iso``.
        Every control tick solves the level QP. Joint velocity is the input.
        Force and pressure rows each keep ``h(u^k) + g·(u - u^k) >= 0``.
        Rewards, rollback, and the CRI observation read the DLL output of that
        command. A command the filter changed is stored at the limit. With the
        filter off they read the raw forward.

        Existing AtMotionState envs must not call this.
        Reset / first obs: CRI=0, ``qd_cmd=0``, no solver.
        Time-scale ``s`` is not applied on the Isaac side.
        """
        if not hasattr(self.solver, "run_cri_filter"):
            raise RuntimeError(
                "sfd_coreservice.CoreService.run_cri_filter is missing. "
                "Deploy a CoreService build that exports the CRI filter API."
            )
        self._cri_f_obs = True
        self._cri_filter_mode = True
        self._cri_filter_limit = float(cri_limit) if cri_limit > 0.0 else 0.96
        self._cri_filter_cbf_alpha = float(cbf_alpha) if cbf_alpha > 0.0 else 0.02
        self._cri_filter_direction_gain = float(direction_gain)
        self._cri_filter_speed_enabled = bool(speed_enabled)
        self._cri_filter_strong_cri = float(strong_cri)
        self._cri_filter_strong_target = float(strong_target)
        n = self._root_physx_view.count
        j = int(self._root_physx_view.shared_metatype.dof_count)
        if self._cri_filter_qd_cmd is None:
            self._cri_filter_delta = torch.zeros(n, device=self.device, dtype=torch.float32)
            self._cri_filter_cri_out = torch.zeros(n, 1, device=self.device, dtype=torch.float32)
            self._cri_filter_qd_cmd = torch.zeros(n, j, device=self.device, dtype=torch.float32)
            self._cri_filter_qd_rl = torch.zeros(n, j, device=self.device, dtype=torch.float32)
        else:
            if self._cri_filter_delta is None:
                self._cri_filter_delta = torch.zeros(n, device=self.device, dtype=torch.float32)
            if self._cri_filter_cri_out is None:
                self._cri_filter_cri_out = torch.zeros(n, 1, device=self.device, dtype=torch.float32)
        from isaaclab.assets.articulation.cri_realtime_monitor import configure_cri_filter

        cfg = configure_cri_filter(
            self.solver,
            cri_limit=self._cri_filter_limit,
            alpha=self._cri_filter_cbf_alpha,
            enabled=filter_enabled,
        )
        self._cri_filter_limit = float(cfg["cri_limit"])
        self._cri_filter_cbf_alpha = float(cfg["cbf_alpha"])
        self._cri_filter_approach_limit = float(cfg["approach_limit"])
        self.set_cri_filter_enabled(bool(cfg["enabled"]))
        self._warmup_cri_filter_solver()
        self._reset_cri_filter_rows(None)
        if self._CRI.data is not None:
            self._CRI.timestamp = self._sim_timestamp
        self._cri_f_runtime_ready = True
        self._cri_f_control_steps = 0
        self._cri_f_runtime_solves = 0
        self._cri_f_last_solve_timestamp = -1.0
        print(
            f"[CRI] CBF-F (enabled={self._cri_filter_enabled}, limit={self._cri_filter_limit:g}, "
            f"alpha={self._cri_filter_cbf_alpha:g}, approach={self._cri_filter_approach_limit:g}): "
            f"one run_cri_filter per step; level QP h + g·(u-u^k) >= 0, first obs=0",
            flush=True,
        )

    def _ensure_cri_obs_buffers(self) -> None:
        """Allocate zero CRI cache for t=0. Never calls the solver."""
        if self._CRI_float.data is not None:
            return
        n = self._root_physx_view.count
        zeros = torch.zeros(n, 1, device=self.device, dtype=torch.float32)
        self._CRI_float.data = zeros
        self._CRI.data = zeros.to(dtype=torch.float64)

    def set_cri_filter_enabled(self, enabled: bool) -> None:
        """Toggle CBF command filter. CRI is still computed with ``run_cri_filter``."""
        self._cri_filter_enabled = bool(enabled)
        if hasattr(self.solver, "set_cri_filter_enabled"):
            self.solver.set_cri_filter_enabled(self._cri_filter_enabled)

    def _warmup_cri_filter_solver(self) -> None:
        """Warm the filter solver so the first training tick is not a cold TRT build."""
        rounds = int(os.environ.get("SFD_ALLOC_WARMUP_ROUNDS", "15"))
        if rounds <= 0:
            return
        q_in, qd_in = self._cri_input_tensors()
        last = None
        for _ in range(rounds):
            last = self.solver.run_cri_filter(q_in, self._cri_dll_qd(qd_in))
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        if last is not None and last.get("cri_pre") is not None:
            self._store_cri_output_buffers(last["cri_pre"])
        print(f"[CRI] filter warm-up: {rounds} rounds", flush=True)

    def _reset_cri_filter_rows(self, env_ids: torch.Tensor | slice | None) -> None:
        """Spec t=0: no solver, CRI=0, delta=0, qd_cmd=0."""
        if self._cri_filter_qd_cmd is None or self._cri_filter_qd_rl is None:
            return
        self._ensure_cri_obs_buffers()
        if env_ids is None or env_ids == slice(None):
            if self._cri_filter_delta is not None:
                self._cri_filter_delta.zero_()
            if self._cri_filter_cri_out is not None:
                self._cri_filter_cri_out.zero_()
            if self._cri_filter_raw is not None:
                self._cri_filter_raw.zero_()
            self._cri_filter_qd_cmd.zero_()
            self._cri_filter_qd_rl.zero_()
            if self._CRI.data is not None:
                self._CRI.data.zero_()
            if self._CRI_float.data is not None:
                self._CRI_float.data.zero_()
            return
        if isinstance(env_ids, slice):
            if self._cri_filter_delta is not None:
                self._cri_filter_delta[env_ids] = 0.0
            if self._cri_filter_cri_out is not None:
                self._cri_filter_cri_out[env_ids] = 0.0
            if self._cri_filter_raw is not None:
                self._cri_filter_raw[env_ids] = 0.0
            self._cri_filter_qd_cmd[env_ids] = 0.0
            self._cri_filter_qd_rl[env_ids] = 0.0
            if self._CRI.data is not None:
                self._CRI.data[env_ids] = 0.0
            if self._CRI_float.data is not None:
                self._CRI_float.data[env_ids] = 0.0
            return
        ids = env_ids.reshape(-1).to(device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        if self._cri_filter_delta is not None:
            self._cri_filter_delta.index_fill_(0, ids, 0.0)
        if self._cri_filter_cri_out is not None:
            self._cri_filter_cri_out.index_fill_(0, ids, 0.0)
        if self._cri_filter_raw is not None:
            self._cri_filter_raw.index_fill_(0, ids, 0.0)
        self._cri_filter_qd_cmd.index_fill_(0, ids, 0.0)
        self._cri_filter_qd_rl.index_fill_(0, ids, 0.0)
        if self._CRI.data is not None:
            self._CRI.data.index_fill_(0, ids, 0.0)
        if self._CRI_float.data is not None:
            self._CRI_float.data.index_fill_(0, ids, 0.0)

    def _log_cri_filter_eval(self, cri_pre, judged, qd_rl, qd_cmd, enabled: bool, jac=None, dire=None, q_in=None) -> None:
        """One line per step, plus one line per env whose sent CRI rose."""
        raw_pts = cri_pre.reshape(cri_pre.shape[0], -1)
        sent_pts = judged.reshape(judged.shape[0], -1)
        raw = raw_pts.amax(dim=-1)
        sent = sent_pts.amax(dim=-1)
        qd_rl_r = qd_rl.reshape(qd_rl.shape[0], -1)
        qd_cmd_r = qd_cmd.reshape(qd_cmd.shape[0], -1)
        spd_rl = torch.linalg.norm(qd_rl_r, dim=-1)
        spd_cmd = torch.linalg.norm(qd_cmd_r, dim=-1)
        limit = 0.96
        n = int(raw.shape[0])
        step = int(getattr(self, "_cri_eval_steps", 0)) + 1
        self._cri_eval_steps = step
        delta = torch.linalg.norm(qd_cmd_r - qd_rl_r, dim=-1)
        self._cri_eval_raw_peak = raw.detach()
        self._cri_eval_sent_peak = sent.detach()
        self._cri_eval_spd_rl = spd_rl.detach()
        self._cri_eval_spd_cmd = spd_cmd.detach()
        print(
            "[CRI-EVAL]"
            f" step={step}"
            f" enabled={int(bool(enabled))}"
            f" n={n}"
            f" raw_max={float(raw.max()):.4f}"
            f" sent_max={float(sent.max()):.4f}"
            f" raw_ge96={float((raw >= limit).float().mean()):.3f}"
            f" sent_ge96={float((sent >= limit).float().mean()):.3f}"
            f" delta_mean={float(delta.mean()):.4f}",
            flush=True,
        )
        raised = torch.nonzero(sent > raw + 0.02, as_tuple=False).flatten()
        points = min(int(raw_pts.shape[-1]), int(sent_pts.shape[-1]))
        for i in raised.tolist():
            raw_i = raw_pts[i, :points]
            sent_i = sent_pts[i, :points]
            grown = int((sent_i - raw_i).argmax())
            joint_up = qd_cmd_r[i].abs() - qd_rl_r[i].abs()
            motion = ""
            if isinstance(jac, torch.Tensor) and jac.ndim == 4 and isinstance(dire, torch.Tensor):
                joints = min(int(qd_rl_r.shape[-1]), int(jac.shape[-1]))
                n_pt = min(points, int(jac.shape[1]), int(dire.shape[1]), int(raw_i.shape[0]))
                row = min(i, int(jac.shape[0]) - 1)
                J = jac[row, :n_pt, :3, :joints].float()
                v0 = torch.matmul(J, qd_rl_r[i, :joints].float().unsqueeze(-1)).squeeze(-1)
                v1 = torch.matmul(J, qd_cmd_r[i, :joints].float().unsqueeze(-1)).squeeze(-1)
                pk = int(raw_i[:n_pt].argmax())
                n0 = float(v0[pk].norm())
                n1 = float(v1[pk].norm())
                cos = float((v0[pk] * v1[pk]).sum() / max(n0 * n1, 1.0e-8))
                hot = torch.nonzero(raw_i[:n_pt] >= 0.92, as_tuple=False).flatten().tolist()
                raw_s = ",".join(f"{float(x):.3f}" for x in raw_i[:n_pt])
                sent_s = ",".join(f"{float(x):.3f}" for x in sent_i[:n_pt])
                motion = (
                    f" hot={hot}"
                    f" v_rl={n0:.4f}"
                    f" v_cmd={n1:.4f}"
                    f" cos={cos:.3f}"
                    f" raw_pts={raw_s}"
                    f" sent_pts={sent_s}"
                )
                if n1 < 1.0e-3 and q_in is not None:
                    q_row = q_in.reshape(q_in.shape[0], -1)[i, :joints].detach().float()
                    qd_row = qd_cmd_r[i, :joints].detach().float()
                    qd_dll = self._cri_dll_qd(qd_row)
                    v_dll = torch.matmul(J, qd_dll.unsqueeze(-1)).squeeze(-1)
                    names = list(getattr(self, "joint_names", []) or [])
                    name = lambda j: names[j] if j < len(names) else str(j)
                    live = [
                        f"{name(j)}:{float(qd_dll[j]):.4f}"
                        for j in range(joints)
                        if float(qd_row[j].abs()) >= 1.0e-8
                    ]
                    floor = [name(j) for j in range(joints) if float(qd_row[j].abs()) < 1.0e-8]
                    pt_j = []
                    for j in range(joints):
                        contrib = float((J[pk, :, j] * qd_dll[j]).norm())
                        pt_j.append(f"{name(j)}:{contrib:.3e}")
                    q_s = ",".join(f"{float(x):.4f}" for x in q_row)
                    dll_s = ",".join(f"{float(x):.6g}" for x in qd_dll)
                    print(
                        "[CRI-DLL]"
                        f" step={step}"
                        f" env={i}"
                        f" pt={pk}"
                        f" q=[{q_s}]"
                        f" qd_dll=[{dll_s}]"
                        f" live=[{','.join(live)}]"
                        f" floor=[{','.join(floor)}]"
                        f" v_dll={float(v_dll[pk].norm()):.6e}"
                        f" pt_j=[{','.join(pt_j)}]",
                        flush=True,
                    )
            print(
                "[CRI-RAISE]"
                f" step={step}"
                f" env={i}"
                f" raw={float(raw[i]):.4f}"
                f" sent={float(sent[i]):.4f}"
                f" spd_rl={float(spd_rl[i]):.4f}"
                f" spd_cmd={float(spd_cmd[i]):.4f}"
                f" raw_pt={int(raw_i.argmax())}"
                f" sent_pt={int(sent_i.argmax())}"
                f" grown_pt={grown}"
                f" grown={float(raw_i[grown]):.4f}->{float(sent_i[grown]):.4f}"
                f" joint_up={float(joint_up.max()):.4f}"
                f"{motion}",
                flush=True,
            )

    def cbf_dt(self) -> float:
        """Control step the DLL certificate uses, in seconds.

        Matches ``NormalizeCbfDtSec``: ``SFD_CBF_DT`` when that variable is a
        positive number, otherwise 1/15 s.
        """
        raw = os.environ.get("SFD_CBF_DT", "")
        try:
            dt = float(raw) if raw else 0.0
        except ValueError:
            dt = 0.0
        if not (dt > 1.0e-6):
            dt = 1.0 / 15.0
        return dt

    def _pose_after_command(self, q_in: torch.Tensor, qd_cmd: torch.Tensor) -> torch.Tensor:
        """Pose after holding ``qd_cmd`` for one control step, starting from rest.

        Matches ``NormalizeCbfDtSec`` in the filter: ``SFD_CBF_DT`` or 1/15 s.
        """
        dt = self.cbf_dt()
        qd = qd_cmd if qd_cmd.dtype == q_in.dtype else qd_cmd.to(dtype=q_in.dtype)
        if qd.shape != q_in.shape:
            qd = qd.reshape_as(q_in)
        return q_in + qd * dt

    def _pose_after_acceleration(
        self, q_start: torch.Tensor, qd_start: torch.Tensor, qd_end: torch.Tensor
    ) -> torch.Tensor:
        """End pose of one torque step that realizes ``qd_end``.

        ``qd_end`` already includes ``qd_start``. PhysX integrates the updated
        velocity, so ``q_end = q_start + qd_end * dt``. ``dt`` is :meth:`cbf_dt`.
        """
        del qd_start
        dt = self.cbf_dt()
        qd1 = qd_end if qd_end.dtype == q_start.dtype else qd_end.to(dtype=q_start.dtype)
        if qd1.shape != q_start.shape:
            qd1 = qd1.reshape_as(q_start)
        return q_start + qd1 * dt

    def _pose_for_sent_command(self, q_in: torch.Tensor, qd_cmd: torch.Tensor) -> torch.Tensor:
        """Pose whose CRI the sent command certifies.

        A torque step uses the stored start state and integrates ``qd_cmd``.
        A velocity command keeps ``q_in + qd_cmd * dt``.
        """
        q_start = self._cri_accel_q_start
        qd_start = self._cri_accel_qd_start
        if (
            isinstance(q_start, torch.Tensor)
            and isinstance(qd_start, torch.Tensor)
            and q_start.shape == q_in.shape
            and qd_start.shape == q_in.shape
        ):
            return self._pose_after_acceleration(q_start, qd_start, qd_cmd)
        return self._pose_after_command(q_in, qd_cmd)

    def _remember_accel_start(self, q_start: torch.Tensor, qd_start: torch.Tensor, like: torch.Tensor) -> None:
        """Keep the start state used to rebuild an acceleration step after the QP."""
        q_s = q_start.detach()
        qd_s = qd_start.detach()
        if q_s.dtype != torch.float64:
            q_s = q_s.to(dtype=torch.float64)
        if qd_s.dtype != torch.float64:
            qd_s = qd_s.to(dtype=torch.float64)
        if q_s.shape != like.shape or qd_s.shape != like.shape:
            logger.warning(
                "acceleration start shape %s/%s does not match command %s; velocity pose stays",
                tuple(q_s.shape),
                tuple(qd_s.shape),
                tuple(like.shape),
            )
            self._cri_accel_q_start = None
            self._cri_accel_qd_start = None
            return
        if not q_s.is_contiguous():
            q_s = q_s.contiguous()
        if not qd_s.is_contiguous():
            qd_s = qd_s.contiguous()
        if self._cri_accel_q_start is None or self._cri_accel_q_start.shape != q_s.shape:
            self._cri_accel_q_start = q_s.clone()
        else:
            self._cri_accel_q_start.copy_(q_s)
        if self._cri_accel_qd_start is None or self._cri_accel_qd_start.shape != qd_s.shape:
            self._cri_accel_qd_start = qd_s.clone()
        else:
            self._cri_accel_qd_start.copy_(qd_s)

    def _splice_cri_rows(self, rows: torch.Tensor, cri: torch.Tensor) -> None:
        """Write ``cri`` into the stored certificate on ``rows`` only."""
        stored = self._CRI_float.data
        if not isinstance(stored, torch.Tensor) or not isinstance(cri, torch.Tensor):
            return
        n = int(rows.shape[0])
        if cri.shape[0] != n or stored.shape[0] != n:
            return
        src = cri.reshape(n, -1).to(dtype=stored.dtype).clamp(min=0.0, max=2.0)
        dst = stored.reshape(n, -1)
        if src.shape[-1] != dst.shape[-1]:
            return
        dst[rows] = src[rows]
        raw = self._CRI.data
        if isinstance(raw, torch.Tensor) and raw.shape[0] == n:
            raw_dst = raw.reshape(n, -1)
            if raw_dst.shape[-1] == src.shape[-1]:
                raw_dst[rows] = src[rows].to(dtype=raw_dst.dtype)

    def _replace_changed_accel_cri(self, qd_rl: torch.Tensor, qd_cmd: torch.Tensor) -> None:
        """Store ``AtMotionState(q_sent, qd_sent)`` on rows whose end velocity changed.

        The library forward of a shifted ``q_in`` matches the acceleration end
        state only at the velocity that entered the QP. This call is
        ``AtMotionState``, not another ``run_cri_filter``.
        """
        q_start = self._cri_accel_q_start
        qd_start = self._cri_accel_qd_start
        if not isinstance(q_start, torch.Tensor) or not isinstance(qd_start, torch.Tensor):
            return
        if qd_cmd.shape != qd_rl.shape:
            qd_cmd = qd_cmd.reshape_as(qd_rl)
        changed = ~torch.isclose(qd_cmd, qd_rl, rtol=1.0e-4, atol=1.0e-5).all(dim=-1)
        if not bool(changed.any()):
            return
        q_sent = self._pose_after_acceleration(q_start, qd_start, qd_cmd)
        predicted = self._forward_command_cri(q_sent, qd_cmd)
        if not isinstance(predicted, torch.Tensor):
            return
        self._splice_cri_rows(changed, predicted)

    def _bound_end_velocity(
        self,
        qd_start: torch.Tensor,
        qdd: torch.Tensor,
        dt: float,
        speed_limit: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """End velocity of ``qdd``, clipped to the joint speed box, and the qdd that remains."""
        qd_end = qd_start + qdd * dt
        if speed_limit is not None:
            limit = speed_limit.to(dtype=qd_end.dtype, device=qd_end.device)
            qd_end = qd_end.clamp(-limit, limit)
        qdd_used = (qd_end - qd_start) / dt
        return qd_end, qdd_used

    def _probe_acceleration_column(
        self,
        q_start: torch.Tensor,
        qd_start: torch.Tensor,
        qdd: torch.Tensor,
        column: int,
        eps: float,
        dt: float,
        speed_limit: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One joint step that the speed box does not erase. The last tensor is ``Δqdd``.

        A row already on the upper speed bound is probed in the other direction.
        """
        step = torch.zeros_like(qdd)
        step[:, column] = eps
        _, qdd_up = self._bound_end_velocity(qd_start, qdd + step, dt, speed_limit)
        moved = (qdd_up[:, column] - qdd[:, column]).abs() > abs(eps) * 1.0e-3
        sign = torch.where(moved, torch.ones_like(moved, dtype=qdd.dtype), -torch.ones_like(moved, dtype=qdd.dtype))
        step[:, column] = sign * eps
        qd_probe, qdd_probe = self._bound_end_velocity(qd_start, qdd + step, dt, speed_limit)
        q_probe = self._pose_after_acceleration(q_start, qd_start, qd_probe)
        return q_probe, qd_probe, qdd_probe[:, column] - qdd[:, column]

    def project_acceleration_cbf(
        self,
        q_start: torch.Tensor,
        qd_start: torch.Tensor,
        qdd: torch.Tensor,
        columns: torch.Tensor,
        speed_limit: torch.Tensor | None,
        limit: float,
    ) -> torch.Tensor:
        """CBF-QP in joint acceleration. Returns the sent end velocity.

        The barrier is ``0.96 - CRI`` at the torque-step end state
        ``q + qd_end * dt``.
        ``∂CRI/∂qdd`` is a forward difference of ``AtMotionState`` on each
        controlled joint. The step is the minimum-norm change of ``qdd``.
        A re-forward that is still over the limit is tried at half and quarter
        length. This does not call ``run_cri_filter``.
        """
        dt = float(self.cbf_dt())
        qdd = qdd.detach()
        if qdd.dtype != torch.float64:
            qdd = qdd.to(dtype=torch.float64)
        qd_end, qdd = self._bound_end_velocity(qd_start, qdd, dt, speed_limit)
        q_end = self._pose_after_acceleration(q_start, qd_start, qd_end)
        cri0 = self._forward_command_cri(q_end, qd_end)
        if not isinstance(cri0, torch.Tensor) or cri0.numel() == 0:
            if isinstance(self._cri_filter_qd_cmd, torch.Tensor):
                self._cri_filter_qd_cmd.copy_(qd_end.to(dtype=self._cri_filter_qd_cmd.dtype))
            return qd_end.to(dtype=torch.float32)
        cri_rows = cri0.reshape(qdd.shape[0], -1).float()
        peak = cri_rows.amax(dim=-1)
        if not bool((peak > float(limit)).any()):
            self._store_cri_output_buffers(cri0)
            if isinstance(self._cri_filter_qd_cmd, torch.Tensor):
                self._cri_filter_qd_cmd.copy_(qd_end.to(dtype=self._cri_filter_qd_cmd.dtype))
            return qd_end.to(dtype=torch.float32)

        eps = 1.0e-2 / dt
        jac = cri_rows.new_zeros(cri_rows.shape[0], cri_rows.shape[-1], qdd.shape[-1])
        cols = columns.detach().to(device=qdd.device, dtype=torch.long).reshape(-1)
        for column in cols.tolist():
            q_p, qd_p, d_qdd = self._probe_acceleration_column(
                q_start, qd_start, qdd, int(column), eps, dt, speed_limit
            )
            cri_p = self._forward_command_cri(q_p, qd_p)
            if not isinstance(cri_p, torch.Tensor):
                continue
            flat = cri_p.reshape(qdd.shape[0], -1).float()
            width = min(flat.shape[-1], jac.shape[1])
            denom = d_qdd.clamp(min=-1.0e6, max=1.0e6)
            denom = torch.where(denom.abs() < abs(eps) * 1.0e-3, torch.ones_like(denom), denom)
            jac[:, :width, int(column)] = (flat[:, :width] - cri_rows[:, :width]) / denom.unsqueeze(-1)

        delta = acceleration_cbf_delta(cri_rows, jac, float(limit))
        if cols.numel() == 0:
            delta.zero_()
        else:
            keep = torch.zeros(delta.shape[-1], dtype=torch.bool, device=delta.device)
            keep[cols] = True
            delta = delta * keep.to(dtype=delta.dtype)
        accepted = torch.zeros(qdd.shape[0], dtype=torch.bool, device=qdd.device)
        qdd_best = qdd
        qd_best = qd_end
        cri_best = cri_rows.clone()
        for scale in (1.0, 0.5, 0.25):
            pending = ~accepted
            if not bool(pending.any()):
                break
            qdd_try = torch.where(pending.unsqueeze(-1), qdd + delta * float(scale), qdd_best)
            qd_try, qdd_try = self._bound_end_velocity(qd_start, qdd_try, dt, speed_limit)
            q_try = self._pose_after_acceleration(q_start, qd_start, qd_try)
            cri_try = self._forward_command_cri(q_try, qd_try)
            if not isinstance(cri_try, torch.Tensor):
                break
            incoming = cri_try.reshape(qdd.shape[0], -1).float()
            under = incoming.amax(dim=-1) <= float(limit)
            take = pending & (under | (scale == 0.25))
            qdd_best = torch.where(take.unsqueeze(-1), qdd_try, qdd_best)
            qd_best = torch.where(take.unsqueeze(-1), qd_try, qd_best)
            width = min(cri_best.shape[-1], incoming.shape[-1])
            cri_best[take, :width] = incoming[take, :width]
            accepted = accepted | (pending & under)
            if scale == 0.25:
                accepted = accepted | pending
        if cri_best.numel() == cri0.numel() and cri_best.shape != cri0.shape:
            cri_best = cri_best.reshape_as(cri0)
        self._store_cri_output_buffers(cri_best)
        if isinstance(self._cri_filter_qd_cmd, torch.Tensor):
            self._cri_filter_qd_cmd.copy_(qd_best.to(dtype=self._cri_filter_qd_cmd.dtype))
        return qd_best.to(dtype=torch.float32)

    def _cbf_mass_bias(self, n: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint-block mass matrix and the Coriolis plus gravity compensation.

        Both tensors use ``like``'s device and dtype. The leading ``n`` degrees
        of freedom are the joints, matching the ITS inverse-dynamics measurement.
        """
        view = self._root_physx_view
        mass = view.get_generalized_mass_matrices().to(device=like.device, dtype=like.dtype)
        coriolis = view.get_coriolis_and_centrifugal_compensation_forces().to(device=like.device, dtype=like.dtype)
        gravity = view.get_gravity_compensation_forces().to(device=like.device, dtype=like.dtype)
        if mass.shape[-1] < n or coriolis.shape[-1] < n or gravity.shape[-1] < n:
            raise RuntimeError(
                f"inverse dynamics DOF {n} does not match mass {tuple(mass.shape)} "
                f"coriolis {tuple(coriolis.shape)} gravity {tuple(gravity.shape)}"
            )
        return mass[:, :n, :n], coriolis[:, :n] + gravity[:, :n]

    def _qdd_of_torque(
        self,
        tau: torch.Tensor,
        mass: torch.Tensor,
        bias: torch.Tensor,
        columns: torch.Tensor,
    ) -> torch.Tensor:
        """Joint acceleration of a torque on ``columns``. Other joints stay at zero acceleration.

        ``qdd = M_c^{-1}(τ_c - C_c - G_c)`` on the controlled principal submatrix.
        A full-arm command uses the whole joint block.
        """
        qdd = torch.zeros_like(tau)
        if int(columns.numel()) == 0:
            return qdd
        mass_c = mass[:, columns][:, :, columns].contiguous()
        rhs = (tau[:, columns] - bias[:, columns]).unsqueeze(-1)
        qdd[:, columns] = torch.linalg.solve(mass_c, rhs).squeeze(-1)
        return qdd

    def _torque_box(
        self, n: int, effort_limit: torch.Tensor | None, like: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lower and upper torque bounds, shape broadcastable to (N, n)."""
        if effort_limit is None:
            upper = torch.full((1, n), float("inf"), device=like.device, dtype=like.dtype)
        else:
            upper = effort_limit.to(device=like.device, dtype=like.dtype)
            if upper.ndim == 1:
                upper = upper.unsqueeze(0)
            if int(upper.shape[-1]) != n:
                raise RuntimeError(f"torque box width {int(upper.shape[-1])} does not match DOF {n}")
        return -upper, upper

    def project_torque_cbf(
        self,
        q_start: torch.Tensor,
        qd_start: torch.Tensor,
        qdd: torch.Tensor,
        columns: torch.Tensor,
        speed_limit: torch.Tensor | None,
        effort_limit: torch.Tensor | None,
        limit: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CBF-QP in joint torque. Returns the end velocity and the sent torque.

        The nominal torque is the inverse dynamics of ``qdd``. The barrier is
        ``0.96 - CRI`` at ``q + qd_end * dt``, and ``∂CRI/∂τ`` is a forward
        difference of ``AtMotionState`` through ``qdd = M^{-1}(τ - C - G)``.
        The minimum-norm change of ``τ`` stays inside the torque box. A
        re-forward still over the limit is tried at half and quarter length.
        This does not call ``run_cri_filter``.
        """
        dt = float(self.cbf_dt())
        qdd = qdd.detach()
        if qdd.dtype != torch.float64:
            qdd = qdd.to(dtype=torch.float64)
        n = int(qdd.shape[-1])
        mass, bias = self._cbf_mass_bias(n, qdd)
        cols = columns.detach().to(device=qdd.device, dtype=torch.long).reshape(-1)
        tau = bias + torch.bmm(mass, qdd.unsqueeze(-1)).squeeze(-1)
        lower, upper = self._torque_box(n, effort_limit, tau)
        tau = torch.maximum(torch.minimum(tau, upper), lower)
        qdd = self._qdd_of_torque(tau, mass, bias, cols)
        qd_end, qdd = self._bound_end_velocity(qd_start, qdd, dt, speed_limit)
        q_end = self._pose_after_acceleration(q_start, qd_start, qd_end)

        def pack(qd: torch.Tensor, effort: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return qd.to(dtype=torch.float32), effort.to(dtype=torch.float32)

        cri0 = self._forward_command_cri(q_end, qd_end)
        if not isinstance(cri0, torch.Tensor) or cri0.numel() == 0:
            if isinstance(self._cri_filter_qd_cmd, torch.Tensor):
                self._cri_filter_qd_cmd.copy_(qd_end.to(dtype=self._cri_filter_qd_cmd.dtype))
            return pack(qd_end, tau)
        cri_rows = cri0.reshape(qdd.shape[0], -1).float()
        peak = cri_rows.amax(dim=-1)
        if not bool((peak > float(limit)).any()):
            self._store_cri_output_buffers(cri0)
            if isinstance(self._cri_filter_qd_cmd, torch.Tensor):
                self._cri_filter_qd_cmd.copy_(qd_end.to(dtype=self._cri_filter_qd_cmd.dtype))
            return pack(qd_end, tau)

        diag = mass.diagonal(dim1=-2, dim2=-1).abs().clamp_min(1.0e-4)
        jac = cri_rows.new_zeros(cri_rows.shape[0], cri_rows.shape[-1], n)
        for column in cols.tolist():
            eps = diag[:, int(column)] * (1.0e-2 / dt)
            step = torch.zeros_like(tau)
            step[:, int(column)] = eps
            trial = torch.maximum(torch.minimum(tau + step, upper), lower)
            moved = (trial[:, int(column)] - tau[:, int(column)]).abs() > eps.abs() * 1.0e-3
            sign = torch.where(moved, torch.ones_like(eps), -torch.ones_like(eps))
            step[:, int(column)] = sign * eps
            tau_probe = torch.maximum(torch.minimum(tau + step, upper), lower)
            qdd_probe = self._qdd_of_torque(tau_probe, mass, bias, cols)
            qd_probe, _ = self._bound_end_velocity(qd_start, qdd_probe, dt, speed_limit)
            q_probe = self._pose_after_acceleration(q_start, qd_start, qd_probe)
            cri_p = self._forward_command_cri(q_probe, qd_probe)
            if not isinstance(cri_p, torch.Tensor):
                continue
            flat = cri_p.reshape(qdd.shape[0], -1).float()
            width = min(flat.shape[-1], jac.shape[1])
            d_tau = tau_probe[:, int(column)] - tau[:, int(column)]
            denom = torch.where(d_tau.abs() < eps.abs() * 1.0e-3, torch.ones_like(d_tau), d_tau)
            jac[:, :width, int(column)] = (flat[:, :width] - cri_rows[:, :width]) / denom.unsqueeze(-1)

        delta = torque_cbf_delta(cri_rows, jac, float(limit), tau, lower, upper)
        if cols.numel() == 0:
            delta.zero_()
        else:
            keep = torch.zeros(delta.shape[-1], dtype=torch.bool, device=delta.device)
            keep[cols] = True
            delta = delta * keep.to(dtype=delta.dtype)
        accepted = torch.zeros(qdd.shape[0], dtype=torch.bool, device=qdd.device)
        tau_best = tau
        qd_best = qd_end
        cri_best = cri_rows.clone()
        for scale in (1.0, 0.5, 0.25):
            pending = ~accepted
            if not bool(pending.any()):
                break
            tau_try = torch.where(pending.unsqueeze(-1), tau + delta * float(scale), tau_best)
            tau_try = torch.maximum(torch.minimum(tau_try, upper), lower)
            qdd_try = self._qdd_of_torque(tau_try, mass, bias, cols)
            qd_try, _ = self._bound_end_velocity(qd_start, qdd_try, dt, speed_limit)
            q_try = self._pose_after_acceleration(q_start, qd_start, qd_try)
            cri_try = self._forward_command_cri(q_try, qd_try)
            if not isinstance(cri_try, torch.Tensor):
                break
            incoming = cri_try.reshape(qdd.shape[0], -1).float()
            under = incoming.amax(dim=-1) <= float(limit)
            take = pending & (under | (scale == 0.25))
            tau_best = torch.where(take.unsqueeze(-1), tau_try, tau_best)
            qd_best = torch.where(take.unsqueeze(-1), qd_try, qd_best)
            width = min(cri_best.shape[-1], incoming.shape[-1])
            cri_best[take, :width] = incoming[take, :width]
            accepted = accepted | (pending & under)
            if scale == 0.25:
                accepted = accepted | pending
        if cri_best.numel() == cri0.numel() and cri_best.shape != cri0.shape:
            cri_best = cri_best.reshape_as(cri0)
        self._store_cri_output_buffers(cri_best)
        if isinstance(self._cri_filter_qd_cmd, torch.Tensor):
            self._cri_filter_qd_cmd.copy_(qd_best.to(dtype=self._cri_filter_qd_cmd.dtype))
        return pack(qd_best, tau_best)

    def _forward_command_cri(self, q_in: torch.Tensor, qd_cmd: torch.Tensor) -> torch.Tensor | None:
        """CRI of one joint-velocity command at ``q_in``. Does not run the CBF QP.

        The filter stores this at ``q + qd_cmd * dt``. A second ``run_cri_filter``
        would repeat the library QP.
        """
        qd = qd_cmd if qd_cmd.is_contiguous() else qd_cmd.contiguous()
        if qd.dtype != q_in.dtype:
            qd = qd.to(dtype=q_in.dtype)
        if qd.shape != q_in.shape:
            qd = qd.reshape_as(q_in)
        return self.solver.RunSolver_CUDA_CRI_AtMotionState(q_in, self._cri_dll_qd(qd))

    def recheck_hard_scaled_cri(
        self,
        qd_cmd: torch.Tensor,
        scale: float = 0.1,
        limit: float = 0.96,
        recompute: bool = False,
        keep_scale: float = 0.12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decelerate a command whose certificate is at or above ``limit``.

        Training leaves ``recompute`` false and sends ``scale`` (0.1) without
        another forward. Evaluation forwards ``keep_scale`` once at the next
        pose. 0.12 is the largest probed step whose next-pose forward stayed at
        or under 0.96 on at least 98% of the 18000 still-over commands.
        The row is sent at ``keep_scale`` only when that forward is at or under
        ``limit``. Otherwise ``scale`` is forwarded, and a row still over the
        limit is sent at zero speed. A row sent at ``scale`` is the one the
        0.1 penalty counts.
        """
        n = int(qd_cmd.shape[0])
        self._write_hard_scaled_rows(torch.zeros(n, dtype=torch.bool, device=qd_cmd.device))
        stored = self._CRI_float.data
        # Play replaces this buffer with the slowed command. The OVF rollback
        # still reads the certificate from before that replacement.
        self._remember_certificate_peak(stored, n, qd_cmd.device)
        if isinstance(stored, torch.Tensor):
            over = self._cri_row_peak(stored, n) >= float(limit)
        else:
            over = torch.zeros(n, dtype=torch.bool, device=qd_cmd.device)
        # Rows whose filter certificate is still at or above the limit, before 0.12 or 0.1.
        self._filter_still_over_rows = over.detach()
        if not isinstance(stored, torch.Tensor):
            return stored, qd_cmd
        if not bool(over.any()):
            return stored, qd_cmd
        if not recompute:
            qd_new = qd_cmd.clone()
            qd_new[over] = qd_cmd[over] * float(scale)
            if isinstance(self._cri_filter_qd_cmd, torch.Tensor) and self._cri_filter_qd_cmd.shape == qd_new.shape:
                self._cri_filter_qd_cmd.copy_(qd_new.to(dtype=self._cri_filter_qd_cmd.dtype))
            self._write_hard_scaled_rows(over)
            return stored, qd_new

        qd_new = qd_cmd.clone()
        q_in = self._cri_filter_q
        keep_ok = torch.zeros(n, dtype=torch.bool, device=qd_cmd.device)
        slow_ok = torch.zeros(n, dtype=torch.bool, device=qd_cmd.device)
        stop = over.clone()
        flat_stored = stored.reshape(n, -1)
        flat = flat_stored.clone()
        sweep = os.environ.get("SFD_CRI_KEEP_SWEEP", "")
        scales = tuple(float(part) for part in sweep.split(",") if part.strip()) if sweep else (float(keep_scale),)
        open_rows = over.clone()
        if isinstance(q_in, torch.Tensor):
            if not hasattr(self, "_keep98_scale_pass"):
                self._keep98_scale_pass = {}
            for keep in scales:
                if not bool(open_rows.any()):
                    break
                qd_try = qd_cmd.clone()
                qd_try[open_rows] = qd_cmd[open_rows] * keep
                predicted = self._forward_command_cri(self._pose_for_sent_command(q_in, qd_try), qd_try)
                if not isinstance(predicted, torch.Tensor):
                    break
                ok = open_rows & (self._cri_row_peak(predicted, n) <= float(limit))
                bucket = self._keep98_scale_pass.setdefault(keep, [0, 0])
                bucket[0] += int(open_rows.sum().item())
                bucket[1] += int(ok.sum().item())
                if bool(ok.any()):
                    qd_new[ok] = qd_try[ok]
                    flat_keep = predicted.reshape(n, -1)
                    flat[ok] = flat_keep[ok].to(dtype=flat.dtype)
                    keep_ok = keep_ok | ok
                    open_rows = open_rows & ~ok
            stop = open_rows.clone()
            if bool(open_rows.any()):
                qd_slow = qd_cmd.clone()
                qd_slow[open_rows] = qd_cmd[open_rows] * float(scale)
                slowed = self._forward_command_cri(self._pose_for_sent_command(q_in, qd_slow), qd_slow)
                if isinstance(slowed, torch.Tensor):
                    slow_ok = open_rows & (self._cri_row_peak(slowed, n) <= float(limit))
                    stop = open_rows & ~slow_ok
                    qd_new[slow_ok] = qd_slow[slow_ok]
                    flat_slow = slowed.reshape(n, -1)
                    flat[slow_ok] = flat_slow[slow_ok].to(dtype=flat.dtype)
        qd_new[stop] = 0
        flat[stop] = 0
        self._store_cri_output_buffers(flat.reshape_as(stored))
        stored = self._CRI_float.data
        self._CRI.timestamp = self._sim_timestamp
        if isinstance(self._cri_filter_qd_cmd, torch.Tensor) and self._cri_filter_qd_cmd.shape == qd_new.shape:
            self._cri_filter_qd_cmd.copy_(qd_new.to(dtype=self._cri_filter_qd_cmd.dtype))
        self._write_hard_scaled_rows(slow_ok)
        if not hasattr(self, "_keep98_over"):
            self._keep98_over = 0
            self._keep98_held = 0
            self._keep98_tenth = 0
            self._keep98_stop = 0
        self._keep98_over += int(over.sum().item())
        self._keep98_held += int(keep_ok.sum().item())
        self._keep98_tenth += int(slow_ok.sum().item())
        self._keep98_stop += int(stop.sum().item())
        return stored, qd_new

    def _write_hard_scaled_rows(self, mask: torch.Tensor) -> None:
        """Record rows whose sent command was multiplied by the 0.1 scale."""
        mark = mask.detach().to(dtype=torch.bool).reshape(-1)
        stored = getattr(self, "_hard_scaled_rows", None)
        if not isinstance(stored, torch.Tensor) or stored.shape != mark.shape or stored.device != mark.device:
            self._hard_scaled_rows = mark.clone()
        else:
            self._hard_scaled_rows.copy_(mark)

    def _remember_certificate_peak(self, stored: torch.Tensor | None, n: int, device: torch.device) -> None:
        """Keep the filter certificate peak for the OVF rollback.

        Play writes the slowed command's CRI over the certificate. The rollback
        compares this peak with ``terminations.OVF``.
        """
        if isinstance(stored, torch.Tensor):
            peak = self._cri_row_peak(stored, n).detach()
        else:
            peak = torch.zeros(n, device=device)
        prev = getattr(self, "_cri_certificate_peak", None)
        if not isinstance(prev, torch.Tensor) or prev.shape != peak.shape or prev.device != peak.device:
            self._cri_certificate_peak = peak.clone()
        else:
            self._cri_certificate_peak.copy_(peak)

    def cri_ovf_peak(self) -> torch.Tensor:
        """Peak CRI compared with ``terminations.OVF``.

        The larger of the stored CRI and the certificate saved before a play
        scale. Shape is (num_instances,).
        """
        n = self._root_physx_view.count
        live = self.CRI
        if isinstance(live, torch.Tensor):
            peak = self._cri_row_peak(live, n)
        else:
            peak = torch.zeros(n, device=self.device)
        cert = getattr(self, "_cri_certificate_peak", None)
        if isinstance(cert, torch.Tensor) and cert.reshape(-1).shape[0] == n:
            peak = torch.maximum(peak, cert.reshape(-1).to(device=peak.device, dtype=peak.dtype))
        return peak

    def _cri_row_peak(self, cri: torch.Tensor, n_rows: int) -> torch.Tensor:
        flat = cri.reshape(n_rows, -1) if cri.shape[0] == n_rows else cri.reshape(-1, cri.shape[-1])
        if flat.shape[0] != n_rows:
            flat = cri.reshape(n_rows, -1)
        return flat.amax(dim=-1)

    def _read_changed_command(
        self, q_in: torch.Tensor, qd_cmd: torch.Tensor, qd_new: torch.Tensor, judged: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store one forward of ``qd_new`` when it differs from ``qd_cmd``."""
        qd_new = qd_new.to(dtype=qd_cmd.dtype, device=qd_cmd.device)
        if qd_new.shape != qd_cmd.shape:
            qd_new = qd_new.reshape_as(qd_cmd)
        if torch.allclose(qd_new, qd_cmd, rtol=1.0e-4, atol=1.0e-5):
            return qd_cmd, judged
        sent = self._forward_command_cri(q_in, qd_new)
        if sent is None:
            return qd_new, judged
        return qd_new, sent

    def _zero_command_if_over(
        self, qd_cmd: torch.Tensor, judged: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stop a row whose CRI is at or above the limit. Zero speed has CRI 0.

        Does not call the solver. ``judged`` is already the forward of the
        command that will be sent, or the raw forward when that command did not
        change.
        """
        n_rows = int(qd_cmd.shape[0])
        over = self._cri_row_peak(judged, n_rows) >= float(self._cri_filter_limit)
        if not bool(over.any()):
            return qd_cmd, judged
        qd_new = qd_cmd.clone()
        qd_new[over] = 0
        judged_new = judged.clone()
        if judged_new.shape[0] == n_rows:
            judged_new[over] = 0
        else:
            flat = judged_new.reshape(n_rows, -1)
            flat[over] = 0
            judged_new = flat.reshape(judged.shape)
        return qd_new, judged_new

    def apply_cri_filter(
        self,
        qd_rl: torch.Tensor,
        q_in: torch.Tensor | None = None,
        q_start: torch.Tensor | None = None,
        qd_start: torch.Tensor | None = None,
        solver_enabled: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One ``run_cri_filter(q, qd_RL)`` per env step; store CRI for the next observation.

        Returns ``(cri_sent, delta, qd_cmd)``. With the filter on, every tick
        ``qd_cmd`` is the CBF-QP solution closest to the policy under
        ``h(u^k) + g·(u - u^k) >= 0`` on every force and pressure row.
        ``h = cri_limit - F/F_iso`` and the same for pressure. The QP takes
        one trust-region step on the whole joint-velocity vector. The library
        step is the minimum-norm correction from the force and pressure
        derivatives. A full step whose re-forward is still over the limit is
        retried at half and quarter length. A quarter step that is still over
        is multiplied once by the approach-gradient scale of that command.
        The stored CRI is ``cri_next``, ``CRI(q + qd_cmd * dt, qd_cmd)`` from this
        ``run_cri_filter`` call. A second AtMotionState runs only when that field
        is absent. With the filter off the sent command is ``qd_RL`` and
        ``cri_next`` is still that next-pose forward.
        A torque step passes ``q_in = q_end - qd_end * dt`` together with
        the step's start state. ``q_end = q + qd_end * dt``, so ``q_in`` is the
        current joint position and the library forward is ``CRI(q_end, qd_end)``.
        ``solver_enabled=False`` leaves the library velocity QP off and stores
        that end state. The acceleration CBF-QP is :meth:`project_acceleration_cbf`.
        Rows whose velocity QP changes that end velocity store ``AtMotionState(q_sent, qd_sent)``
        of the torque-step end state. That call is not a ``run_cri_filter``.
        The approach scale is one factor in ``[0.05, 1]`` on the shortened step,
        not a second search over the original policy velocity.
        Opt-in only via :meth:`enable_cri_filter_mode`. Other envs stay on AtMotionState.
        """
        if not self._cri_f_obs:
            raise RuntimeError(
                "apply_cri_filter is only for Isaac-Reach-UR10-CRI-F-v0. "
                "Call enable_cri_filter_mode from JointPositionCriFilterAction; "
                "other envs use AtMotionState via asset.data.CRI."
            )
        if q_start is None or qd_start is None:
            self._cri_accel_q_start = None
            self._cri_accel_qd_start = None
        else:
            self._remember_accel_start(q_start, qd_start, qd_rl)
        if (
            self._cri_f_last_solve_timestamp == self._sim_timestamp
            and self._CRI_float.data is not None
            and self._cri_filter_delta is not None
            and self._cri_filter_qd_cmd is not None
        ):
            return self._CRI_float.data, self._cri_filter_delta, self._cri_filter_qd_cmd

        if q_in is None:
            q_solve, _ = self._cri_input_tensors()
        else:
            q_solve = q_in.detach()
            if q_solve.dtype != torch.float64:
                q_solve = q_solve.to(dtype=torch.float64)
            if not q_solve.is_contiguous():
                q_solve = q_solve.contiguous()
        if qd_rl.shape != q_solve.shape:
            raise ValueError(f"qd_RL shape {tuple(qd_rl.shape)} does not match CRI q shape {tuple(q_solve.shape)}")
        qd_in = qd_rl if qd_rl.is_contiguous() else qd_rl.contiguous()
        q_in = q_solve

        track_timing = os.environ.get("SFD_CRI_TIMING", "0") == "1"
        wall0 = time.perf_counter() if track_timing else 0.0
        try:
            kwargs: dict = {}
            if solver_enabled is not None:
                kwargs["enabled"] = bool(solver_enabled)
            result = self.solver.run_cri_filter(q_in, self._cri_dll_qd(qd_in), **kwargs)
        except Exception as exc:
            logger.warning("CRI filter failed; passthrough qd_RL. %s", exc)
            if (
                self._CRI_float.data is not None
                and self._cri_filter_delta is not None
                and self._cri_filter_qd_cmd is not None
            ):
                self._cri_filter_qd_cmd.copy_(qd_rl.to(dtype=self._cri_filter_qd_cmd.dtype))
                self._cri_filter_qd_rl.copy_(qd_rl)
                self._cri_filter_delta.zero_()
                if self._cri_f_runtime_ready:
                    self._cri_f_control_steps += 1
                    self._cri_f_last_solve_timestamp = self._sim_timestamp
                return self._CRI_float.data, self._cri_filter_delta, qd_rl
            raise
        if self._cri_f_runtime_ready:
            self._cri_f_control_steps += 1
            self._cri_f_runtime_solves += 1
            self._cri_f_last_solve_timestamp = self._sim_timestamp
        if track_timing:
            self._record_cri_inference_time(time.perf_counter() - wall0)

        cri_pre = result["cri_pre"]
        if isinstance(cri_pre, torch.Tensor) and cri_pre.numel() > 0:
            self._store_cri_raw(cri_pre)
        passes = result.get("hard_passes") if isinstance(result, dict) else None
        if isinstance(passes, torch.Tensor) and passes.numel() > 0:
            passes = passes.detach().to(device=qd_rl.device, dtype=torch.int32).reshape(-1)
            if self._cri_filter_hard_passes is None or self._cri_filter_hard_passes.shape != passes.shape:
                self._cri_filter_hard_passes = passes.clone()
            else:
                self._cri_filter_hard_passes.copy_(passes)
        trace = result.get("cri_trace") if isinstance(result, dict) else None
        if isinstance(trace, torch.Tensor) and trace.numel() > 0:
            trace = trace.detach().to(device=qd_rl.device, dtype=torch.float32)
            if trace.dim() == 1:
                trace = trace.unsqueeze(0)
            if self._cri_filter_cri_trace is None or self._cri_filter_cri_trace.shape != trace.shape:
                self._cri_filter_cri_trace = trace.clone()
            else:
                self._cri_filter_cri_trace.copy_(trace)
        if cri_pre is None:
            logger.warning("run_cri_filter returned empty cri_pre; passthrough qd_RL")
            if (
                self._CRI_float.data is not None
                and self._cri_filter_delta is not None
                and self._cri_filter_qd_cmd is not None
            ):
                self._cri_filter_qd_cmd.copy_(qd_rl.to(dtype=self._cri_filter_qd_cmd.dtype))
                self._cri_filter_qd_rl.copy_(qd_rl)
                self._cri_filter_delta.zero_()
                return self._CRI_float.data, self._cri_filter_delta, qd_rl
            raise RuntimeError("run_cri_filter returned empty cri_pre")
        self._cri_filter_limit = float(result.get("cri_limit", self._cri_filter_limit))
        self._cri_filter_cbf_alpha = float(result.get("cbf_alpha", self._cri_filter_cbf_alpha))
        self._cri_filter_approach_limit = float(result.get("approach_limit", self._cri_filter_approach_limit))
        lib_enabled = bool(result.get("enabled", self._cri_filter_enabled))

        assert self._cri_filter_qd_cmd is not None
        assert self._cri_filter_qd_rl is not None
        if self._cri_filter_delta is None:
            self._cri_filter_delta = torch.zeros(qd_rl.shape[0], device=qd_rl.device, dtype=torch.float32)

        lib_qd = result.get("qd_cmd")
        jac = result.get("impact_jacobian")
        dire = result.get("impact_dir")
        if lib_enabled and isinstance(lib_qd, torch.Tensor) and lib_qd.numel() > 0:
            qd_cmd = lib_qd.to(dtype=qd_rl.dtype, device=qd_rl.device)
            if qd_cmd.shape != qd_rl.shape:
                qd_cmd = qd_cmd.reshape_as(qd_rl)
        else:
            qd_cmd = qd_rl
        qd_cmd = qd_cmd.to(dtype=qd_rl.dtype, device=qd_rl.device)
        if qd_cmd.shape != qd_rl.shape:
            qd_cmd = qd_cmd.reshape_as(qd_rl)
        if solver_enabled is False:
            qd_cmd = qd_rl
        # cri_next is CRI(q + qd_cmd * dt, qd_cmd) from the same run_cri_filter call.
        # AtMotionState remains the fallback for a library that does not export it,
        # and for play paths that change qd_cmd after the call.
        cri_next = result.get("cri_next")
        if isinstance(cri_next, torch.Tensor) and cri_next.numel() > 0:
            judged = cri_next
        else:
            q_next = self._pose_after_command(q_in, qd_cmd)
            predicted = self._forward_command_cri(q_next, qd_cmd)
            if predicted is None:
                logger.warning("predicted CRI forward failed; keeping the stored certificate")
                if self._CRI_float.data is None:
                    n = self._root_physx_view.count
                    self._CRI_float.data = torch.zeros(n, 1, device=self.device)
                judged = self._CRI_float.data
            else:
                judged = predicted
        delta = torch.linalg.norm((qd_cmd - qd_rl).reshape(qd_rl.shape[0], -1), dim=-1)
        self._cri_filter_delta.copy_(delta.to(dtype=self._cri_filter_delta.dtype))
        if os.environ.get("SFD_CRI_FILTER_EVAL") == "1":
            self._log_cri_filter_eval(cri_pre, judged, qd_rl, qd_cmd, lib_enabled, jac, dire, q_in)
        cri_out = result.get("cri")
        if isinstance(cri_out, torch.Tensor) and cri_out.numel() > 0:
            cri_out = cri_out.to(dtype=torch.float32, device=qd_rl.device)
            if self._cri_filter_cri_out is None or self._cri_filter_cri_out.shape != cri_out.shape:
                self._cri_filter_cri_out = cri_out.clone()
            else:
                self._cri_filter_cri_out.copy_(cri_out)
        self._cri_filter_qd_cmd.copy_(qd_cmd.to(dtype=self._cri_filter_qd_cmd.dtype))
        self._cri_filter_qd_rl.copy_(qd_rl)
        if self._cri_filter_q is None or self._cri_filter_q.shape != q_in.shape:
            self._cri_filter_q = q_in.detach().clone()
        else:
            self._cri_filter_q.copy_(q_in)
        self._store_cri_output_buffers(judged)
        # Filter-off keeps qd_cmd = qd_RL, so the extra AtMotionState cannot fire.
        if solver_enabled is not False:
            self._replace_changed_accel_cri(qd_rl, qd_cmd)
        self._CRI.timestamp = self._sim_timestamp
        self._clear_cri_dirty()
        return self._CRI_float.data, self._cri_filter_delta, qd_cmd

    @property
    def cri_filter_solves_per_step(self) -> float:
        """Runtime ``run_cri_filter`` calls per env step. Must stay 1 after warmup."""
        if self._cri_f_control_steps <= 0:
            return 0.0
        return self._cri_f_runtime_solves / self._cri_f_control_steps

    @property
    def cri_filter_hard_passes(self) -> torch.Tensor | None:
        """Per env from the last ``run_cri_filter``.

        0 means that command was already at or under the limit. 1..4 is the
        pass that brought the re-forward CRI under the limit. -1 is still over
        after four passes.
        """
        return self._cri_filter_hard_passes

    @property
    def cri_filter_cri_trace(self) -> torch.Tensor | None:
        """Held CRI across the four filter passes. Shape is (num_instances, 5).

        Column 0 is the CRI of the command that entered the loop. Column k is
        the CRI of the command kept after pass k. A NaN column means that pass
        did not run.
        """
        return self._cri_filter_cri_trace

    @property
    def cri_filter_delta(self) -> torch.Tensor:
        """Per-env CBF correction ``||qd_cmd - qd_RL||``. Shape is (num_instances,)."""
        if self._cri_filter_delta is None:
            return torch.zeros(self._root_physx_view.count, device=self.device)
        return self._cri_filter_delta

    @property
    def cri_filter_out(self) -> torch.Tensor:
        """Library post-filter CRI (clamped at the QP barrier)."""
        if self._cri_filter_cri_out is None:
            return torch.zeros(self._root_physx_view.count, 1, device=self.device)
        return self._cri_filter_cri_out

    @property
    def cri_filter_enabled(self) -> bool:
        """Whether the CBF command filter is applied. False in the current reach env."""
        return self._cri_filter_enabled

    def _clear_cri_obs_hold(self, env_ids: torch.Tensor | slice | None) -> None:
        """Drop the delayed CRI so the next observation after reset is empty."""
        self._cri_obs_hold_step = None
        self._cri_obs_hold_return = None
        if self._cri_obs_hold is None:
            return
        if env_ids is None or env_ids == slice(None):
            self._cri_obs_hold = None
            return
        if isinstance(env_ids, slice):
            self._cri_obs_hold[env_ids] = 0
            return
        ids = env_ids.reshape(-1).to(device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        self._cri_obs_hold[ids] = 0

    def read_delayed_cri(self, step: int) -> torch.Tensor:
        """CRI stored at the previous observation.

        The trajectory filter does not choose this value. A control step may
        compute a new CRI, but the policy reads the one already stored, then
        that new CRI waits for the following observation. The first read is 0.
        """
        if self._cri_obs_hold_step == step and self._cri_obs_hold_return is not None:
            return self._cri_obs_hold_return
        current = self.align_cri_observation(self.cri_filter_pre)
        if self._cri_obs_hold is None or self._cri_obs_hold.shape != current.shape:
            held = torch.zeros_like(current)
        else:
            held = self._cri_obs_hold
        self._cri_obs_hold = current.detach().clone()
        self._cri_obs_hold_step = step
        self._cri_obs_hold_return = held
        return held

    def align_cri_observation(self, cri: torch.Tensor) -> torch.Tensor:
        """Force policy CRI to one value per collision point.

        An empty cache is not a collision-point vector yet. It is widened so
        the first observation and later ones use the same collision points.
        """
        if cri.ndim == 1:
            cri = cri.unsqueeze(-1)
        width = int(cri.shape[-1])
        if self._cri_point_count is None:
            if width > 1:
                self._cri_point_count = width
                return cri
            self._cri_point_count = self._measure_cri_point_count()
        points = self._cri_point_count
        if width == points:
            return cri
        if width == 1:
            if torch.any(cri):
                return cri.expand(cri.shape[0], points).clone()
            return cri.new_zeros(cri.shape[0], points)
        out = cri.new_zeros(cri.shape[0], points)
        cols = min(width, points)
        out[:, :cols] = cri[:, :cols]
        return out

    def _measure_cri_point_count(self) -> int:
        """Collision-point count. Does not replace the filter cache."""
        q_in, qd_in = self._cri_input_tensors()
        cri = self.solver.RunSolver_CUDA_CRI_AtMotionState(q_in, self._cri_dll_qd(qd_in))
        if cri is None or cri.ndim < 2:
            return 1
        return int(cri.shape[-1])

    @property
    def cri_filter_cbf_alpha(self) -> float:
        return self._cri_filter_cbf_alpha

    @property
    def cri_filter_approach_limit(self) -> float:
        return self._cri_filter_approach_limit

    @property
    def cri_filter_qd_cmd(self) -> torch.Tensor:
        """Last filtered joint-velocity command. Shape is (num_instances, num_joints)."""
        if self._cri_filter_qd_cmd is None:
            return torch.zeros(
                self._root_physx_view.count, int(self._root_physx_view.shared_metatype.dof_count), device=self.device
            )
        return self._cri_filter_qd_cmd

    @property
    def cri_filter_qd_rl(self) -> torch.Tensor:
        """Last requested joint-velocity before the CBF filter."""
        if self._cri_filter_qd_rl is None:
            return torch.zeros(
                self._root_physx_view.count, int(self._root_physx_view.shared_metatype.dof_count), device=self.device
            )
        return self._cri_filter_qd_rl

    @property
    def cri_filter_q(self) -> torch.Tensor | None:
        """Joint position forwarded by the last ``run_cri_filter``."""
        return self._cri_filter_q

    def command_cri_peak(self, qd: torch.Tensor) -> torch.Tensor | None:
        """Max CRI of a joint-velocity command at the last filtered pose."""
        q_in = self._cri_filter_q
        if q_in is None:
            return None
        cri = self._forward_command_cri(q_in, qd)
        if cri is None:
            return None
        return self._cri_row_peak(cri, int(q_in.shape[0]))

    def _store_cri_raw(self, cri_pre: torch.Tensor) -> None:
        """Keep the policy-command CRI from before the filter changes the command."""
        raw = cri_pre.detach()
        if raw.dtype != torch.float32:
            raw = raw.to(dtype=torch.float32)
        if self._cri_filter_raw is None or self._cri_filter_raw.shape != raw.shape:
            self._cri_filter_raw = raw.clone()
        else:
            self._cri_filter_raw.copy_(raw)

    @property
    def cri_filter_raw(self) -> torch.Tensor | None:
        """CRI of the unfiltered policy command. None until the first filter call."""
        return self._cri_filter_raw

    @property
    def cri_filter_pre(self) -> torch.Tensor:
        """Shared CRI cache. Does not solve.

        A velocity command stores ``CRI(q + qd_cmd * dt, qd_cmd)``. An
        acceleration command stores ``CRI(q_sent, qd_sent)`` at the torque-step
        end state ``q + qd_end * dt``. The current joint state is the
        previous prediction, so it is not solved again. Reset / unread cache
        is zeros.
        """
        if self._CRI_float.data is None:
            n = self._root_physx_view.count
            self._CRI_float.data = torch.zeros(n, 1, device=self.device)
        return self._CRI_float.data

    def _apply_cri_zero_vel_filter(self) -> None:
        """Force CRI=0 for envs whose joint speed is ~0 (e.g. first frame after reset).

        Applied in-place on the cached CRI buffers so every consumer of :attr:`CRI`
        (obs, ``CRI_OVF`` reward/termination, etc.) sees the same filtered values.
        """
        if self._CRI_float.data is None:
            return
        eps = float(os.environ.get("SFD_CRI_ZERO_VEL_EPS", "1e-6"))
        if self._cri_qd_f64 is not None:
            qd = self._cri_qd_f64
        else:
            qd = self.joint_vel
        speed = torch.linalg.norm(qd, dim=-1)
        at_rest = speed <= eps
        if not torch.any(at_rest):
            return
        self._CRI_float.data[at_rest] = 0.0
        if self._CRI.data is not None:
            self._CRI.data[at_rest] = 0.0

    @property
    def CRI(self):
        """Collision Risk Index from Safetics CRI solver. Shape is (num_instances, num_collision_points).

        Envs with near-zero joint velocity are forced to CRI=0 so post-reset obs/reward paths
        cannot keep a stale high CRI while ``qd`` is already cleared.

        CRI-F: a velocity command stores ``CRI(q + qd_cmd * dt, qd_cmd)``. An
        acceleration command stores ``CRI(q_sent, qd_sent)``. This property
        does not solve. Reset/first obs is 0.
        """
        if self._cri_f_obs:
            if self._CRI_float.data is None:
                n = self._root_physx_view.count
                self._CRI_float.data = torch.zeros(n, 1, device=self.device)
                self._CRI.timestamp = self._sim_timestamp
            return self._CRI_float.data
        if self._CRI.timestamp < self._sim_timestamp:
            self._recompute_cri_full()
        elif self._cri_dirty is not None and self._cri_dirty.any().item():
            # Same physics step after env reset: refresh only reset rows at post-reset (q, qd).
            self._refresh_dirty_cri_rows()
            # If refresh fell back to invalidation, recompute full once.
            if self._CRI.timestamp < self._sim_timestamp:
                self._recompute_cri_full()
        self._apply_cri_zero_vel_filter()
        return self._CRI_float.data

    @property
    def cri_last_inference_time_s(self) -> float:
        """Wall-clock time of the most recent CRI solver call (seconds)."""
        return self._cri_inference_time_s

    def get_cri_inference_stats(self) -> dict[str, float | int]:
        """Return aggregated CRI solver inference timing statistics."""
        count = self._cri_inference_count
        out: dict[str, float | int] = {
            "count": count,
            "last_s": self._cri_inference_time_s,
            "mean_s": self._cri_inference_time_total_s / count if count else 0.0,
            "min_s": self._cri_inference_time_min_s if count else 0.0,
            "max_s": self._cri_inference_time_max_s if count else 0.0,
            "total_s": self._cri_inference_time_total_s,
        }
        if count and self._cri_inference_samples_s:
            import numpy as np

            arr = np.asarray(self._cri_inference_samples_s, dtype=np.float64)
            out["p95_s"] = float(np.percentile(arr, 95))
            out["p99_s"] = float(np.percentile(arr, 99))
        return out

    def cri_inference_samples_ms(self) -> list[float]:
        """Per-invocation CRI wall times in milliseconds (when SFD_CRI_TIMING=1)."""
        return [s * 1000.0 for s in self._cri_inference_samples_s]

    def reset_cri_inference_stats(self) -> None:
        """Reset accumulated CRI solver inference timing statistics."""
        self._cri_inference_time_s = 0.0
        self._cri_inference_count = 0
        self._cri_inference_time_total_s = 0.0
        self._cri_inference_time_min_s = float("inf")
        self._cri_inference_time_max_s = 0.0
        self._cri_inference_samples_s.clear()
        self._cri_path_full = 0
        self._cri_path_dirty_full = 0
        self._cri_path_dirty_cache = 0
        self._cri_path_dirty_identical_solve = 0
        self._cri_path_dirty_skip = 0

    ##
    # Backward compatibility.
    ##

    @property
    def root_pose_w(self) -> torch.Tensor:
        """Same as :attr:`root_link_pose_w`."""
        return self.root_link_pose_w

    @property
    def root_pos_w(self) -> torch.Tensor:
        """Same as :attr:`root_link_pos_w`."""
        return self.root_link_pos_w

    @property
    def root_quat_w(self) -> torch.Tensor:
        """Same as :attr:`root_link_quat_w`."""
        return self.root_link_quat_w

    @property
    def root_vel_w(self) -> torch.Tensor:
        """Same as :attr:`root_com_vel_w`."""
        return self.root_com_vel_w

    @property
    def root_lin_vel_w(self) -> torch.Tensor:
        """Same as :attr:`root_com_lin_vel_w`."""
        return self.root_com_lin_vel_w

    @property
    def root_ang_vel_w(self) -> torch.Tensor:
        """Same as :attr:`root_com_ang_vel_w`."""
        return self.root_com_ang_vel_w

    @property
    def root_lin_vel_b(self) -> torch.Tensor:
        """Same as :attr:`root_com_lin_vel_b`."""
        return self.root_com_lin_vel_b

    @property
    def root_ang_vel_b(self) -> torch.Tensor:
        """Same as :attr:`root_com_ang_vel_b`."""
        return self.root_com_ang_vel_b

    @property
    def body_pose_w(self) -> torch.Tensor:
        """Same as :attr:`body_link_pose_w`."""
        return self.body_link_pose_w

    @property
    def body_pos_w(self) -> torch.Tensor:
        """Same as :attr:`body_link_pos_w`."""
        return self.body_link_pos_w

    @property
    def body_quat_w(self) -> torch.Tensor:
        """Same as :attr:`body_link_quat_w`."""
        return self.body_link_quat_w

    @property
    def body_vel_w(self) -> torch.Tensor:
        """Same as :attr:`body_com_vel_w`."""
        return self.body_com_vel_w

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        """Same as :attr:`body_com_lin_vel_w`."""
        return self.body_com_lin_vel_w

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        """Same as :attr:`body_com_ang_vel_w`."""
        return self.body_com_ang_vel_w

    @property
    def body_acc_w(self) -> torch.Tensor:
        """Same as :attr:`body_com_acc_w`."""
        return self.body_com_acc_w

    @property
    def body_lin_acc_w(self) -> torch.Tensor:
        """Same as :attr:`body_com_lin_acc_w`."""
        return self.body_com_lin_acc_w

    @property
    def body_ang_acc_w(self) -> torch.Tensor:
        """Same as :attr:`body_com_ang_acc_w`."""
        return self.body_com_ang_acc_w

    @property
    def com_pos_b(self) -> torch.Tensor:
        """Same as :attr:`body_com_pos_b`."""
        return self.body_com_pos_b

    @property
    def com_quat_b(self) -> torch.Tensor:
        """Same as :attr:`body_com_quat_b`."""
        return self.body_com_quat_b

    @property
    def joint_limits(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`joint_pos_limits` instead."""
        logger.warning(
            "The `joint_limits` property will be deprecated in a future release. Please use `joint_pos_limits` instead."
        )
        return self.joint_pos_limits

    @property
    def default_joint_limits(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`default_joint_pos_limits` instead."""
        logger.warning(
            "The `default_joint_limits` property will be deprecated in a future release. Please use"
            " `default_joint_pos_limits` instead."
        )
        return self.default_joint_pos_limits

    @property
    def joint_velocity_limits(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`joint_vel_limits` instead."""
        logger.warning(
            "The `joint_velocity_limits` property will be deprecated in a future release. Please use"
            " `joint_vel_limits` instead."
        )
        return self.joint_vel_limits

    @property
    def joint_friction(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`joint_friction_coeff` instead."""
        logger.warning(
            "The `joint_friction` property will be deprecated in a future release. Please use"
            " `joint_friction_coeff` instead."
        )
        return self.joint_friction_coeff

    @property
    def default_joint_friction(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`default_joint_friction_coeff` instead."""
        logger.warning(
            "The `default_joint_friction` property will be deprecated in a future release. Please use"
            " `default_joint_friction_coeff` instead."
        )
        return self.default_joint_friction_coeff

    @property
    def fixed_tendon_limit(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`fixed_tendon_pos_limits` instead."""
        logger.warning(
            "The `fixed_tendon_limit` property will be deprecated in a future release. Please use"
            " `fixed_tendon_pos_limits` instead."
        )
        return self.fixed_tendon_pos_limits

    @property
    def default_fixed_tendon_limit(self) -> torch.Tensor:
        """Deprecated property. Please use :attr:`default_fixed_tendon_pos_limits` instead."""
        logger.warning(
            "The `default_fixed_tendon_limit` property will be deprecated in a future release. Please use"
            " `default_fixed_tendon_pos_limits` instead."
        )
        return self.default_fixed_tendon_pos_limits
