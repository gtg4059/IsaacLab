# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument(
    "--video",
    dest="video",
    action="store_true",
    help="Record an rgb video under the checkpoint log directory (default: on).",
)
parser.add_argument(
    "--no_video",
    dest="video",
    action="store_false",
    help="Disable video recording.",
)
parser.set_defaults(video=True)
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in env steps).")
parser.add_argument(
    "--cri_trace",
    type=int,
    default=0,
    help=(
        "Record this many episodes of max CRI and the sent joint-velocity command, then stop. "
        "Writes CSV next to the checkpoint. Does not require video."
    ),
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if (
    args_cli.video
    or os.environ.get("SFD_PLAY_CLIPS", "").strip()
    or os.environ.get("SFD_PLAY_TRAJ_VIDEOS", "").strip()
    or os.environ.get("SFD_PLAY_REWIND_SEEK") == "1"
):
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for installed RSL-RL version."""

import importlib.metadata as metadata

from packaging import version

installed_version = metadata.version("rsl-rl-lib")

"""Rest everything follows."""

import json
import os
import time

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

import reach_traj_csv_utils as csv_utils

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
    handle_deprecated_rsl_rl_checkpoint,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

# CRI point order for UR10 + 2FG7: seven arm points, then the gripper point.
# Offsets are the analysis ColliPos, millimetres converted to metres, in that link frame.
# The gripper has no mesh of its own. It is a fixed joint on wrist_3.
_CRI_POINT_LINKS = (
    "upper_arm_link",
    "forearm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "wrist_3_link",
)
_CRI_POINT_OFFSET_M = (
    (0.0, 0.070, 0.0),
    (0.612, 0.0, 0.250),
    (0.0, 0.0, 0.240),
    (0.5723, 0.0, -0.010),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, -0.050),
    (0.0, 0.0, -0.050),
    (0.0, 0.0, 0.160),
)


class _CriLinkColorWrapper(gym.Wrapper):
    """Red sphere on each collision point whose CRI is at or above the mark.

    The UR10 meshes stay on a shared instance, so the recorded image uses a
    sphere instead of a material change. ``threshold`` defaults to the OVF
    line. Clip recordings pass 0.96.
    """

    def __init__(self, env, threshold: float | None = None):
        super().__init__(env)
        self._markers = None
        self._body_index: torch.Tensor | None = None
        self._offset: torch.Tensor | None = None
        self._threshold = 1.99 if threshold is None else float(threshold)
        if threshold is None:
            term = getattr(env.unwrapped, "termination_manager", None)
            names = getattr(term, "active_terms", None)
            if term is not None and names is not None and "OVF" in names:
                self._threshold = float(term.get_term_cfg("OVF").params["threshold"])

    def step(self, action):
        result = self.env.step(action)
        self._paint()
        return result

    def _paint(self) -> None:
        from isaaclab.utils import math as math_utils

        asset = self.unwrapped.scene["robot"]
        cri = asset.data.CRI.detach()
        pts = cri.reshape(cri.shape[0], -1)
        n = min(int(pts.shape[-1]), len(_CRI_POINT_LINKS))
        if self._body_index is None:
            names = list(asset.body_names)
            self._body_index = torch.tensor(
                [names.index(link) for link in _CRI_POINT_LINKS[:n]], device=asset.device, dtype=torch.long
            )
            self._offset = torch.tensor(_CRI_POINT_OFFSET_M[:n], device=asset.device, dtype=torch.float32)
        hot = pts[:, :n] >= self._threshold
        if self._markers is None:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            self._markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/World/Visuals/cri_over",
                    markers={
                        "hot": sim_utils.SphereCfg(
                            radius=0.055,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.02, 0.02)),
                        ),
                    },
                )
            )
        if not bool(hot.any()):
            translations = torch.tensor([[0.0, 0.0, -8.0]], device=asset.device)
        else:
            pos = asset.data.body_pos_w[:, self._body_index]
            quat = asset.data.body_quat_w[:, self._body_index]
            local = self._offset.expand(pos.shape[0], -1, -1)
            world = pos + math_utils.quat_apply(quat.reshape(-1, 4), local.reshape(-1, 3)).reshape_as(pos)
            translations = world[hot]
        self._markers.visualize(translations=translations)


def _same_start_snapshot(base) -> dict:
    """Joint state and reach command after a reset. Both define the start."""
    robot = base.scene["robot"]
    command = base.command_manager.get_term("ee_pose")
    return {
        "q": robot.data.joint_pos[0].detach().cpu().tolist(),
        "qd": robot.data.joint_vel[0].detach().cpu().tolist(),
        "pose": command.pose_command_b[0].detach().cpu().tolist(),
    }


def _apply_same_start(base, start: dict) -> None:
    """Put env 0 back on a saved spawn and command.

    ``reset`` clears the episode, then this overwrites the arm and the target
    so a later policy does not draw a new start. The stored spawn is the pose
    an OVF or box rollback returns to.
    """
    from isaaclab_tasks.manager_based.manipulation.reach.mdp.observations import sync_simpnet_obstacle_visuals

    robot = base.scene["robot"]
    device = robot.device
    env_ids = torch.tensor([0], device=device)
    q = torch.tensor(start["q"], device=device, dtype=robot.data.joint_pos.dtype).unsqueeze(0)
    qd = torch.tensor(start["qd"], device=device, dtype=robot.data.joint_vel.dtype).unsqueeze(0)
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
    robot.set_joint_position_target(q, env_ids=env_ids)
    robot.set_joint_velocity_target(qd, env_ids=env_ids)
    if hasattr(base, "_reach_spawn_joint_pos"):
        base._reach_spawn_joint_pos[0] = q[0]
        base._reach_spawn_joint_vel[0] = qd[0]
    command = base.command_manager.get_term("ee_pose")
    pose = torch.tensor(start["pose"], device=device, dtype=command.pose_command_b.dtype)
    command.pose_command_b[0] = pose
    command.time_left[0] = float("inf")
    command._update_metrics()
    cached_xy = getattr(base, "_simpnet_obstacle_xy", None)
    if cached_xy is not None:
        cached_xy[0] = float("nan")
    sync_simpnet_obstacle_visuals(base, "ee_pose", robot)
    base.sim.forward()
    base.scene.update(dt=base.physics_dt)


def _same_start_row(base) -> tuple[list[float], list[float], float]:
    robot = base.scene["robot"]
    command = base.command_manager.get_term("ee_pose")
    origin = base.scene.env_origins[0]
    ee = (robot.data.body_pos_w[0, command.body_idx] - origin).detach().cpu().tolist()
    goal = command.pose_command_b[0, :3].detach().cpu().tolist()
    cri = robot.data.CRI.detach()
    peak = float(cri.reshape(cri.shape[0], -1)[0].amax())
    return [float(v) for v in ee], [float(v) for v in goal], peak


def _play_same_starts(env, policy, dt: float, starts_path: str, traj_dir: str, traj_stem: str) -> None:
    """Roll the loaded policy out from starts shared with the other checkpoint."""
    count = int(os.environ.get("SFD_PLAY_SAME_STARTS_N", "4") or "4")
    base = env.unwrapped
    if os.path.isfile(starts_path):
        with open(starts_path, encoding="utf-8") as handle:
            starts = json.load(handle)["starts"]
        print(f"[SAME-START] loaded {len(starts)} starts from {starts_path}", flush=True)
    else:
        starts = []
        for index in range(count):
            env.reset()
            starts.append(_same_start_snapshot(base))
            goal = starts[-1]["pose"][:3]
            print(f"[SAME-START] sampled {index + 1} goal={goal}", flush=True)
        os.makedirs(os.path.dirname(starts_path) or ".", exist_ok=True)
        with open(starts_path, "w", encoding="utf-8") as handle:
            json.dump({"starts": starts}, handle)
        print(f"[SAME-START] wrote {starts_path}", flush=True)
    starts = starts[:count]
    os.makedirs(traj_dir, exist_ok=True)
    csv_path = os.path.join(traj_dir, f"play_{traj_stem}_ee_cri.csv")
    rows: list[str] = []
    device = base.device
    for episode, start in enumerate(starts, start=1):
        with torch.inference_mode():
            env.reset()
            _apply_same_start(base, start)
            obs = env.get_observations()
            if hasattr(policy, "reset"):
                policy.reset(torch.ones(base.num_envs, dtype=torch.long, device=device))
            for step in range(600):
                ee, goal, peak = _same_start_row(base)
                rows.append(
                    f"{episode},{step},{step * dt:.6f},"
                    f"{ee[0]:.6f},{ee[1]:.6f},{ee[2]:.6f},"
                    f"{goal[0]:.6f},{goal[1]:.6f},{goal[2]:.6f},{peak:.6f}"
                )
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if hasattr(policy, "reset"):
                    policy.reset(dones)
                if bool(dones.flatten()[0].item()):
                    break
        print(f"[SAME-START] episode {episode} steps={step + 1} goal={start['pose'][:3]}", flush=True)
    with open(csv_path, "w", encoding="utf-8") as handle:
        handle.write("episode,step,time_s,ee_x,ee_y,ee_z,goal_x,goal_y,goal_z,max_cri\n")
        handle.write("\n".join(rows) + "\n")
    print(f"[SAME-START] wrote {csv_path} rows={len(rows)}", flush=True)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    color_over = os.environ.get("SFD_CRI_LINK_COLOR") == "1"
    traj_videos = int(os.environ.get("SFD_PLAY_TRAJ_VIDEOS", "0") or "0")
    fail_only = os.environ.get("SFD_PLAY_FAIL_ONLY") == "1"
    fail_limit = max(1, int(os.environ.get("SFD_PLAY_FAIL_SEARCH", "800") or "800"))
    fail_seen = 0
    # --cri_trace is the headless monitor. The env var still records frames too.
    cri_trace = max(0, int(args_cli.cri_trace))
    trace_episodes = cri_trace if cri_trace > 0 else traj_videos
    record_frames = traj_videos > 0 and cri_trace == 0
    rewind_seek = os.environ.get("SFD_PLAY_REWIND_SEEK") == "1"
    filtered_ovf = os.environ.get("SFD_PLAY_FILTERED_OVF") == "1"
    hit_check = os.environ.get("SFD_CRI_HIT_CHECK") == "1"
    play_filter = os.environ.get("SFD_PLAY_FILTER") == "1"
    if play_filter and hasattr(getattr(env_cfg, "actions", None), "arm_action"):
        env_cfg.actions.arm_action.filter_enabled = True
    if filtered_ovf:
        env_cfg.viewer.eye = (2.8, 2.8, 2.0)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.2)
    elif rewind_seek or ((color_over or traj_videos) and env_cfg.scene.num_envs == 1):
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (1.8, -1.8, 1.3)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.6)
    # One recording of the training episode: a reach draws a new target and the video keeps going.
    hold_reach = os.environ.get("SFD_PLAY_HOLD_REACH") == "1"
    if hold_reach and getattr(getattr(env_cfg, "terminations", None), "reach_success", None) is not None:
        env_cfg.terminations.reach_success.params["enabled"] = False
        resample = getattr(getattr(env_cfg, "events", None), "resample_ee_pose_on_reach", None)
        if resample is not None:
            resample.params["enabled"] = True
        curriculum = getattr(env_cfg, "curriculum", None)
        if curriculum is not None:
            for name in ("reach_success_enabled", "resample_on_reach_enabled"):
                if hasattr(curriculum, name):
                    setattr(curriculum, name, None)
    # create isaac environment
    clip_spec = os.environ.get("SFD_PLAY_CLIPS", "").strip()
    env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array" if args_cli.video or clip_spec or traj_videos or rewind_seek else None,
    )
    if color_over or clip_spec:
        env = _CriLinkColorWrapper(env, threshold=0.96 if clip_spec else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    video_dir = os.path.join(log_dir, "videos", "play")
    if args_cli.video and not clip_spec:
        os.makedirs(video_dir, exist_ok=True)
        ckpt_stem = os.path.splitext(os.path.basename(resume_path))[0]
        video_kwargs = {
            "video_folder": video_dir,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "name_prefix": f"play_{ckpt_stem}_ovf_red" if color_over else f"play_{ckpt_stem}",
            "disable_logger": True,
        }
        print(f"[INFO] Recording play video to: {video_dir}")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # convert pre-5.0 published checkpoints to the layout expected by rsl-rl >= 5.0 (no-op otherwise)
    resume_path = handle_deprecated_rsl_rl_checkpoint(resume_path, installed_version)
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # export the trained policy to JIT and ONNX formats
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

    if trace_episodes or rewind_seek or hit_check or os.environ.get("SFD_PLAY_SAME_STARTS", "").strip():
        print("[INFO] Skipping JIT/ONNX export for trajectory videos.")
    elif version.parse(installed_version) >= version.parse("4.0.0"):
        # use the new export functions for rsl-rl >= 4.0.0
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
    else:
        # extract the neural network for rsl-rl < 4.0.0
        if version.parse(installed_version) >= version.parse("2.3.0"):
            policy_nn = runner.alg.policy
        else:
            policy_nn = runner.alg.actor_critic

        # extract the normalizer
        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        elif hasattr(policy_nn, "student_obs_normalizer"):
            normalizer = policy_nn.student_obs_normalizer
        else:
            normalizer = None

        # export to JIT and ONNX
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    last_cmd_key: torch.Tensor | None = None
    cri_log_path = os.environ.get("SFD_PLAY_MAX_CRI_CSV")
    cri_rows: list[list[float]] = []
    traj_frames: list = []
    traj_cri: list[float] = []
    traj_sim: list[float] = []
    traj_qd: list[list[float]] = []
    traj_ee: list[list[float]] = []
    traj_q: list[torch.Tensor] = []
    traj_cmd: list[torch.Tensor] = []
    traj_episodes: list[list[float]] = []
    traj_sim_episodes: list[list[float]] = []
    traj_qd_episodes: list[list[list[float]]] = []
    traj_ee_episodes: list[list[list[float]]] = []
    traj_results: list[str] = []
    traj_rewind_counts: list[int] = []
    attempt_rewinds = 0
    rewind_seen = 0.0
    traj_joint_names = (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )
    traj_stem = os.path.splitext(os.path.basename(resume_path))[0]
    traj_tag = os.environ.get("SFD_PLAY_TRAJ_TAG", "").strip()
    if play_filter and not traj_tag:
        traj_tag = "filter"
    if traj_tag:
        traj_stem = f"{traj_stem}_{traj_tag}"
    traj_dir = os.path.join(video_dir, traj_stem)

    def _done_flag(done_value) -> bool:
        if torch.is_tensor(done_value):
            return bool(done_value.flatten()[0].item())
        return bool(done_value)

    def _sample_reached() -> bool:
        """True when the last recorded sample is inside the reach gate."""
        if not traj_ee:
            return False
        ex, ey, ez, gx, gy, gz, ang = traj_ee[-1]
        dist = ((ex - gx) ** 2 + (ey - gy) ** 2 + (ez - gz) ** 2) ** 0.5
        return dist <= 0.05 and ang <= 0.05

    def _traj_clear() -> None:
        traj_frames.clear()
        traj_cri.clear()
        traj_sim.clear()
        traj_qd.clear()
        traj_ee.clear()
        traj_q.clear()
        traj_cmd.clear()

    def _traj_grab(render: bool = True) -> None:
        from isaaclab.utils.math import quat_error_magnitude

        frame = None
        if record_frames and render:
            frame = env.unwrapped.render()
        robot = env.unwrapped.scene["robot"]
        cri = robot.data.CRI.detach()
        # The stored value is the prediction of the command just sent. The
        # arrived pose is that prediction, so it is not solved again.
        names = list(robot.joint_names)
        index = [names.index(name) for name in traj_joint_names]
        peak = float(cri.reshape(cri.shape[0], -1)[0].amax())
        traj_sim.append(peak)
        qd = robot.data.cri_filter_qd_cmd[0, index].detach().cpu().tolist()
        if frame is not None:
            traj_frames.append(frame.copy())
        traj_cri.append(peak)
        traj_qd.append([float(v) for v in qd])
        command = env.unwrapped.command_manager.get_term("ee_pose")
        ee_idx = robot.find_bodies(command.cfg.body_name)[0][0]
        ee = robot.data.body_pos_w[0, ee_idx] - command.origin_pos_w[0]
        goal = command.pose_command_w[0, :3] - command.origin_pos_w[0]
        angle = quat_error_magnitude(
            robot.data.body_quat_w[0, ee_idx].unsqueeze(0),
            command.pose_command_w[0, 3:].unsqueeze(0),
        )
        traj_ee.append(
            [float(v) for v in ee.detach().cpu()]
            + [float(v) for v in goal.detach().cpu()]
            + [float(angle)]
        )
        traj_q.append(robot.data.joint_pos[0].detach().cpu().clone())
        traj_cmd.append(command.pose_command_w[0].detach().cpu().clone())

    def _render_saved_motion() -> None:
        robot = env.unwrapped.scene["robot"]
        command = env.unwrapped.command_manager.get_term("ee_pose")
        device = robot.data.joint_pos.device
        velocity = torch.zeros(1, robot.num_joints, device=device)
        for position, pose in zip(traj_q, traj_cmd):
            robot.write_joint_state_to_sim(position.to(device).unsqueeze(0), velocity)
            command.pose_command_w[0] = pose.to(device)
            env.unwrapped.sim.forward()
            robot.update(dt)
            command._debug_vis_callback(None)
            frame = env.unwrapped.render()
            if frame is not None:
                traj_frames.append(frame.copy())

    def _traj_flush(failed: bool) -> None:
        nonlocal attempt_rewinds
        if not traj_cri:
            return
        os.makedirs(traj_dir, exist_ok=True)
        index = len(traj_episodes) + 1
        result = "fail" if failed else "reach"
        suffix = "_fail" if failed else ""
        if traj_frames:
            import imageio.v2 as imageio

            path = os.path.join(traj_dir, f"play_{traj_stem}_traj{index}{suffix}.mp4")
            fps = max(1, int(round(1.0 / dt)))
            imageio.mimsave(path, list(traj_frames), fps=fps, codec="libx264", quality=8)
            print(f"[INFO] Trajectory video written: {path}  frames={len(traj_frames)}", flush=True)
        traj_episodes.append(list(traj_cri))
        traj_sim_episodes.append(list(traj_sim))
        traj_qd_episodes.append([list(row) for row in traj_qd])
        traj_ee_episodes.append([list(row) for row in traj_ee])
        traj_results.append(result)
        traj_rewind_counts.append(attempt_rewinds)
        print(
            f"[TRAJ] episode={index} result={result} rewinds={attempt_rewinds} steps={len(traj_cri) - 1}",
            flush=True,
        )
        attempt_rewinds = 0
        _traj_clear()
    motion_path = os.environ.get("SFD_PLAY_MOTION_TXT")
    motion_rows: list[tuple[float, list[float], list[float], int]] = []
    motion_joint_names = (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )

    def _motion_sample(base_env, time_s: float, section: int) -> None:
        robot = base_env.scene["robot"]
        names = list(robot.joint_names)
        index = [names.index(name) for name in motion_joint_names]
        q = robot.data.joint_pos[0, index].detach().cpu().tolist()
        qd = robot.data.joint_vel[0, index].detach().cpu().tolist()
        # The motion file has one extra fixed joint after the six arm joints.
        motion_rows.append((time_s, [float(v) for v in q] + [0.0], [float(v) for v in qd] + [0.0], section))

    if motion_path:
        _motion_sample(env.unwrapped, 0.0, 0)
    # Clips are "step:env" or "step:env:name". The camera follows that robot.
    # The default window is 3 s before the mark and 1.3 s after it.
    clip_marks: list[tuple[int, int, str]] = []
    if clip_spec:
        for part in clip_spec.split(","):
            bits = part.split(":")
            step = int(bits[0])
            env_index = int(bits[1])
            stem = bits[2] if len(bits) > 2 else f"ovf_step{step}_env{env_index}"
            clip_marks.append((step, env_index, stem))
    clip_before = int(os.environ.get("SFD_PLAY_CLIP_BEFORE", "45"))
    clip_after = int(os.environ.get("SFD_PLAY_CLIP_AFTER", "20"))
    clip_frames: list[list] = [[] for _ in clip_marks]
    clip_saved: list[bool] = [False for _ in clip_marks]
    clip_cam_env = -1
    clip_end = max((step + clip_after for step, _env, _stem in clip_marks), default=0)
    clip_dir = os.environ.get("SFD_PLAY_CLIP_DIR", "").strip() or video_dir
    _clip_font = None

    def _stamp_cri(shot, env_index: int):
        nonlocal _clip_font
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        if _clip_font is None:
            _clip_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
        cri = base.scene["robot"].data.CRI.detach()
        value = float(cri.reshape(cri.shape[0], -1)[env_index].amax())
        image = Image.fromarray(np.array(shot, copy=True))
        draw = ImageDraw.Draw(image)
        text = f"CRI {value:.3f}"
        bbox = draw.textbbox((0, 0), text, font=_clip_font)
        draw.text((image.width - (bbox[2] - bbox[0]) - 28, 22), text, font=_clip_font, fill=(0, 0, 0))
        return np.asarray(image)

    def _write_clip(index: int) -> None:
        import imageio.v2 as imageio

        frames = clip_frames[index]
        if clip_saved[index] or not frames:
            return
        _mark, env_index, stem = clip_marks[index]
        os.makedirs(clip_dir, exist_ok=True)
        path = os.path.join(clip_dir, f"{stem}.mp4")
        fps = max(1, int(round(1.0 / dt)))
        imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8)
        clip_frames[index] = []
        clip_saved[index] = True
        print(f"[INFO] OVF clip written: {path}  frames={len(frames)}", flush=True)
    def _record_first_rewind() -> None:
        """Roll many envs until one rolls back, then film that env's poses on env 0.

        The filter keeps a single-env replay under the barrier. A rejected
        correction, or a link tube meeting a box, still rolls the arm back in a large batch.
        """
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        from isaaclab_tasks.manager_based.manipulation.reach.mdp.observations import (
            sync_simpnet_obstacle_visuals,
        )

        nonlocal obs
        base = env.unwrapped
        robot = base.scene["robot"]
        command = base.command_manager.get_term("ee_pose")
        n_env = base.num_envs
        device = robot.device
        max_steps = int(os.environ.get("SFD_PLAY_REWIND_STEPS", "600"))
        after = int(os.environ.get("SFD_PLAY_REWIND_AFTER", "30"))
        zeros = torch.zeros(n_env, device=device)
        prev_ovf = zeros.clone()
        prev_obs = zeros.clone()
        history: list[dict] = []
        live_frames: list = []
        hit = None
        new_policy = version.parse(installed_version) >= version.parse("4.0.0")
        print(
            f"[REWIND-SEEK] envs={n_env} max_steps={max_steps} filter stays on",
            flush=True,
        )
        if n_env == 1:
            for _ in range(4):
                base.render()
        for step in range(1, max_steps + 1):
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if new_policy:
                    policy.reset(dones)
                else:
                    policy_nn.reset(dones)
            ovf = getattr(base, "_ovf_rewind_count", None)
            obstacle = getattr(base, "_obstacle_rewind_count", None)
            ovf_now = zeros if ovf is None else ovf.detach()
            obs_now = zeros if obstacle is None else obstacle.detach()
            cri = robot.data.CRI.detach().reshape(n_env, -1).amax(dim=-1)
            history.append(
                {
                    "q": robot.data.joint_pos.detach().cpu(),
                    "cmd": command.pose_command_b.detach().cpu(),
                    "cri": cri.detach().cpu(),
                    "ep": base.episode_length_buf.detach().cpu(),
                }
            )
            if n_env == 1:
                ep_now = int(base.episode_length_buf[0])
                if hit is None and ep_now == 0:
                    live_frames.clear()
                shot = base.render()
                if shot is not None and float(np.asarray(shot).mean()) > 0.0:
                    live_frames.append(np.array(shot, copy=True))
            cri_up = ovf_now > prev_ovf
            box_up = obs_now > prev_obs
            # The first steps are spawn overlaps. A rollback video needs the arm to have moved.
            moved = base.episode_length_buf >= 8
            fresh = (cri_up | box_up) & moved
            if hit is None and bool(fresh.any()):
                index = int(fresh.nonzero(as_tuple=False).flatten()[0])
                kind = []
                if bool(cri_up[index]):
                    kind.append("cri")
                if bool(box_up[index]):
                    kind.append("box")
                hit = {
                    "step": step,
                    "env": index,
                    "kind": "+".join(kind),
                    "cri": float(cri[index]),
                    "remain": after,
                }
                print(
                    f"[REWIND-SEEK] hit step={step} env={index} kind={hit['kind']} cri={hit['cri']:.4f}",
                    flush=True,
                )
                if live_frames:
                    font = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 42
                    )
                    image = Image.fromarray(live_frames[-1])
                    draw = ImageDraw.Draw(image)
                    text = f"REWIND {hit['kind']}  CRI {hit['cri']:.3f}"
                    bbox = draw.textbbox((0, 0), text, font=font)
                    draw.text(
                        (image.width - (bbox[2] - bbox[0]) - 24, 18),
                        text,
                        font=font,
                        fill=(0, 0, 0),
                    )
                    live_frames[-1] = np.asarray(image)
            elif hit is not None:
                hit["remain"] -= 1
                if hit["remain"] <= 0:
                    break
            prev_ovf = ovf_now.clone()
            prev_obs = obs_now.clone()
            if step % 50 == 0 and hit is None:
                print(
                    f"[REWIND-SEEK] step={step} cri_rewinds={float(ovf_now.sum()):.0f}"
                    f" box_rewinds={float(obs_now.sum()):.0f} max_cri={float(cri.max()):.3f}",
                    flush=True,
                )
        if hit is None:
            print("[REWIND-SEEK] no rewind in the search window", flush=True)
            return
        if n_env == 1 and live_frames:
            os.makedirs(traj_dir, exist_ok=True)
            stem = f"play_{traj_stem}_rewind_{hit['kind']}"
            path = os.path.join(traj_dir, f"{stem}.mp4")
            fps = max(1, int(round(1.0 / dt)))
            imageio.mimsave(path, live_frames, fps=fps, codec="libx264", quality=8)
            print(
                f"[REWIND-SEEK] video={path} frames={len(live_frames)} kind={hit['kind']}"
                f" cri={hit['cri']:.4f}",
                flush=True,
            )
            return
        env_index = hit["env"]
        ep_len = int(history[hit["step"] - 1]["ep"][env_index])
        start = max(0, hit["step"] - ep_len)
        clip = history[start : hit["step"] + after]
        os.makedirs(traj_dir, exist_ok=True)
        stem = f"play_{traj_stem}_rewind_{hit['kind']}"
        path = os.path.join(traj_dir, f"{stem}.mp4")
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 42)
        frames = []
        env_ids = torch.tensor([0], device=device)
        origin0 = base.scene.env_origins[0].detach().cpu().numpy()
        cam_eye = origin0 + np.array([1.7, -1.7, 1.2])
        cam_target = origin0 + np.array([0.0, 0.0, 0.5])
        print(f"[REWIND-SEEK] camera eye={cam_eye.tolist()} target={cam_target.tolist()}", flush=True)
        with torch.inference_mode():
            for local, row in enumerate(clip):
                q = row["q"][env_index].to(device=device, dtype=robot.data.joint_pos.dtype).unsqueeze(0)
                qd = torch.zeros_like(q)
                robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
                command.pose_command_b[0] = row["cmd"][env_index].to(
                    device=device, dtype=command.pose_command_b.dtype
                )
                command._update_command()
                cached_xy = getattr(base, "_simpnet_obstacle_xy", None)
                if cached_xy is not None and cached_xy.shape[0] == n_env:
                    cached_xy[0] = float("nan")
                sync_simpnet_obstacle_visuals(base, "ee_pose", robot)
                base.sim.forward()
                if n_env > 1:
                    base.sim.set_camera_view(eye=cam_eye, target=cam_target)
                if local == 0:
                    for _ in range(3):
                        base.sim.render()
                shot = base.render(recompute=True)
                if shot is None:
                    continue
                if local == 0:
                    print(f"[REWIND-SEEK] first frame mean={float(np.asarray(shot).mean()):.2f}", flush=True)
                image = Image.fromarray(np.array(shot, copy=True))
                draw = ImageDraw.Draw(image)
                mark = local == (hit["step"] - 1 - start)
                text = f"CRI {float(row['cri'][env_index]):.3f}"
                if mark:
                    text += f"  REWIND {hit['kind']}"
                bbox = draw.textbbox((0, 0), text, font=font)
                draw.text((image.width - (bbox[2] - bbox[0]) - 24, 18), text, font=font, fill=(0, 0, 0))
                frames.append(np.asarray(image))
        if not frames:
            print("[REWIND-SEEK] render returned no frames", flush=True)
            return
        fps = max(1, int(round(1.0 / dt)))
        imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8)
        csv_path = os.path.join(traj_dir, f"{stem}.csv")
        with open(csv_path, "w", encoding="utf-8") as handle:
            handle.write("step,time_s,max_cri,rewind\n")
            for local, row in enumerate(clip):
                mark = int(local == (hit["step"] - 1 - start))
                handle.write(
                    f"{local},{local * dt:.6f},{float(row['cri'][env_index]):.6f},{mark}\n"
                )
        print(
            f"[REWIND-SEEK] video={path} frames={len(frames)} kind={hit['kind']}"
            f" cri={hit['cri']:.4f} env={env_index}",
            flush=True,
        )

    if hit_check:
        from isaaclab_tasks.manager_based.manipulation.reach.mdp.observations import simpnet_arm_hits_obstacle

        base = env.unwrapped
        steps = int(os.environ.get("SFD_CRI_HIT_STEPS", "144"))
        counts = {key: 0 for key in ("rows", "over", "over_hit", "hit", "over199", "over199_hit")}
        peak = {"all": 0.0, "hit": 0.0}
        term_cfg = next(
            cfg
            for cfg in base.event_manager._mode_term_cfgs["interval"]
            if cfg.func.__name__ == "rewind_arm_on_cri_limit"
        )
        orig_rewind = term_cfg.func

        def _count_before_rewind(env, env_ids, enabled=True):
            asset = env.scene["robot"]
            command = env.command_manager.get_command("ee_pose")
            cri = asset.data.CRI.detach().reshape(asset.data.CRI.shape[0], -1).amax(dim=-1)
            tube = simpnet_arm_hits_obstacle(env, asset, command[:, :2])
            reset = getattr(env, "reset_buf", None)
            live = env.episode_length_buf >= 8
            if reset is not None:
                live = live & ~reset
            if bool(live.any()):
                c = cri[live]
                h = tube[live]
                over = c > 0.96
                over199 = c > 1.99
                counts["rows"] += int(live.sum())
                counts["over"] += int(over.sum())
                counts["over_hit"] += int((over & h).sum())
                counts["hit"] += int(h.sum())
                counts["over199"] += int(over199.sum())
                counts["over199_hit"] += int((over199 & h).sum())
                peak["all"] = max(peak["all"], float(c.max()))
                if bool(h.any()):
                    peak["hit"] = max(peak["hit"], float(c[h].max()))
            return orig_rewind(env, env_ids, enabled=enabled)

        term_cfg.func = _count_before_rewind
        obs = env.get_observations()
        for step in range(1, steps + 1):
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if hasattr(policy, "reset"):
                    policy.reset(dones)
            if step % 48 == 0:
                print(
                    f"[CRI-HIT] step={step} rows={counts['rows']} over96={counts['over']}"
                    f" over_and_tube={counts['over_hit']} tube={counts['hit']}"
                    f" peak={peak['all']:.3f}",
                    flush=True,
                )
        over = counts["over"]
        hit = counts["hit"]
        print(
            "[CRI-HIT] done"
            f" steps={steps}"
            f" rows={counts['rows']}"
            f" cri>0.96={over}"
            f" of_which_tube={counts['over_hit']}"
            f" tube={hit}"
            f" tube_and_cri>0.96={counts['over_hit']}"
            f" cri>1.99={counts['over199']}"
            f" of_which_tube={counts['over199_hit']}"
            f" peak_cri={peak['all']:.4f}"
            f" peak_cri_on_tube={peak['hit']:.4f}",
            flush=True,
        )
        env.close()
        return

    def _record_filtered_ovf_clips() -> None:
        """Film several envs whose realized joint CRI exceeds 0.96."""
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        from isaaclab_tasks.manager_based.manipulation.reach.mdp.observations import (
            sync_simpnet_obstacle_visuals,
        )

        nonlocal obs
        base = env.unwrapped
        robot = base.scene["robot"]
        command = base.command_manager.get_term("ee_pose")
        n_env = base.num_envs
        device = robot.device

        def _render_saved_clips(clips: list[dict], fps: int) -> None:
            """Replay stored poses on this scene. The scene must be a single env."""
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 42)
            camera = getattr(base, "viewport_camera_controller", None)
            if camera is not None:
                camera.update_view_location(eye=(2.8, 2.8, 2.0), lookat=(0.0, 0.0, 0.2))

            def _show_recorded_env(_event):
                if not getattr(command, "robot", None) or not command.robot.is_initialized:
                    return
                if hasattr(command, "goal_pose_visualizer"):
                    command.goal_pose_visualizer.visualize(
                        command.pose_command_w[:1, :3], command.pose_command_w[:1, 3:]
                    )
                if hasattr(command, "current_pose_visualizer"):
                    body_pose_w = command.robot.data.body_state_w[:1, command.body_idx]
                    command.current_pose_visualizer.visualize(body_pose_w[:, :3], body_pose_w[:, 3:7])

            command._debug_vis_callback = _show_recorded_env
            os.makedirs(traj_dir, exist_ok=True)

            def _shot_ready(shot_arr: np.ndarray | None) -> bool:
                # Wait until the ground grid is actually drawn. A flat dark plane
                # and the first black frames both fail this.
                if shot_arr is None or shot_arr.size == 0 or shot_arr.ndim != 3:
                    return False
                floor = shot_arr[500:700, 50:450].mean(axis=2)
                return float(shot_arr.mean()) > 40.0 and float(floor.std()) > 8.0

            from pxr import Gf

            tint = base.sim.stage.GetAttributeAtPath(
                "/World/defaultGroundPlane/Looks/theGrid/Shader.inputs:diffuse_tint"
            )
            if tint.IsValid():
                tint.Set(Gf.Vec3f(0.42, 0.42, 0.42))
            with torch.inference_mode():
                shot_arr = None
                for _ in range(60):
                    base.sim.render()
                    shot = base.render(recompute=True)
                    shot_arr = None if shot is None else np.array(shot, copy=True)
                    if _shot_ready(shot_arr):
                        break
                ground_ready = _shot_ready(shot_arr)
                floor_std = (
                    float(shot_arr[500:700, 50:450].mean(axis=2).std())
                    if shot_arr is not None and shot_arr.ndim == 3
                    else float("nan")
                )
                print(
                    f"[FILTERED-OVF] warmup mean="
                    f"{float(shot_arr.mean()) if shot_arr is not None else float('nan'):.1f}"
                    f" floor_std={floor_std:.1f} ground={ground_ready}",
                    flush=True,
                )
                for clip in clips:
                    frames = []
                    q_seq = clip["q"]
                    cmd_seq = clip["cmd"]
                    cri_seq = clip["cri_trace"]
                    start = int(clip["start"])
                    for local in range(q_seq.shape[0]):
                        q = q_seq[local].to(device=device, dtype=robot.data.joint_pos.dtype).unsqueeze(0)
                        qd = torch.zeros_like(q)
                        robot.write_joint_state_to_sim(q, qd)
                        robot.set_joint_position_target(q)
                        robot.set_joint_velocity_target(qd)
                        command.pose_command_b[0] = cmd_seq[local].to(
                            device=device, dtype=command.pose_command_b.dtype
                        )
                        command._update_command()
                        cached_xy = getattr(base, "_simpnet_obstacle_xy", None)
                        if cached_xy is not None and cached_xy.shape[0] == n_env:
                            cached_xy[0] = float("nan")
                        sync_simpnet_obstacle_visuals(base, "ee_pose", robot)
                        base.sim.forward()
                        robot.update(dt)
                        base.sim.render()
                        shot = base.render(recompute=True)
                        shot_arr = None if shot is None else np.array(shot, copy=True)
                        if shot_arr is None or float(shot_arr.mean()) < 1.0:
                            continue
                        image = Image.fromarray(shot_arr)
                        draw = ImageDraw.Draw(image)
                        text = f"step {start + local}\nCRI {float(cri_seq[local]):.3f}"
                        x, y = 28, 22
                        for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                            draw.text((x + dx, y + dy), text, font=font, fill=(0, 0, 0))
                        draw.text((x, y), text, font=font, fill=(255, 255, 255))
                        frames.append(np.asarray(image))
                    if not frames:
                        print(f"[FILTERED-OVF] clip {clip['rank']} had no frames", flush=True)
                        continue
                    path = os.path.join(
                        traj_dir,
                        f"filtered_ovf_{clip['rank']}_env{clip['env']}_step{clip['step']}.mp4",
                    )
                    imageio.mimsave(path, frames, fps=fps, codec="libx264", quality=8)
                    print(
                        f"[FILTERED-OVF] video={path} frames={len(frames)} cri={clip['cri']:.4f}",
                        flush=True,
                    )

        replay_path = os.environ.get("SFD_PLAY_OVF_REPLAY", "").strip()
        if replay_path:
            payload = torch.load(replay_path, map_location="cpu", weights_only=False)
            print(f"[FILTERED-OVF] replay {replay_path} envs={n_env}", flush=True)
            _render_saved_clips(payload["clips"], max(1, int(round(1.0 / float(payload["dt"])))))
            return

        want = max(1, int(os.environ.get("SFD_PLAY_REWIND_COUNT", "4")))
        max_steps = int(os.environ.get("SFD_PLAY_REWIND_STEPS", "480"))
        after = int(os.environ.get("SFD_PLAY_REWIND_AFTER", "30"))
        history: list[dict] = []
        hits: list[dict] = []
        seen: set[int] = set()
        tail = None
        new_policy = version.parse(installed_version) >= version.parse("4.0.0")
        print(f"[FILTERED-OVF] envs={n_env} want={want} max_steps={max_steps}", flush=True)
        for step in range(1, max_steps + 1):
            # Pose before this command. A rollback inside the step puts the arm
            # back at the spawn, so the clip has to keep this earlier pose.
            history.append(
                {
                    "q": robot.data.joint_pos.detach().cpu(),
                    "cmd": command.pose_command_b.detach().cpu(),
                    "ep": base.episode_length_buf.detach().cpu(),
                    "cri": torch.zeros(n_env),
                }
            )
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if new_policy:
                    policy.reset(dones)
                else:
                    policy_nn.reset(dones)
            realized = getattr(base, "_filtered_cri_realized_peak", None)
            flag = getattr(base, "_filtered_cri_over_limit", None)
            moved = history[-1]["ep"] >= 8
            peak = None
            fresh = torch.zeros(n_env, dtype=torch.bool, device="cpu")
            if (
                isinstance(flag, torch.Tensor)
                and isinstance(realized, torch.Tensor)
                and flag.shape[0] == n_env
                and realized.reshape(-1).shape[0] == n_env
            ):
                peak = realized.detach().reshape(-1).cpu()
                history[-1]["cri"] = peak.clone()
                fresh = flag.detach().reshape(-1).cpu().to(dtype=torch.bool) & moved & (peak > 0.96)
            for index in fresh.nonzero(as_tuple=False).flatten().tolist():
                if index in seen or len(hits) >= want:
                    continue
                seen.add(index)
                hits.append(
                    {
                        "step": step,
                        "env": int(index),
                        "cri": float(peak[index]),
                    }
                )
                print(
                    f"[FILTERED-OVF] hit {len(hits)}/{want} step={step} env={index}"
                    f" cri={float(peak[index]):.4f}",
                    flush=True,
                )
            if len(hits) >= want and tail is None:
                tail = after
            elif tail is not None:
                tail -= 1
                if tail <= 0:
                    break
            if step % 50 == 0 and len(hits) < want:
                n_flag = int(fresh.sum()) if isinstance(fresh, torch.Tensor) else 0
                print(
                    f"[FILTERED-OVF] step={step} hits={len(hits)} fresh={n_flag}"
                    f" max_cri={float(peak.max()) if isinstance(peak, torch.Tensor) else float('nan'):.3f}",
                    flush=True,
                )
        if not hits:
            print("[FILTERED-OVF] no realized-CRI overflow in the search window", flush=True)
            return
        os.makedirs(traj_dir, exist_ok=True)
        clips = []
        for rank, hit in enumerate(hits, start=1):
            env_index = hit["env"]
            ep_len = int(history[hit["step"] - 1]["ep"][env_index])
            start = max(0, hit["step"] - max(ep_len, 1))
            end = min(len(history), hit["step"] + after)
            clip = history[start:end]
            clips.append(
                {
                    "rank": rank,
                    "env": env_index,
                    "step": hit["step"],
                    "cri": hit["cri"],
                    "start": start,
                    "q": torch.stack([row["q"][env_index] for row in clip]),
                    "cmd": torch.stack([row["cmd"][env_index] for row in clip]),
                    "cri_trace": torch.tensor([float(row["cri"][env_index]) for row in clip]),
                }
            )
        save_path = os.path.join(traj_dir, "filtered_ovf_clips.pt")
        torch.save({"dt": float(dt), "clips": clips}, save_path)
        print(f"[FILTERED-OVF] saved {save_path} clips={len(clips)}", flush=True)
        if n_env == 1:
            _render_saved_clips(clips, max(1, int(round(1.0 / dt))))

    if rewind_seek and os.environ.get("SFD_PLAY_FILTERED_OVF") == "1":
        _record_filtered_ovf_clips()
        env.close()
        return
    elif rewind_seek:
        _record_first_rewind()
        env.close()
        return

    same_starts_path = os.environ.get("SFD_PLAY_SAME_STARTS", "").strip()
    if same_starts_path:
        _play_same_starts(env, policy, dt, same_starts_path, traj_dir, traj_stem)
        env.close()
        return

    # Headless rollback tally. One step is one env. An episode counts when it ends.
    rewind_stats = os.environ.get("SFD_PLAY_REWIND_STATS") == "1"
    rewind_events = 0
    rewind_env_steps = 0
    rewind_ep_done = 0
    rewind_ep_hit = 0
    rewind_ep_sum = 0.0
    rewind_ep_count = None
    rewind_limit = int(os.environ.get("SFD_PLAY_REWIND_STEPS", "0") or "0")

    # Command versus the joint state at the end of the control interval, before rollback.
    track_stats = os.environ.get("SFD_PLAY_TRACK_STATS") == "1"
    track = None
    if track_stats:
        arm = env.unwrapped.action_manager.get_term("arm_action")
        robot = env.unwrapped.scene["robot"]
        decimation = int(env.unwrapped.cfg.decimation)
        control_dt = float(env.unwrapped.step_dt)
        joint_ids = arm._joint_ids
        joint_names = list(arm._joint_names)
        track = {
            "q0": None,
            "vel_abs": torch.zeros(len(joint_names), device=env.unwrapped.device),
            "pos_abs": torch.zeros(len(joint_names), device=env.unwrapped.device),
            "vel_max": torch.zeros(len(joint_names), device=env.unwrapped.device),
            "pos_max": torch.zeros(len(joint_names), device=env.unwrapped.device),
            "cmd_abs": torch.zeros(len(joint_names), device=env.unwrapped.device),
            "n": 0,
            "vel_within": 0,
            "samples": 0,
        }
        for act_name, actuator in robot.actuators.items():
            limits = actuator.effort_limit_sim
            limit_row = limits[0].detach().cpu().tolist() if isinstance(limits, torch.Tensor) else limits
            speeds = actuator.velocity_limit_sim
            speed_row = speeds[0].detach().cpu().tolist() if isinstance(speeds, torch.Tensor) else speeds
            print(
                f"[TRACK] actuator {act_name} joints={list(actuator.joint_names)} "
                f"effort={limit_row} speed={speed_row}",
                flush=True,
            )
        orig_update = env.unwrapped.scene.update
        orig_apply = arm.apply_actions

        def _track_apply():
            if env.unwrapped._sim_step_counter % decimation == 1:
                track["q0"] = robot.data.joint_pos[:, joint_ids].detach().clone()
            orig_apply()

        def _track_update(dt):
            orig_update(dt)
            if env.unwrapped._sim_step_counter % decimation != 0 or track["q0"] is None:
                return
            q1 = robot.data.joint_pos[:, joint_ids]
            qd1 = robot.data.joint_vel[:, joint_ids]
            cmd = arm._qd_cmd
            vel_err = (qd1 - cmd).abs()
            pos_err = (q1 - (track["q0"] + cmd * control_dt)).abs()
            track["vel_abs"] += vel_err.sum(dim=0)
            track["pos_abs"] += pos_err.sum(dim=0)
            track["vel_max"] = torch.maximum(track["vel_max"], vel_err.amax(dim=0))
            track["pos_max"] = torch.maximum(track["pos_max"], pos_err.amax(dim=0))
            track["cmd_abs"] += cmd.abs().sum(dim=0)
            track["vel_within"] += int((vel_err < 0.05).sum().item())
            track["samples"] += int(vel_err.numel())
            track["n"] += int(q1.shape[0])

        arm.apply_actions = _track_apply
        env.unwrapped.scene.update = _track_update

    if trace_episodes:
        _orig_reset_idx = env.unwrapped._reset_idx

        def _reset_idx_keep_arrival(env_ids, _orig=_orig_reset_idx):
            # Episode reset replaces the arrival pose. Keep that pose when it
            # belongs to the attempt being recorded.
            hit = False
            if isinstance(env_ids, torch.Tensor):
                flat = env_ids.reshape(-1)
                hit = bool((flat == 0).any().item()) if flat.numel() else False
            else:
                hit = 0 in list(env_ids)
            if hit and traj_cri:
                _traj_grab(render=not fail_only)
            return _orig(env_ids)

        env.unwrapped._reset_idx = _reset_idx_keep_arrival

    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        if trace_episodes and not traj_cri:
            with torch.inference_mode():
                _traj_grab(render=not fail_only)
        # run everything in inference mode
        with torch.inference_mode():
            base = env.unwrapped
            cm = getattr(base, "command_manager", None)
            if cm is not None and "ee_pose" in getattr(cm, "active_terms", []):
                cmd = cm.get_command("ee_pose")
                cmd_key = cmd[:, :3].detach()
                changed = last_cmd_key is None or not torch.allclose(cmd_key, last_cmd_key)
                if changed:
                    csv_utils.print_command_targets_from_env(
                        base, "ee_pose", label="play", max_rows=32
                    )
                    last_cmd_key = cmd_key.clone()
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            if rewind_stats:
                flag = getattr(base, "_filtered_cri_over_limit", None)
                if isinstance(flag, torch.Tensor):
                    if rewind_ep_count is None or rewind_ep_count.shape[0] != flag.shape[0]:
                        rewind_ep_count = torch.zeros(flag.shape[0], device=flag.device)
                    hit = flag.reshape(-1).to(dtype=torch.bool)
                    rewind_events += int(hit.sum().item())
                    rewind_env_steps += int(hit.shape[0])
                    rewind_ep_count += hit.to(dtype=rewind_ep_count.dtype)
                    done_mask = dones.reshape(-1).to(dtype=torch.bool)
                    if bool(done_mask.any()):
                        finished = rewind_ep_count[done_mask]
                        rewind_ep_done += int(done_mask.sum().item())
                        rewind_ep_hit += int((finished > 0).sum().item())
                        rewind_ep_sum += float(finished.sum().item())
                        rewind_ep_count[done_mask] = 0
                if rewind_limit > 0:
                    timestep += 1
                    if timestep >= rewind_limit:
                        break
            if cri_log_path:
                cri = base.scene["robot"].data.CRI.detach()
                peak = cri.reshape(cri.shape[0], -1).amax(dim=-1).cpu().tolist()
                cri_rows.append([float(v) for v in peak])
            if motion_path:
                _motion_sample(base, timestep * dt + dt, 1)
            # reset recurrent states for episodes that have terminated
            if version.parse(installed_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            else:
                policy_nn.reset(dones)
        if (
            args_cli.video
            or cri_log_path
            or motion_path
            or clip_marks
            or trace_episodes
            or os.environ.get("SFD_CRI_STEP_COMPARE")
        ):
            timestep += 1
            if clip_marks:
                active = [
                    (index, env_index)
                    for index, (mark, env_index, _stem) in enumerate(clip_marks)
                    if mark - clip_before <= timestep <= mark + clip_after
                ]
                if active:
                    import numpy as np

                    cam = base.viewport_camera_controller
                    focus = active[0][1]
                    if focus != clip_cam_env:
                        cam.default_cam_eye = np.array([1.8, -1.8, 1.15])
                        cam.default_cam_lookat = np.array([0.0, 0.0, 0.45])
                        cam.cfg.env_index = focus
                        cam.update_view_to_asset_root("robot")
                        clip_cam_env = focus
                    else:
                        cam.update_view_to_asset_root("robot")
                    frame = base.render()
                    if frame is not None:
                        for index, env_index in active:
                            clip_frames[index].append(_stamp_cri(frame, env_index))
                    for index, (mark, _env_index, _stem) in enumerate(clip_marks):
                        if timestep >= mark + clip_after:
                            _write_clip(index)
            # Clips stop at the last window. A logged play stops at video_length
            # even when the viewport recorder is off.
            if clip_marks and timestep >= clip_end:
                break
            if trace_episodes:
                count = getattr(base, "_ovf_rewind_count", None)
                if isinstance(count, torch.Tensor) and count.numel() > 0:
                    now = float(count.reshape(-1)[0].item())
                    if now > rewind_seen + 0.5:
                        gained = int(round(now - rewind_seen))
                        attempt_rewinds += gained
                        rewind_seen = now
                        _traj_clear()
                        print(
                            f"[INFO] Rewind at step {timestep}, later samples are the attempt",
                            flush=True,
                        )
                reached_now = False if hold_reach else _sample_reached()
                ended = reached_now or _done_flag(dones) or len(traj_cri) >= 600
                if ended:
                    if hold_reach:
                        timed_out = not any(
                            ((row[0] - row[3]) ** 2 + (row[1] - row[4]) ** 2 + (row[2] - row[5]) ** 2) ** 0.5
                            <= 0.05
                            and row[6] <= 0.05
                            for row in traj_ee
                        )
                    else:
                        timed_out = False if reached_now else bool(base.termination_manager.time_outs[0].item())
                    if fail_only and not timed_out:
                        fail_seen += 1
                        if fail_seen % 25 == 0:
                            print(f"[INFO] Fail search skipped {fail_seen} reaches", flush=True)
                        _traj_clear()
                        attempt_rewinds = 0
                        if fail_seen >= fail_limit:
                            print(f"[INFO] No timeout in {fail_limit} episodes", flush=True)
                            break
                    else:
                        if fail_only:
                            print(
                                f"[INFO] Timeout after {fail_seen} reaches, steps={len(traj_q)}",
                                flush=True,
                            )
                            with torch.inference_mode():
                                _render_saved_motion()
                        if not traj_cri:
                            with torch.inference_mode():
                                _traj_grab(render=not fail_only)
                        reached = _done_flag(dones) and not timed_out
                        _traj_flush(failed=not reached)
                        if len(traj_episodes) >= trace_episodes:
                            break
                else:
                    with torch.inference_mode():
                        _traj_grab(render=not fail_only)
            elif not clip_marks and timestep >= args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if rewind_stats and rewind_env_steps > 0:
        step_rate = rewind_events / rewind_env_steps
        ep_rate = (rewind_ep_hit / rewind_ep_done) if rewind_ep_done else float("nan")
        ep_mean = (rewind_ep_sum / rewind_ep_done) if rewind_ep_done else float("nan")
        print(
            "[REWIND-STATS]"
            f" steps={rewind_env_steps}"
            f" rewind_steps={rewind_events}"
            f" step_rate={step_rate:.6f}"
            f" episodes={rewind_ep_done}"
            f" episodes_with_rewind={rewind_ep_hit}"
            f" episode_rate={ep_rate:.6f}"
            f" rewinds_per_episode={ep_mean:.4f}",
            flush=True,
        )
    if track_stats and track is not None and track["n"] > 0:
        n = float(track["n"])
        vel = (track["vel_abs"] / n).detach().cpu().tolist()
        pos = (track["pos_abs"] / n).detach().cpu().tolist()
        vel_max = track["vel_max"].detach().cpu().tolist()
        pos_max = track["pos_max"].detach().cpu().tolist()
        cmd = (track["cmd_abs"] / n).detach().cpu().tolist()
        within = track["vel_within"] / track["samples"] if track["samples"] else float("nan")
        print(
            "[TRACK-STATS]"
            f" steps={track['n']}"
            f" control_dt={control_dt:.6f}"
            f" vel_within_0.05={within:.6f}"
            f" max_|qd-cmd|={max(vel_max):.5f}"
            f" max_|q-(q0+cmd*dt)|={max(pos_max):.6f}",
            flush=True,
        )
        for name, vel_i, pos_i, vel_m, pos_m, cmd_i in zip(joint_names, vel, pos, vel_max, pos_max, cmd):
            print(
                f"[TRACK] {name} mean_|qd-cmd|={vel_i:.5f} rad/s"
                f" max_|qd-cmd|={vel_m:.5f}"
                f" mean_|cmd|={cmd_i:.5f}"
                f" mean_|q-(q0+cmd*dt)|={pos_i:.6f} rad"
                f" max_|q-(q0+cmd*dt)|={pos_m:.6f}",
                flush=True,
            )
    if cri_log_path and cri_rows:
        os.makedirs(os.path.dirname(cri_log_path) or ".", exist_ok=True)
        with open(cri_log_path, "w", encoding="utf-8") as handle:
            n_env = len(cri_rows[0])
            handle.write("step,time_s," + ",".join(f"env{i}_max_cri" for i in range(n_env)) + "\n")
            for step, row in enumerate(cri_rows, start=1):
                handle.write(f"{step},{step * dt:.6f}," + ",".join(f"{v:.6f}" for v in row) + "\n")
        print(f"[INFO] Max CRI trace written: {cri_log_path}  steps={len(cri_rows)}")
    if traj_episodes:
        os.makedirs(traj_dir, exist_ok=True)
        cri_csv = os.path.join(traj_dir, f"play_{traj_stem}_max_cri.csv")
        with open(cri_csv, "w", encoding="utf-8") as handle:
            handle.write("episode,step,time_s,max_cri\n")
            for episode, series in enumerate(traj_episodes, start=1):
                for step, value in enumerate(series):
                    handle.write(f"{episode},{step},{step * dt:.6f},{value:.6f}\n")
        print(f"[INFO] Max CRI traces written: {cri_csv}  episodes={len(traj_episodes)}")
        sim_csv = os.path.join(traj_dir, f"play_{traj_stem}_sim_cri.csv")
        with open(sim_csv, "w", encoding="utf-8") as handle:
            handle.write("episode,step,time_s,filter_cri,sim_cri\n")
            for episode, (filt, sim) in enumerate(zip(traj_episodes, traj_sim_episodes), start=1):
                for step, (filt_v, sim_v) in enumerate(zip(filt, sim)):
                    handle.write(f"{episode},{step},{step * dt:.6f},{filt_v:.6f},{sim_v:.6f}\n")
        print(f"[INFO] Filter and sim CRI traces written: {sim_csv}  episodes={len(traj_sim_episodes)}")
        qd_csv = os.path.join(traj_dir, f"play_{traj_stem}_joint_vel.csv")
        with open(qd_csv, "w", encoding="utf-8") as handle:
            handle.write("episode,step,time_s," + ",".join(traj_joint_names) + "\n")
            for episode, series in enumerate(traj_qd_episodes, start=1):
                for step, row in enumerate(series):
                    vals = ",".join(f"{v:.6f}" for v in row)
                    handle.write(f"{episode},{step},{step * dt:.6f},{vals}\n")
        print(f"[INFO] Joint velocity traces written: {qd_csv}  episodes={len(traj_qd_episodes)}")
        ee_csv = os.path.join(traj_dir, f"play_{traj_stem}_ee.csv")
        with open(ee_csv, "w", encoding="utf-8") as handle:
            handle.write("episode,step,time_s,ee_x,ee_y,ee_z,goal_x,goal_y,goal_z,angle_rad\n")
            for episode, series in enumerate(traj_ee_episodes, start=1):
                for step, row in enumerate(series):
                    vals = ",".join(f"{v:.6f}" for v in row)
                    handle.write(f"{episode},{step},{step * dt:.6f},{vals}\n")
        print(f"[INFO] EE traces written: {ee_csv}  episodes={len(traj_ee_episodes)}")
        result_csv = os.path.join(traj_dir, f"play_{traj_stem}_result.csv")
        with open(result_csv, "w", encoding="utf-8") as handle:
            handle.write("episode,result,rewinds,steps\n")
            for episode, (result, rewinds, series) in enumerate(
                zip(traj_results, traj_rewind_counts, traj_episodes), start=1
            ):
                handle.write(f"{episode},{result},{rewinds},{max(len(series) - 1, 0)}\n")
        print(f"[INFO] Attempt results written: {result_csv}", flush=True)
        for episode, (cri_series, qd_series) in enumerate(zip(traj_episodes, traj_qd_episodes), start=1):
            mid_zero = [
                step
                for step, (cri_value, qd_row) in enumerate(zip(cri_series, qd_series))
                if step > 0 and abs(cri_value) <= 1.0e-8 and all(abs(v) <= 1.0e-8 for v in qd_row)
            ]
            print(
                f"[INFO] CRI trace episode {episode}: steps={len(cri_series)} "
                f"mid_zero={len(mid_zero)} steps={mid_zero}",
                flush=True,
            )
    if motion_path and motion_rows:
        os.makedirs(os.path.dirname(motion_path) or ".", exist_ok=True)
        if len(motion_rows) > 1:
            last_t, last_q, _last_qd, _last_section = motion_rows[-1]
            motion_rows[-1] = (last_t, last_q, [0.0] * len(last_q), 0)
        with open(motion_path, "w", encoding="utf-8") as handle:
            for time_s, q, qd, section in motion_rows:
                cols = [f"{time_s:.10g}"] + [f"{v:.16g}" for v in q] + [f"{v:.16g}" for v in qd] + [str(section)]
                handle.write("\t".join(cols) + "\n")
        print(f"[INFO] Motion file written: {motion_path}  rows={len(motion_rows)}")
    if clip_marks:
        for index in range(len(clip_marks)):
            _write_clip(index)
        cam = getattr(env.unwrapped, "viewport_camera_controller", None)
        if cam is not None:
            cam.update_view_to_world()
    # close the simulator (flushes RecordVideo)
    env.close()
    if args_cli.video:
        print(f"[INFO] Play video written under: {video_dir}")


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
