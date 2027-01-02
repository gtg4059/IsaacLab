# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with a masked behavior-cloning error on the spline command.

The expert group carries the current arm state, the path targets
``q``, ``qd``, ``qdd``, ``tau``, a mask, a hold flag, the
inverse-dynamics mass and bias, the leaked delayed-angle integral,
the path index, the angle-target sample, the episode elapsed time, and
the spline duration. On both plants the path loss matches the joint
angle ``q``.
The path loss is the joint L2 from the one-step predicted pose to the
nearest spline sample. The ee_link term is ``1 - exp(-pos / σ) *
exp(-ang / σ)`` with ``σ = 0.1 / -ln(0.9)``. At the reach gates
0.05 m and 0.05 rad the raw loss is 0.1. That term is scaled to
``expert_bc_ee_gain`` of the behavior-cloning sum. The time lag is multiplied by
``expert_bc_time_gain``. On the path the ee_link target
is the nearest spline sample. After the path the joint hold is off and
the ee_link target is the pose of ``q_reach``. A late arm whose packed
target is already ``q_reach`` keeps that ee_link hold. On the path the speed loss is the per-joint shortfall of
the signed ``qd_end`` below the nearest-sample table ``qd``, and only
while the current pose is within ``PATH_ON_GATE`` of that path. A faster
command in the same direction pays 0. After the path, while the joint
gap to ``q_reach`` is above 0.05 rad, the speed loss is the shortfall of
the speed toward ``q_reach`` below the remaining-distance floor. Inside
that 0.05 rad gap the speed floor turns off and a joint speed above
``NEAR_REACH_SPEED`` pays. The time loss is the path-progress lag of that
predicted pose behind a clock that runs at ``TIME_SCALE`` of the spline
duration. The lag is multiplied by ``TIME_GAIN`` so a short-path delay
pays more than the ``is_alive`` cost of the same seconds. The clock is
episode elapsed time. An OVF peak above the termination line ends the
episode. The actor and the critic do not read the expert group.

When the expert weight is below 1, a reach and a timeout both enter the
path loss, the ee_link loss, the time loss, and the speed loss. An OVF
end stays out of those four losses. That episode enters the OVF loss:
a step whose command CRI is above 0.96 pays while the actor still
repeats that command, and the pay falls as the actor leaves it. An OVF
end at or before 1.0 s pays 2 times that term. Steps of an episode that
is still running wait until that episode ends. When the expert weight
is 1, every collected trajectory enters the behavior-cloning loss. The
reward losses stay in the update.

Each update also logs ``expert_bc_ratio``, the median time multiple of
those BC trajectories versus the spline. A reach uses duration / spline
duration. A timeout uses duration / (path progress × spline duration),
the implied time to finish at the observed pace. The ratio is 1 when the
trajectory matches the spline time. A ratio below 1 is faster than the
spline. ``expert_bc_time`` stays the path-progress lag. ``expert_bc_ee``
is the scaled ee_link term. ``expert_bc_ee_share`` is that term divided
by the path, ee_link, time, and speed sum. ``expert_bc_ovf`` is the OVF
term added after that share. ``OVF_BC_GAIN`` is 1. An early OVF step
pays at most 2.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.algorithms.ppo import PPO

from isaaclab_tasks.manager_based.manipulation.reach.mdp.spline_expert import (
    EXPERT_ELAPSED_INDEX,
    EXPERT_HOLD_INDEX,
    EXPERT_MASK_INDEX,
    EXPERT_OBS_WIDTH,
    EXPERT_PATH_INDEX,
    EXPERT_SPLINE_TIME_INDEX,
)
from isaaclab_tasks.manager_based.manipulation.reach.mdp.ur10_analytical_ik import ur10_ee_pose

# Clock faster than the spline. 0.85 asks the pose to finish in 85% of spline time.
TIME_SCALE = 0.85
# Softmax temperature of path progress, in rad.
TIME_PROGRESS_TAU = 0.08
# Short-path delay on 16-33-57 / 18000: ratio 1.967, delay 2.519 s, is_alive 5.04.
# A pose that is still at progress 0.5 when the fast clock is at 1.0 pays TIME_GAIN * 0.5.
# 16 * 0.5 = 8, above that is_alive cost.
TIME_GAIN = 4.0
# Hold-late gap, in rad. Above this gap the remaining-distance speed floor stays on.
HOLD_REACH_GAP = 0.05
# Packed target this close to q_reach is the hold command, including hold-late.
HOLD_TARGET_ATOL = 1.0e-4
# Current pose farther than this joint L2 from the path pays no speed floor.
PATH_ON_GATE = 0.10
# Inside HOLD_REACH_GAP the reach gate wants a slow arm. Joint speed above this pays.
NEAR_REACH_SPEED = 0.20
# Speed shortfall is rad/s. Gain 0.25 keeps a 0.5 rad/s shortfall below a 0.5 rad path error.
SPEED_GAIN = 0.25
# Reach position gate, in m.
REACH_POS_GATE = 0.05
# Reach orientation gate, in rad.
REACH_ANG_GATE = 0.05
# Raw ee_link loss when both errors sit on the reach gates.
EE_GATE_LOSS = 0.1
# 1/e widths. exp(-(0.05 + 0.05) / std) = 0.9, so the gate loss is 0.1.
EE_POS_STD = (REACH_POS_GATE + REACH_ANG_GATE) / (-math.log(1.0 - EE_GATE_LOSS))
EE_ANG_STD = EE_POS_STD
# Share of the behavior-cloning sum assigned to the ee_link term.
# The live values are ``command.cfg.expert_bc_time_gain`` and
# ``command.cfg.expert_bc_ee_gain``. These constants are the fallback.
EE_BC_SHARE = 0.30
# Soft line of the OVF behavior-cloning term. Below this CRI the step pays 0.
OVF_BC_LINE = 0.96
# Hard OVF line. The excess from OVF_BC_LINE to this line is scaled to 1.
OVF_BC_LIMIT = 1.2
# rad/s. A command this far from the collected OVF command keeps 1/e of the pay.
OVF_BC_STD = 0.5
# An OVF end at or before this episode time pays OVF_BC_EARLY_SCALE.
OVF_BC_EARLY_S = 1.0
OVF_BC_EARLY_SCALE = 2.0
# Multiplies the OVF term before it joins the behavior-cloning sum.
# Run 20-41-14 used gain 13. From step 27183 the penalty locked at -2.50,
# the early-OVF ceiling -40 / 16 s, and expert_bc_ovf locked at 26 = 13 * 2.
# Gain 1 keeps that ceiling at 2, beside the healthy BC sum near 3.2.
OVF_BC_GAIN = 1.0


def reached_trajectory_step_mask(
    pending_len: torch.Tensor, reached: torch.Tensor, max_steps: int
) -> torch.Tensor:
    """True at ``[step, env]`` when that env reached and the step is still pending."""
    step = torch.arange(max_steps, device=pending_len.device)
    return (step.unsqueeze(1) < pending_len.unsqueeze(0)) & reached.unsqueeze(0)


def all_rollout_bc_when_lambda_one(lam: float) -> bool:
    """True when the expert weight is 1 and BC uses every collected step."""
    return float(lam) >= 1.0


def bc_trajectory_time_ratio(
    duration: torch.Tensor,
    spline_time: torch.Tensor,
    progress: torch.Tensor,
    finished: torch.Tensor,
) -> torch.Tensor:
    """Time multiple of a BC trajectory versus its spline.

    A finished reach uses ``duration / spline_time``. A timeout uses
    ``duration / (progress * spline_time)``, the implied time to finish
    at the observed pace. Progress is clamped above 0 so a timeout that
    never left the start stays a large ratio.
    """
    pace = torch.where(finished, torch.ones_like(progress), progress.clamp(min=1.0e-3, max=1.0))
    return duration / (pace * spline_time.clamp(min=1.0e-6))


def median_or_nan(chunks: list[torch.Tensor]) -> float:
    """Median of concatenated ratio tensors, or NaN when the list is empty."""
    if not chunks:
        return float("nan")
    values = torch.cat([chunk.reshape(-1) for chunk in chunks])
    if values.numel() == 0:
        return float("nan")
    return float(values.median())


class ExpertPPO(PPO):
    """PPO update plus the spline command loss, then the reach-angle hold."""

    spline_command = None

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        """Record the PPO step, then keep the episode for a later reach check."""
        step_obs = self.transition.observations
        step_action = self.transition.actions
        super().process_env_step(obs, rewards, dones, extras)
        if step_obs is not None:
            self._gate_expert_bc(step_obs, dones, step_action)

    def update(self) -> dict[str, float]:  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_bc_loss = 0.0
        mean_bc_path = 0.0
        mean_bc_ee = 0.0
        mean_bc_ee_share = 0.0
        mean_bc_time = 0.0
        mean_bc_speed = 0.0
        mean_bc_ovf = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        lam, ratio = self._expert_lambda()
        if all_rollout_bc_when_lambda_one(lam):
            bc_obs = self._all_rollout_bc_obs()
            timeout_obs = None
        else:
            bc_obs = self._reached_bc_obs()
            timeout_obs = self._timeout_bc_obs()
        ovf_obs, ovf_action, ovf_cri, ovf_scale = self._ovf_bc_batch()
        bc_steps = 0 if bc_obs is None else int(bc_obs.batch_size[0])
        if timeout_obs is not None:
            bc_steps += int(timeout_obs.batch_size[0])
        if ovf_obs is not None:
            bc_steps += int(ovf_obs.batch_size[0])

        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                batch.observations, batch.actions = data_augmentation_func(
                    env=self.symmetry["_env"],
                    obs=batch.observations,
                    actions=batch.actions,
                )
                num_aug = int(batch.observations.batch_size[0] / original_batch_size)
                batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
                batch.values = batch.values.repeat(num_aug, 1)
                batch.advantages = batch.advantages.repeat(num_aug, 1)
                batch.returns = batch.returns.repeat(num_aug, 1)

            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio_clip = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio_clip
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio_clip, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
            bc_loss = self._expert_bc_on_reached(
                bc_obs, lam, timeout_obs, ovf_obs, ovf_action, ovf_cri, ovf_scale
            )
            if lam > 0.0:
                loss = loss + lam * bc_loss

            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    batch.observations, _ = data_augmentation_func(
                        obs=batch.observations, actions=None, env=self.symmetry["_env"]
                    )
                mean_actions = self.actor(batch.observations.detach().clone())
                action_mean_orig = mean_actions[:original_batch_size]
                _, actions_mean_symm = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )
                symmetry_loss = torch.nn.functional.mse_loss(
                    mean_actions[original_batch_size:], actions_mean_symm.detach()[original_batch_size:]
                )
                if self.symmetry["use_mirror_loss"]:
                    loss = loss + self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            if self.rnd:
                with torch.no_grad():
                    rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])
                    rnd_state = self.rnd.state_normalizer(rnd_state)
                predicted_embedding = self.rnd.predictor(rnd_state)
                target_embedding = self.rnd.target(rnd_state).detach()
                rnd_loss = torch.nn.functional.mse_loss(predicted_embedding, target_embedding)

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_bc_loss += float(bc_loss.detach())
            mean_bc_path += float(getattr(self, "_last_bc_path", 0.0))
            mean_bc_ee += float(getattr(self, "_last_bc_ee", 0.0))
            mean_bc_ee_share += float(getattr(self, "_last_bc_ee_share", 0.0))
            mean_bc_time += float(getattr(self, "_last_bc_time", 0.0))
            mean_bc_speed += float(getattr(self, "_last_bc_speed", 0.0))
            mean_bc_ovf += float(getattr(self, "_last_bc_ovf", 0.0))
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_bc_loss /= num_updates
        mean_bc_path /= num_updates
        mean_bc_ee /= num_updates
        mean_bc_ee_share /= num_updates
        mean_bc_time /= num_updates
        mean_bc_speed /= num_updates
        mean_bc_ovf /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        self.storage.clear()
        self._bc_ready = []
        self._bc_timeout = []
        self._bc_ovf = []
        self._bc_ovf_action = []
        self._bc_ovf_cri = []
        self._bc_ovf_scale = []
        bc_ratio, bc_ratio_reach = self._bc_time_ratios()
        self._bc_ratio_reach = []
        self._bc_ratio_timeout = []

        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "expert_bc": mean_bc_loss,
            "expert_bc_path": mean_bc_path,
            "expert_bc_ee": mean_bc_ee,
            "expert_bc_ee_share": mean_bc_ee_share,
            "expert_bc_time": mean_bc_time,
            "expert_bc_speed": mean_bc_speed,
            "expert_bc_ovf": mean_bc_ovf,
            "expert_bc_ratio": bc_ratio,
            "expert_bc_ratio_reach": bc_ratio_reach,
            "expert_lambda": lam,
            "expert_ratio": ratio,
            "expert_bc_steps": float(bc_steps),
            "expert_bc_time_gain": self._bc_time_gain(),
            "expert_bc_ee_gain": self._bc_ee_gain(),
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss
        return loss_dict

    def _expert_lambda(self) -> tuple[float, float]:
        command = self.spline_command
        if command is None:
            return 0.0, float("nan")
        return command.refresh_lambda()

    def _bc_time_gain(self) -> float:
        """Time-lag gain from the command cfg, or ``TIME_GAIN``."""
        command = self.spline_command
        cfg = getattr(command, "cfg", None)
        return float(getattr(cfg, "expert_bc_time_gain", TIME_GAIN))

    def _bc_ee_gain(self) -> float:
        """EE share of the BC sum from the command cfg, or ``EE_BC_SHARE``."""
        command = self.spline_command
        cfg = getattr(command, "cfg", None)
        share = float(getattr(cfg, "expert_bc_ee_gain", EE_BC_SHARE))
        if share < 0.0:
            return 0.0
        if share >= 1.0:
            return 1.0 - 1.0e-6
        return share

    def _gate_expert_bc(
        self, step_obs: TensorDict, dones: torch.Tensor, step_action: torch.Tensor | None
    ) -> None:
        """Hold this episode until it reaches, times out, or ends in OVF.

        A reach and a timeout keep the path loss, the time loss, and the
        speed loss. An OVF end keeps the episode for the OVF loss and
        leaves the path losses.
        """
        command = self.spline_command
        if command is None:
            return
        self._ensure_bc_buffers(step_obs)
        self._append_bc_pending(step_obs, step_action)
        reached, timed_out = self._reach_and_timeout(command._env, dones)
        done = dones.to(device=self.device).reshape(-1) > 0
        ovf = self._ovf_end(command._env, done, reached, timed_out)
        failed = timed_out | (done & ~reached)
        if bool(timed_out.any()):
            self._flush_timeout_trajectory(timed_out)
        if bool(ovf.any()):
            self._flush_ovf_trajectory(ovf)
        if bool(failed.any()):
            self._bc_pending_len[failed] = 0
        if bool(reached.any()):
            self._flush_reached_trajectory(reached)

    def _ensure_bc_buffers(self, step_obs: TensorDict) -> None:
        if getattr(self, "_bc_pending", None) is not None:
            return
        env = self.spline_command._env
        max_len = int(env.max_episode_length)
        num_envs = int(step_obs.batch_size[0])
        # Collection runs under inference_mode. clone() turns those zeros into
        # normal tensors so the later BC backward can save them.
        data = {
            key: torch.zeros(max_len, *value.shape, device=self.device, dtype=value.dtype).clone()
            for key, value in step_obs.items()
        }
        self._bc_pending = TensorDict(data, batch_size=[max_len, num_envs], device=self.device)
        self._bc_pending_len = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        self._bc_pending_action = torch.zeros(max_len, num_envs, 6, device=self.device).clone()
        self._bc_pending_cri = torch.zeros(max_len, num_envs, device=self.device).clone()
        self._bc_max_len = max_len
        self._bc_ready: list[TensorDict] = []
        self._bc_timeout: list[TensorDict] = []
        self._bc_ovf: list[TensorDict] = []
        self._bc_ovf_action: list[torch.Tensor] = []
        self._bc_ovf_cri: list[torch.Tensor] = []
        self._bc_ovf_scale: list[torch.Tensor] = []
        self._bc_ratio_reach: list[torch.Tensor] = []
        self._bc_ratio_timeout: list[torch.Tensor] = []

    def _append_bc_pending(self, step_obs: TensorDict, step_action: torch.Tensor | None) -> None:
        pending_len = self._bc_pending_len
        if bool((pending_len >= self._bc_max_len).any()):
            raise RuntimeError("Expert BC trajectory is longer than the episode.")
        env_ids = torch.arange(pending_len.shape[0], device=self.device)
        for key, value in step_obs.items():
            self._bc_pending[key][pending_len, env_ids] = value.to(device=self.device)
        if step_action is not None:
            action = step_action.to(device=self.device)
            if action.shape[-1] != 6:
                raise RuntimeError(f"Expert BC action width is {action.shape[-1]}, expected 6.")
            self._bc_pending_action[pending_len, env_ids] = action
        self._bc_pending_cri[pending_len, env_ids] = self._command_cri_peak()
        self._bc_pending_len = pending_len + 1

    def _command_cri_peak(self) -> torch.Tensor:
        """Peak CRI of the command that just ran. Reset does not clear this cache."""
        env = self.spline_command._env
        peak = getattr(env.scene["robot"].data, "cri_bc_peak", None)
        count = int(env.num_envs)
        if not isinstance(peak, torch.Tensor) or peak.numel() != count:
            return torch.zeros(count, device=self.device)
        return peak.to(device=self.device, dtype=torch.float32).reshape(-1)

    def _ovf_end(
        self, env, done: torch.Tensor, reached: torch.Tensor, timed_out: torch.Tensor
    ) -> torch.Tensor:
        """Done envs whose OVF term fired, excluding a reach and a timeout."""
        ovf = done & ~reached & ~timed_out
        term = getattr(env, "termination_manager", None)
        names = getattr(term, "active_terms", None)
        if term is not None and names is not None and "OVF" in names:
            ovf = ovf & term.get_term("OVF").to(device=self.device).reshape(-1)
        return ovf

    def _reach_and_timeout(self, env, dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        done = dones.to(device=self.device).reshape(-1) > 0
        reached = torch.zeros_like(done)
        timed_out = torch.zeros_like(done)
        term = getattr(env, "termination_manager", None)
        names = getattr(term, "active_terms", None)
        if term is not None and names is not None and "reach_success" in names:
            reached = term.get_term("reach_success").to(device=self.device).reshape(-1) & done
        if term is not None and names is not None and "time_out" in names:
            timed_out = term.get_term("time_out").to(device=self.device).reshape(-1) & done & ~reached
        else:
            timed_out = done & ~reached
        return reached, timed_out

    def _flush_pending(self, done: torch.Tensor, ready: list[TensorDict]) -> None:
        max_steps = int(self._bc_pending_len.max().item())
        if max_steps <= 0:
            self._bc_pending_len[done] = 0
            return
        valid = reached_trajectory_step_mask(self._bc_pending_len, done, max_steps).reshape(-1)
        if not bool(valid.any()):
            self._bc_pending_len[done] = 0
            return
        num_envs = int(self._bc_pending_len.shape[0])
        data = {}
        for key, value in self._bc_pending.items():
            flat = value[:max_steps].reshape(max_steps * num_envs, *value.shape[2:])
            data[key] = flat[valid]
        ready.append(TensorDict(data, batch_size=[int(valid.sum().item())], device=self.device))
        self._bc_pending_len[done] = 0

    def _flush_reached_trajectory(self, reached: torch.Tensor) -> None:
        self._record_bc_time_ratios(reached, finished=True)
        self._flush_pending(reached, self._bc_ready)

    def _flush_timeout_trajectory(self, timed_out: torch.Tensor) -> None:
        self._record_bc_time_ratios(timed_out, finished=False)
        self._flush_pending(timed_out, self._bc_timeout)

    def _flush_ovf_trajectory(self, ovf: torch.Tensor) -> None:
        """Keep the OVF episode's command, CRI, and early scale. The path losses stay off."""
        max_steps = int(self._bc_pending_len.max().item())
        if max_steps <= 0:
            self._bc_pending_len[ovf] = 0
            return
        valid = reached_trajectory_step_mask(self._bc_pending_len, ovf, max_steps)
        if not bool(valid.any()):
            self._bc_pending_len[ovf] = 0
            return
        flat = valid.reshape(-1)
        num_envs = int(self._bc_pending_len.shape[0])
        action = self._bc_pending_action[:max_steps].reshape(max_steps * num_envs, 6)
        cri = self._bc_pending_cri[:max_steps].reshape(max_steps * num_envs)
        scale = self._ovf_env_scale(ovf).unsqueeze(0).expand(max_steps, num_envs).reshape(max_steps * num_envs)
        self._bc_ovf_action.append(action[flat].clone())
        self._bc_ovf_cri.append(cri[flat].clone())
        self._bc_ovf_scale.append(scale[flat].clone())
        self._flush_pending(ovf, self._bc_ovf)

    def _ovf_env_scale(self, ovf: torch.Tensor) -> torch.Tensor:
        """2 when that OVF end is at or before 1.0 s, else 1. Other envs stay 1."""
        scale = torch.ones(ovf.shape[0], device=self.device)
        env_ids = ovf.nonzero(as_tuple=False).flatten()
        if env_ids.numel() == 0:
            return scale
        lengths = self._bc_pending_len[env_ids]
        live = lengths > 0
        if not bool(live.any()):
            return scale
        env_ids = env_ids[live]
        lengths = lengths[live]
        expert = self._bc_pending["expert"][lengths - 1, env_ids]
        elapsed = expert[:, EXPERT_ELAPSED_INDEX] + float(self.spline_command._step_dt)
        early = torch.where(
            elapsed <= OVF_BC_EARLY_S,
            scale.new_tensor(OVF_BC_EARLY_SCALE),
            scale.new_tensor(1.0),
        )
        scale[env_ids] = early
        return scale

    def _record_bc_time_ratios(self, done: torch.Tensor, finished: bool) -> None:
        """Store one time multiple per flushed BC trajectory."""
        pending = getattr(self, "_bc_pending", None)
        command = self.spline_command
        if pending is None or command is None:
            return
        expert = pending.get("expert") if hasattr(pending, "get") else None
        if expert is None:
            return
        env_ids = done.nonzero(as_tuple=False).flatten()
        if env_ids.numel() == 0:
            return
        lengths = self._bc_pending_len[env_ids]
        live_len = lengths > 0
        if not bool(live_len.any()):
            return
        env_ids = env_ids[live_len]
        lengths = lengths[live_len]
        last_expert = expert[lengths - 1, env_ids]
        path = last_expert[:, EXPERT_PATH_INDEX].to(dtype=torch.long)
        spline_time = last_expert[:, EXPERT_SPLINE_TIME_INDEX]
        live = (path >= 0) & (spline_time > 0.0)
        if not bool(live.any()):
            return
        last_expert = last_expert[live]
        path = path[live]
        spline_time = spline_time[live]
        duration = lengths[live].to(dtype=spline_time.dtype) * float(command._step_dt)
        if finished:
            progress = torch.ones_like(duration)
            done_flag = torch.ones(duration.shape[0], device=duration.device, dtype=torch.bool)
        else:
            progress = self._timeout_path_progress(command, last_expert[:, 0:6], path)
            done_flag = torch.zeros(duration.shape[0], device=duration.device, dtype=torch.bool)
        ratio = bc_trajectory_time_ratio(duration, spline_time, progress, done_flag).detach()
        if finished:
            self._bc_ratio_reach.append(ratio)
        else:
            self._bc_ratio_timeout.append(ratio)

    def _timeout_path_progress(self, command, q: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
        """Nearest-sample path progress of the last timeout pose, from 0 to 1."""
        if getattr(command, "_q", None) is None:
            return torch.zeros(q.shape[0], device=q.device, dtype=q.dtype)
        path_safe = path.clamp(min=0)
        length = command._lengths[path_safe]
        nearest, _ = command._nearest_pose(path_safe, q, length)
        return nearest.to(dtype=q.dtype) / length.to(dtype=q.dtype).clamp(min=1)

    def _bc_time_ratios(self) -> tuple[float, float]:
        """Median BC time multiple, all flushed trajectories and reach only."""
        reach = getattr(self, "_bc_ratio_reach", [])
        timeout = getattr(self, "_bc_ratio_timeout", [])
        return median_or_nan(reach + timeout), median_or_nan(reach)

    def _all_rollout_bc_obs(self) -> TensorDict | None:
        """Every step in this collection, including timeout and unfinished episodes."""
        observations = getattr(self.storage, "observations", None)
        if observations is None:
            return None
        return observations.flatten(0, 1)

    def _cat_ready(self, ready: list[TensorDict] | None) -> TensorDict | None:
        if not ready:
            return None
        if len(ready) == 1:
            return ready[0]
        data = {key: torch.cat([chunk[key] for chunk in ready], dim=0) for key in ready[0].keys()}
        count = int(data[next(iter(data))].shape[0])
        return TensorDict(data, batch_size=[count], device=self.device)

    def _reached_bc_obs(self) -> TensorDict | None:
        return self._cat_ready(getattr(self, "_bc_ready", None))

    def _timeout_bc_obs(self) -> TensorDict | None:
        return self._cat_ready(getattr(self, "_bc_timeout", None))

    def _ovf_bc_batch(
        self,
    ) -> tuple[TensorDict | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """OVF observations and the command, CRI, and early scale stored with them."""
        obs = self._cat_ready(getattr(self, "_bc_ovf", None))
        actions = getattr(self, "_bc_ovf_action", None)
        cris = getattr(self, "_bc_ovf_cri", None)
        scales = getattr(self, "_bc_ovf_scale", None)
        if obs is None or not actions or not cris or not scales:
            return None, None, None, None
        return obs, torch.cat(actions, dim=0), torch.cat(cris, dim=0), torch.cat(scales, dim=0)

    def _forward_bc_obs(self, bc_obs: TensorDict) -> TensorDict:
        # Reached trajectories and a lambda-1 rollout can still be inference
        # tensors. Clone before the actor forward and the BC loss.
        bc_obs = bc_obs.clone()
        # The PPO forward left its own mean. This forward writes the BC-batch mean.
        self.actor(bc_obs, stochastic_output=True)
        return bc_obs

    def _expert_bc_on_reached(
        self,
        bc_obs: TensorDict | None,
        lam: float,
        timeout_obs: TensorDict | None = None,
        ovf_obs: TensorDict | None = None,
        ovf_action: torch.Tensor | None = None,
        ovf_cri: torch.Tensor | None = None,
        ovf_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if lam <= 0.0 or (bc_obs is None and timeout_obs is None and ovf_obs is None):
            self._last_bc_path = 0.0
            self._last_bc_ee = 0.0
            self._last_bc_ee_share = 0.0
            self._last_bc_time = 0.0
            self._last_bc_speed = 0.0
            self._last_bc_ovf = 0.0
            return self.actor.output_mean.sum() * 0.0
        path_loss = self.actor.output_mean.sum() * 0.0
        path_num = path_loss
        path_den = path_loss
        ee_num = path_loss
        ee_den = path_loss
        time_num = path_loss
        time_den = path_loss
        speed_num = path_loss
        speed_den = path_loss
        if bc_obs is not None:
            bc_obs = self._forward_bc_obs(bc_obs)
            q_err, e_err, t_err, s_err, mask = self._expert_bc_terms(bc_obs, int(bc_obs.batch_size[0]))
            weight = mask.sum()
            if float(weight) > 0.0:
                path_num = (q_err * mask).sum()
                ee_num = (e_err * mask).sum()
                time_num = (t_err * mask).sum()
                speed_num = (s_err * mask).sum()
                path_den = weight
                ee_den = weight
                time_den = weight
                speed_den = weight
        if timeout_obs is not None:
            timeout_obs = self._forward_bc_obs(timeout_obs)
            q_err, e_err, t_err, s_err, mask = self._expert_bc_terms(timeout_obs, int(timeout_obs.batch_size[0]))
            weight = mask.sum()
            if float(weight) > 0.0:
                path_num = path_num + (q_err * mask).sum()
                ee_num = ee_num + (e_err * mask).sum()
                time_num = time_num + (t_err * mask).sum()
                speed_num = speed_num + (s_err * mask).sum()
                path_den = path_den + weight
                ee_den = ee_den + weight
                time_den = time_den + weight
                speed_den = speed_den + weight
        ovf_loss = self._expert_bc_ovf(ovf_obs, ovf_action, ovf_cri, ovf_scale)
        if float(time_den) <= 0.0:
            self._last_bc_path = 0.0
            self._last_bc_ee = 0.0
            self._last_bc_ee_share = 0.0
            self._last_bc_time = 0.0
            self._last_bc_speed = 0.0
            self._last_bc_ovf = float(ovf_loss.detach())
            return ovf_loss
        path_loss = path_num / path_den
        ee_raw = ee_num / ee_den
        time_loss = time_num / time_den
        speed_loss = speed_num / speed_den
        other = path_loss + time_loss + speed_loss
        ee_loss = _scale_ee_bc_share(ee_raw, other, self._bc_ee_gain())
        total = other + ee_loss + ovf_loss
        path_sum = other + ee_loss
        share = torch.where(
            path_sum.detach() > 0.0, ee_loss.detach() / path_sum.detach(), path_sum.detach() * 0.0
        )
        self._last_bc_path = float(path_loss.detach())
        self._last_bc_ee = float(ee_loss.detach())
        self._last_bc_ee_share = float(share)
        self._last_bc_time = float(time_loss.detach())
        self._last_bc_speed = float(speed_loss.detach())
        self._last_bc_ovf = float(ovf_loss.detach())
        return total

    def _expert_bc_ovf(
        self,
        ovf_obs: TensorDict | None,
        ovf_action: torch.Tensor | None,
        ovf_cri: torch.Tensor | None,
        ovf_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Mean OVF pay on the kept OVF steps. Zero when this collection has none."""
        zero = self.actor.output_mean.sum() * 0.0
        if ovf_obs is None or ovf_action is None or ovf_cri is None or ovf_scale is None:
            return zero
        ovf_obs = self._forward_bc_obs(ovf_obs)
        err, mask = self._ovf_bc_terms(
            ovf_obs, ovf_action, ovf_cri, ovf_scale, int(ovf_obs.batch_size[0])
        )
        weight = mask.sum()
        if float(weight) <= 0.0:
            return zero
        return (err * mask).sum() / weight

    def _expert_bc_terms(self, observations, original_batch_size: int):
        expert = observations.get("expert") if hasattr(observations, "get") else None
        command = self.spline_command
        empty = torch.zeros(original_batch_size, device=self.device)
        if expert is None or command is None:
            return empty, empty, empty, empty, empty
        expert = expert[:original_batch_size]
        if expert.shape[-1] != EXPERT_OBS_WIDTH:
            raise RuntimeError(
                f"Expert observation width is {expert.shape[-1]}, expected {EXPERT_OBS_WIDTH}."
            )
        q = expert[:, 0:6].detach()
        qd = expert[:, 6:12].detach()
        q_target = expert[:, 12:18].detach()
        # The expert vector still carries table qd, qdd, tau, mass, bias,
        # the delayed-angle integral, and the floor-plus-one sample.
        # The path loss matches the one-step joint angle to the spline.
        mask = expert[:, EXPERT_MASK_INDEX].detach()
        hold = expert[:, EXPERT_HOLD_INDEX].detach()
        path = expert[:, EXPERT_PATH_INDEX].detach().to(dtype=torch.long)
        mean = self.actor.output_mean[:original_batch_size]
        if mean.shape[-1] != 6:
            raise RuntimeError(f"Actor mean width is {mean.shape[-1]}, expected 6.")
        check = getattr(command, "_check_scale", None)
        if callable(check) and getattr(command, "_actions", None) is not None:
            check()
        dt = float(command._step_dt)
        velocity = bool(getattr(command, "_expert_velocity_command", False))
        if velocity:
            qd_end = mean * float(command._command_scale)
            qdd_cmd = (qd_end - qd) / dt
        else:
            qdd_cmd = mean * float(command._action_scale)
            qd_end = qd + qdd_cmd * dt
        limit = getattr(command, "_expert_speed_limit", None)
        if isinstance(limit, torch.Tensor):
            # The first scale check runs in the collection inference_mode.
            limit = limit.detach().clone()
            qd_end = torch.maximum(torch.minimum(qd_end, limit), -limit)
            qdd_cmd = (qd_end - qd) / dt
        q_pred = q + qd_end * dt
        q_err = _path_angle_loss(command, q_pred, path, hold, q_target)
        e_err = _path_ee_loss(command, q_pred, path, hold, q_target)
        elapsed = expert[:, EXPERT_ELAPSED_INDEX].detach()
        spline_time = expert[:, EXPERT_SPLINE_TIME_INDEX].detach()
        t_err = _path_time_loss(command, q_pred, path, elapsed, spline_time, dt, self._bc_time_gain())
        s_err = _path_speed_loss(
            command, q, q_pred, qd_end, path, hold, q_target, elapsed, spline_time, dt
        )
        return q_err, e_err, t_err, s_err, mask

    def _ovf_bc_terms(
        self,
        observations,
        collected_action: torch.Tensor,
        cri: torch.Tensor,
        scale: torch.Tensor,
        original_batch_size: int,
    ):
        """OVF pay of the actor command against the command that was collected."""
        expert = observations.get("expert") if hasattr(observations, "get") else None
        command = self.spline_command
        empty = torch.zeros(original_batch_size, device=self.device)
        if expert is None or command is None:
            return empty, empty
        expert = expert[:original_batch_size]
        qd = expert[:, 6:12].detach()
        mask = expert[:, EXPERT_MASK_INDEX].detach()
        mean = self.actor.output_mean[:original_batch_size]
        if mean.shape[-1] != 6:
            raise RuntimeError(f"Actor mean width is {mean.shape[-1]}, expected 6.")
        check = getattr(command, "_check_scale", None)
        if callable(check) and getattr(command, "_actions", None) is not None:
            check()
        dt = float(command._step_dt)
        qd_actor = _command_qd_end(command, mean, qd, dt)
        qd_collected = _command_qd_end(command, collected_action[:original_batch_size].detach(), qd, dt)
        err = ovf_bc_step_loss(qd_actor, qd_collected, cri[:original_batch_size], scale[:original_batch_size])
        return err, mask


def _command_qd_end(command, action: torch.Tensor, qd: torch.Tensor, dt: float) -> torch.Tensor:
    """Joint speed at the end of this command, clipped to the speed limit."""
    velocity = bool(getattr(command, "_expert_velocity_command", False))
    if velocity:
        qd_end = action * float(command._command_scale)
    else:
        qd_end = qd + action * float(command._action_scale) * dt
    limit = getattr(command, "_expert_speed_limit", None)
    if isinstance(limit, torch.Tensor):
        limit = limit.detach().clone()
        qd_end = torch.maximum(torch.minimum(qd_end, limit), -limit)
    return qd_end


def ovf_bc_step_loss(
    qd_actor: torch.Tensor,
    qd_collected: torch.Tensor,
    cri: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """OVF pay of one collected step.

    ``y = 0`` at or below ``OVF_BC_LINE``. Above it, the CRI excess up to
    ``OVF_BC_LIMIT`` is scaled to 1. The pay is that excess times
    ``exp(-gap / OVF_BC_STD)``, where ``gap`` is the mean joint-speed
    distance from the actor command to the collected command. ``scale``
    is 2 on an OVF end at or before 1.0 s. ``OVF_BC_GAIN`` multiplies
    the result.
    """
    span = max(OVF_BC_LIMIT - OVF_BC_LINE, 1.0e-6)
    excess = ((cri - OVF_BC_LINE) / span).clamp(min=0.0, max=1.0)
    gap = (qd_actor - qd_collected).abs().mean(dim=-1)
    copy = torch.exp(-gap / OVF_BC_STD)
    return OVF_BC_GAIN * excess * copy * scale


def _hold_reach_mask(
    command,
    path: torch.Tensor,
    hold: torch.Tensor,
    q_target: torch.Tensor,
) -> torch.Tensor:
    """True when the packed command is the reach hold, including hold-late."""
    path_safe = path.clamp(min=0)
    target_gap = torch.linalg.norm(q_target - command._q_reach[path_safe], dim=-1)
    return (hold > 0.5) | (target_gap <= HOLD_TARGET_ATOL)


def _path_angle_loss(
    command,
    q_pred: torch.Tensor,
    path: torch.Tensor,
    hold: torch.Tensor,
    q_target: torch.Tensor,
) -> torch.Tensor:
    """Joint L2 to the nearest spline sample. Hold and hold-late pay 0 here."""
    if getattr(command, "_actions", None) is None:
        return q_pred.sum(dim=-1) * 0.0
    path_safe = path.clamp(min=0)
    length = command._lengths[path_safe]
    _, nearest_dist = command._nearest_pose(path_safe, q_pred, length)
    hold_on = _hold_reach_mask(command, path, hold, q_target)
    return torch.where(hold_on, torch.zeros_like(nearest_dist), nearest_dist)


def _ensure_ee_table(command) -> None:
    """Fill spline and ``q_reach`` ee_link poses when the command has none."""
    if getattr(command, "_ee_pos", None) is not None:
        return
    with torch.no_grad():
        ee_pos, ee_rot = ur10_ee_pose(command._q)
        reach_pos, reach_rot = ur10_ee_pose(command._q_reach)
    command._ee_pos = ee_pos
    command._ee_rot = ee_rot
    command._ee_reach_pos = reach_pos
    command._ee_reach_rot = reach_rot


def _ee_rotation_angle(rot_des: torch.Tensor, rot_fk: torch.Tensor) -> torch.Tensor:
    """Angle from ``rot_des`` to ``rot_fk``, in rad. Differentiable at 0."""
    rel = rot_des.transpose(-1, -2) @ rot_fk
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    skew = torch.stack(
        (
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ),
        dim=-1,
    )
    sin = 0.5 * torch.linalg.norm(skew, dim=-1)
    return torch.atan2(sin, cos)


def _path_ee_loss(
    command,
    q_pred: torch.Tensor,
    path: torch.Tensor,
    hold: torch.Tensor,
    q_target: torch.Tensor,
) -> torch.Tensor:
    """ee_link exponential loss of ``q_pred``.

    The reward is ``exp(-pos / σ) * exp(-ang / σ)``. ``σ`` is chosen so
    the loss is 0.1 at the reach gates 0.05 m and 0.05 rad. The loss is
    ``1 - reward``. On the path the target is the nearest spline sample.
    Hold and hold-late use the ee_link pose of ``q_reach``.
    """
    if getattr(command, "_actions", None) is None:
        return q_pred.sum(dim=-1) * 0.0
    _ensure_ee_table(command)
    path_safe = path.clamp(min=0)
    length = command._lengths[path_safe]
    nearest, _ = command._nearest_pose(path_safe, q_pred, length)
    ee_pos, ee_rot = ur10_ee_pose(q_pred)
    des_pos = command._ee_pos[path_safe, nearest]
    des_rot = command._ee_rot[path_safe, nearest]
    hold_on = _hold_reach_mask(command, path, hold, q_target)
    des_pos = torch.where(hold_on.unsqueeze(-1), command._ee_reach_pos[path_safe], des_pos)
    des_rot = torch.where(hold_on[:, None, None], command._ee_reach_rot[path_safe], des_rot)
    pos_err = torch.linalg.norm(ee_pos - des_pos, dim=-1)
    ang_err = _ee_rotation_angle(des_rot, ee_rot)
    live = path >= 0
    reward = torch.exp(-pos_err / EE_POS_STD) * torch.exp(-ang_err / EE_ANG_STD)
    err = 1.0 - reward
    return torch.where(live, err, torch.zeros_like(err))


def _scale_ee_bc_share(
    ee_loss: torch.Tensor, other_loss: torch.Tensor, share: float = EE_BC_SHARE
) -> torch.Tensor:
    """Scale ``ee_loss`` so it is ``share`` of ``ee_loss + other_loss``.

    A zero ee_link term stays zero. A share at or below 0 drops the term.
    The scale is detached, so the exponential shape stays in the gradient.
    """
    share = float(share)
    if share <= 0.0:
        return ee_loss * 0.0
    if share >= 1.0:
        share = 1.0 - 1.0e-6
    ee = ee_loss.detach()
    other = other_loss.detach()
    live = (ee > 1.0e-8) & (other > 0.0)
    target = (share / (1.0 - share)) * other
    scale = torch.where(live, target / ee.clamp(min=1.0e-8), torch.ones_like(ee))
    return ee_loss * scale


def _soft_path_progress(command, q_pred: torch.Tensor, path: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Differentiable path progress of ``q_pred``, from 0 at the start to 1 at the end."""
    sample = torch.arange(command._q.shape[1], device=q_pred.device, dtype=q_pred.dtype)
    valid = sample.unsqueeze(0) <= length.unsqueeze(1).to(dtype=q_pred.dtype)
    dist = torch.linalg.norm(command._q[path] - q_pred.unsqueeze(1), dim=-1)
    logits = -dist / TIME_PROGRESS_TAU
    logits = torch.where(valid, logits, torch.full_like(logits, -1.0e9))
    weight = torch.softmax(logits, dim=-1)
    index = (weight * sample.unsqueeze(0)).sum(dim=-1)
    return index / length.to(dtype=q_pred.dtype).clamp(min=1)


def _path_time_loss(
    command,
    q_pred: torch.Tensor,
    path: torch.Tensor,
    elapsed: torch.Tensor,
    spline_time: torch.Tensor,
    dt: float,
    time_gain: float = TIME_GAIN,
) -> torch.Tensor:
    """Lag of predicted path progress behind a clock faster than the spline.

    ``elapsed`` is episode time. An OVF end stops that clock with the
    episode. ``TIME_SCALE`` 0.85 puts the clock at the path end after 85%
    of the spline duration. ``time_gain`` multiplies that lag.
    """
    if getattr(command, "_actions", None) is None:
        return q_pred.sum(dim=-1) * 0.0
    path_safe = path.clamp(min=0)
    length = command._lengths[path_safe]
    progress = _soft_path_progress(command, q_pred, path_safe, length)
    clock_time = (elapsed + float(dt)).clamp(min=0.0)
    target = clock_time / (TIME_SCALE * spline_time.clamp(min=1.0e-6))
    target = target.clamp(min=0.0, max=1.0)
    lag = (target - progress).clamp(min=0.0)
    late = (path >= 0) & (spline_time > 0.0)
    return torch.where(late, float(time_gain) * lag, torch.zeros_like(lag))


def _path_speed_cap(command, path: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """Largest table ``||qd||`` on each path, in rad/s."""
    sample = torch.arange(command._qd.shape[1], device=path.device)
    valid = sample.unsqueeze(0) <= length.unsqueeze(1)
    speed = torch.linalg.norm(command._qd[path], dim=-1)
    speed = torch.where(valid, speed, torch.zeros_like(speed))
    return speed.max(dim=-1).values.clamp(min=1.0e-6)


def _path_speed_loss(
    command,
    q: torch.Tensor,
    q_pred: torch.Tensor,
    qd_end: torch.Tensor,
    path: torch.Tensor,
    hold: torch.Tensor,
    q_target: torch.Tensor,
    elapsed: torch.Tensor,
    spline_time: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """One-sided speed shortfall. Faster than the floor pays 0.

    On the path the floor is the nearest-sample table ``qd`` on each
    joint, signed so the opposite direction pays. The floor stays off
    when the current pose is farther than ``PATH_ON_GATE`` from the path.
    After the hold target, while ``||q_reach - q||`` is above
    ``HOLD_REACH_GAP``, the floor is the remaining joint distance over the
    unused ``TIME_SCALE`` clock, capped by that path's peak table speed,
    and the measured speed is the component toward ``q_reach``. Inside
    ``HOLD_REACH_GAP`` the floor is off and ``||qd_end||`` above
    ``NEAR_REACH_SPEED`` pays.
    """
    if getattr(command, "_actions", None) is None:
        return q_pred.sum(dim=-1) * 0.0
    path_safe = path.clamp(min=0)
    length = command._lengths[path_safe]
    nearest, nearest_dist = command._nearest_pose(path_safe, q, length)
    qd_ref = command._qd[path_safe, nearest]
    along = qd_end * torch.sign(qd_ref)
    on_path = (qd_ref.abs() - along).clamp(min=0.0).mean(dim=-1)
    on_path = torch.where(nearest_dist <= PATH_ON_GATE, on_path, torch.zeros_like(on_path))
    hold_on = _hold_reach_mask(command, path, hold, q_target)
    delta = command._q_reach[path_safe] - q
    remain = torch.linalg.norm(delta, dim=-1)
    t_left = (TIME_SCALE * spline_time - (elapsed + float(dt))).clamp(min=float(dt))
    v_floor = torch.minimum(remain / t_left, _path_speed_cap(command, path_safe, length))
    toward = (qd_end * delta).sum(dim=-1) / remain.clamp(min=1.0e-6)
    after_path = (v_floor - toward).clamp(min=0.0)
    near_reach = remain <= HOLD_REACH_GAP
    slow_down = (torch.linalg.norm(qd_end, dim=-1) - NEAR_REACH_SPEED).clamp(min=0.0)
    late_hold = hold_on & (remain > HOLD_REACH_GAP)
    speed = torch.where(late_hold, after_path, on_path)
    speed = torch.where(near_reach, slow_down, speed)
    live = (path >= 0) & (spline_time > 0.0)
    return torch.where(live, SPEED_GAIN * speed, torch.zeros_like(speed))
