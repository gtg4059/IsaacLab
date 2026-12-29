# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with a masked behavior-cloning error on the spline command.

The expert group carries the current arm state, the path targets
``q``, ``qd``, ``qdd``, ``tau``, a mask, a hold flag, the
inverse-dynamics mass and bias, the leaked delayed-angle integral,
the path index, and the angle-target sample. On both plants the path
loss matches the joint angle ``q``.
The angle target is one sample ahead of the floor sample, including
when the arm is late. The angle loss is ``exp(gain * I) - 1`` on the
leaked accumulation of the delayed angle gap. A predicted pose ahead
of the angle target has loss 0 and adds 0 to that accumulation. After
the path the hold loss uses the same accumulation on the gap to
``q_reach``. The actor and the critic do not read the expert group.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms.ppo import PPO

from isaaclab_tasks.manager_based.manipulation.reach.mdp.angle_lag_loss import (
    accumulated_delay_loss,
    delayed_angle_gap,
    path_ahead,
)
from isaaclab_tasks.manager_based.manipulation.reach.mdp.spline_expert import (
    EXPERT_HOLD_INDEX,
    EXPERT_INTEGRAL_INDEX,
    EXPERT_MASK_INDEX,
    EXPERT_OBS_WIDTH,
    EXPERT_PATH_INDEX,
    EXPERT_TARGET_INDEX,
)


class ExpertPPO(PPO):
    """PPO update plus the spline command loss, then the reach-angle hold."""

    spline_command = None

    def update(self) -> dict[str, float]:  # noqa: C901
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_bc_loss = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None
        lam, ratio = self._expert_lambda()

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
            bc_loss = self._expert_bc_loss(batch.observations, original_batch_size)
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
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_bc_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        self.storage.clear()

        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "expert_bc": mean_bc_loss,
            "expert_lambda": lam,
            "expert_ratio": ratio,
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

    def _expert_bc_loss(self, observations, original_batch_size: int) -> torch.Tensor:
        expert = observations.get("expert") if hasattr(observations, "get") else None
        command = self.spline_command
        if expert is None or command is None:
            return self.actor.output_mean.sum() * 0.0
        expert = expert[:original_batch_size]
        if expert.shape[-1] != EXPERT_OBS_WIDTH:
            raise RuntimeError(
                f"Expert observation width is {expert.shape[-1]}, expected {EXPERT_OBS_WIDTH}."
            )
        q = expert[:, 0:6].detach()
        qd = expert[:, 6:12].detach()
        q_target = expert[:, 12:18].detach()
        # The expert vector still carries table qd, qdd, tau, mass, and bias.
        # The path loss matches the one-step joint angle.
        mask = expert[:, EXPERT_MASK_INDEX].detach()
        hold = expert[:, EXPERT_HOLD_INDEX].detach()
        angle_integral = expert[:, EXPERT_INTEGRAL_INDEX].detach()
        path = expert[:, EXPERT_PATH_INDEX].detach().to(dtype=torch.long)
        target_index = expert[:, EXPERT_TARGET_INDEX].detach().to(dtype=torch.long)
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
            qd_end = torch.maximum(torch.minimum(qd_end, limit), -limit)
            qdd_cmd = (qd_end - qd) / dt
        q_pred = q + qd_end * dt
        q_err = _delayed_angle_loss(command, q_pred, q_target, angle_integral, path, target_index, hold, dt)
        per_env = q_err
        weight = mask.sum()
        if float(weight) <= 0.0:
            return per_env.sum() * 0.0
        return (per_env * mask).sum() / weight


def _delayed_angle_loss(
    command,
    q_pred: torch.Tensor,
    q_target: torch.Tensor,
    angle_integral: torch.Tensor,
    path: torch.Tensor,
    target_index: torch.Tensor,
    hold: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Exponential delayed-angle accumulation. A predicted pose ahead of the target has loss 0."""
    if getattr(command, "_actions", None) is None:
        return q_pred.sum(dim=-1) * 0.0
    path_safe = path.clamp(min=0)
    length = command._lengths[path_safe]
    nearest_pred, _ = command._nearest_pose(path_safe, q_pred, length)
    lag_pred = delayed_angle_gap(q_pred, q_target, nearest_pred, target_index, hold)
    ahead = path_ahead(nearest_pred, target_index, hold)
    return accumulated_delay_loss(angle_integral, lag_pred, dt, ahead)
