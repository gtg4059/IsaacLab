# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with a masked behavior-cloning error on the spline command.

The expert group carries the current arm state, the path targets
``q``, ``qd``, ``qdd``, ``tau``, a mask, a hold flag, and the
inverse-dynamics mass and bias. On an acceleration command the path
loss matches table ``tau`` and ``qdd``, the speed after that table
``qdd`` from the current ``qd``, and the joint angle ``q``. On a
velocity command the path loss matches table ``qd`` and ``q``.
When the arm is late, only the angle target moves ahead. The angle
loss is the behind error, plus a penalty when the predicted gap does
not shrink, plus the leaked leftover after the table-speed step. A
command that shrinks the gap has behind error 0 even if the target is
not reached in that step. Faster path speed and an angle ahead of the
target have loss 0. The acceleration command uses smaller P and I
weights than the velocity command, so the same angle error asks for a
smaller speed change. After the path the hold loss uses the same
angle terms on ``q_reach``, unless the arm is still short of that
pose. The actor and the critic do not read the expert group.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms.ppo import PPO

from isaaclab_tasks.manager_based.manipulation.reach.mdp.spline_expert import (
    ANGLE_I_LEAK,
    ANGLE_I_MAX,
    EXPERT_INTEGRAL_INDEX,
    EXPERT_OBS_WIDTH,
)

# Angle PID weights. Accel uses smaller P and I because one qdd step
# changes speed more than the velocity command.
_ANGLE_P_WEIGHT_VEL = 1.0
_ANGLE_D_WEIGHT_VEL = 1.0
_ANGLE_I_WEIGHT_VEL = 0.1
_ANGLE_P_WEIGHT_ACC = 0.2
_ANGLE_D_WEIGHT_ACC = 1.0
_ANGLE_I_WEIGHT_ACC = 0.05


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
        qd_target = expert[:, 18:24].detach()
        qdd_target = expert[:, 24:30].detach()
        tau_target = expert[:, 30:36].detach()
        mask = expert[:, 36].detach()
        hold = expert[:, 37].detach()
        mass = expert[:, 38:74].detach().reshape(-1, 6, 6)
        bias = expert[:, 74:80].detach()
        angle_integral = expert[:, EXPERT_INTEGRAL_INDEX].detach()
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
        q_err = _angle_pid_error(q, q_pred, q_target, qd_target, angle_integral, dt, velocity)
        hold_err = q_err
        qdd_err = _slow_rate_error(qdd_cmd, qdd_target)
        # Velocity command is already qd. Matching table qdd from
        # (qd_end - qd) / dt pulled the reaching policy off the path.
        if velocity:
            qd_err = _slow_rate_error(qd_end, qd_target)
            path_err = qd_err + q_err
        else:
            tau_cmd = torch.bmm(mass, qdd_cmd.unsqueeze(-1)).squeeze(-1) + bias
            tau_err = (tau_cmd - tau_target).pow(2).mean(dim=-1)
            qd_guide = qd + qdd_target * dt
            if isinstance(limit, torch.Tensor):
                qd_guide = torch.maximum(torch.minimum(qd_guide, limit), -limit)
            qd_err = _slow_rate_error(qd_end, qd_guide)
            path_err = tau_err + qd_err + qdd_err + q_err
        per_env = torch.where(hold > 0.5, hold_err, path_err)
        weight = mask.sum()
        if float(weight) <= 0.0:
            return per_env.sum() * 0.0
        return (per_env * mask).sum() / weight


def _angle_pid_error(
    q: torch.Tensor,
    q_pred: torch.Tensor,
    q_target: torch.Tensor,
    qd_target: torch.Tensor,
    angle_integral: torch.Tensor,
    dt: float,
    velocity: bool,
) -> torch.Tensor:
    """Behind-angle error, gap-trend penalty, and leaked leftover after the table step."""
    if velocity:
        p_weight = _ANGLE_P_WEIGHT_VEL
        d_weight = _ANGLE_D_WEIGHT_VEL
        i_weight = _ANGLE_I_WEIGHT_VEL
    else:
        p_weight = _ANGLE_P_WEIGHT_ACC
        d_weight = _ANGLE_D_WEIGHT_ACC
        i_weight = _ANGLE_I_WEIGHT_ACC
    gap = torch.linalg.norm(q_target - q, dim=-1)
    gap_pred = torch.linalg.norm(q_target - q_pred, dim=-1)
    gap_table = torch.linalg.norm(q_target - (q + qd_target * dt), dim=-1)
    shrinking = gap_pred + 1.0e-6 < gap
    behind = _behind_angle_error(q, q_pred, q_target)
    # A shrinking gap is enough for this step. The integral still sees leftover
    # past the table-speed step, so I does not ask to close the whole gap now.
    p_err = torch.where(shrinking, torch.zeros_like(behind), behind)
    d_err = (gap_pred - gap).clamp(min=0.0).pow(2)
    leftover = (gap_pred - gap_table).clamp(min=0.0)
    integral_pred = (ANGLE_I_LEAK * angle_integral + leftover * dt).clamp(max=ANGLE_I_MAX)
    i_err = integral_pred.pow(2)
    return p_weight * p_err + d_weight * d_err + i_weight * i_err


def _behind_angle_error(q: torch.Tensor, q_pred: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
    """Angle MSE when ``q_pred`` is still short of ``q_target``. Ahead has error 0."""
    remain = q_target - q
    remain_n = torch.linalg.norm(remain, dim=-1)
    progress = ((q_pred - q) * remain).sum(dim=-1) / remain_n.clamp(min=1.0e-8)
    behind = (remain_n <= 1.0e-8) | (progress < remain_n)
    full = (q_pred - q_target).pow(2).mean(dim=-1)
    return torch.where(behind, full, torch.zeros_like(full))


def _slow_rate_error(command: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared joint-rate deficit. A joint at or above its target rate has error 0."""
    short = (target - command) * torch.sign(target)
    short = torch.where(target.abs() > 1.0e-8, short.clamp(min=0.0), torch.zeros_like(short))
    return short.pow(2).mean(dim=-1)
