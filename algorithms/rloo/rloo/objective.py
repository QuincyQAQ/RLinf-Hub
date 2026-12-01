# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Leave-one-out baselines and sequence-level on-policy REINFORCE."""

from typing import Any

import torch


@torch.no_grad()
def compute_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Subtract the other completions' mean reward; return [T, B] advantages."""
    if loss_mask.ndim != 2 or loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean [T, B] loss_mask.")
    if rewards.ndim != 1 or rewards.numel() != loss_mask.shape[1]:
        raise ValueError("Expected one scalar reward per completion in loss_mask.")
    if group_size < 2 or rewards.numel() == 0 or rewards.numel() % group_size:
        raise ValueError("Expected a nonempty batch divisible by group_size >= 2.")
    if loss_mask.shape[0] == 0 or rewards.device != loss_mask.device:
        raise ValueError("Expected a positive response width and matching devices.")
    grouped = rewards.float().reshape(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    advantages = (centered * (group_size / (group_size - 1))).reshape(1, -1)
    return torch.where(loss_mask, advantages, 0.0), None


def compute_policy_loss(
    logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    task_type: str = "reasoning",
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Average sequence log likelihoods weighted by leave-one-out advantages.

    Inputs have shape [B, T]. Each completion receives its scalar leave-one-out
    advantage on valid tokens. Padding contributes zero, including empty rows.
    Old-policy probabilities and PPO clipping arguments are unused: the launcher
    enforces one optimizer update for each newly generated batch.
    """
    if task_type != "reasoning":
        raise NotImplementedError("RLOO supports single-turn reasoning only.")
    if logprobs.ndim != 2 or logprobs.numel() == 0:
        raise ValueError("Expected nonempty dense [B, T] logprobs.")
    if advantages.shape != logprobs.shape or loss_mask.shape != logprobs.shape:
        raise ValueError("Expected logprobs, advantages, and mask with equal shapes.")
    if loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean loss_mask.")
    if kwargs.get("loss_mask_ratio") is not None:
        raise NotImplementedError("RLOO requires uniform completion weights.")
    logprobs = torch.where(loss_mask, logprobs, 0.0)
    advantages = torch.where(loss_mask, advantages.detach(), 0.0)
    per_sequence = -(logprobs * advantages).sum(dim=1)
    loss = per_sequence.mean()
    return loss, {
        "actor/policy_loss": loss.detach(),
        "actor/policy_loss_abs": per_sequence.detach().abs().mean(),
    }
