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

"""Group-mean advantages and a fixed-length clipped policy objective."""

from typing import Any

import torch


@torch.no_grad()
def compute_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Subtract each prompt's mean reward, returning time-major [T, B] advantages.

    Args:
        rewards: One scalar reward per completion, ordered by prompt then sample.
        loss_mask: Boolean [T, B] mask over the fixed padded response width.
        group_size: Number of completions sampled for each prompt, at least two.
        **kwargs: Unused registry context.
    """
    if loss_mask.ndim != 2 or loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean [T, B] loss_mask.")
    if rewards.ndim != 1 or rewards.numel() != loss_mask.shape[1]:
        raise ValueError("Expected one scalar reward per completion in loss_mask.")
    if group_size < 2 or rewards.numel() == 0 or rewards.numel() % group_size:
        raise ValueError("Expected a nonempty batch divisible by group_size >= 2.")
    if loss_mask.shape[0] == 0 or rewards.device != loss_mask.device:
        raise ValueError("Expected a positive response width and matching devices.")
    grouped = rewards.float().reshape(-1, group_size)
    advantages = (grouped - grouped.mean(dim=1, keepdim=True)).reshape(1, -1)
    return torch.where(loss_mask, advantages, 0.0), None


def fixed_length_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    loss_mask_ratio: torch.Tensor | None = None,
) -> torch.Tensor:
    """Divide the masked token sum by B * L_max, including padded positions."""
    return torch.where(mask, values, 0.0).sum() / values.numel()


def compute_policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    clip_ratio_low: float,
    clip_ratio_high: float,
    task_type: str = "reasoning",
    clip_ratio_c: float | None = None,
    loss_agg_func: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Use RLinf's PPO clipping with the Dr. GRPO fixed-length denominator.

    All inputs have shape [B, L_max]. The launcher keeps L_max fixed across
    updates and disables both dynamic packing and subsequent whitening.
    """
    from rlinf.algorithms.losses import compute_ppo_actor_loss

    if task_type != "reasoning":
        raise NotImplementedError("Dr. GRPO supports single-turn reasoning only.")
    if logprobs.ndim != 2 or logprobs.numel() == 0:
        raise ValueError("Expected nonempty dense [B, L_max] logprobs.")
    if any(x.shape != logprobs.shape for x in (old_logprobs, advantages, loss_mask)):
        raise ValueError("Expected logprobs, advantages, and mask with equal shapes.")
    if loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean loss_mask.")
    if clip_ratio_c is not None:
        raise NotImplementedError("Dr. GRPO uses PPO clipping without dual clipping.")
    if kwargs.get("loss_mask_ratio") is not None:
        raise NotImplementedError("Dr. GRPO requires uniform completion weights.")
    return compute_ppo_actor_loss(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        loss_mask=loss_mask,
        clip_ratio_low=clip_ratio_low,
        clip_ratio_high=clip_ratio_high,
        clip_ratio_c=None,
        loss_agg_func=fixed_length_mean,
        **kwargs,
    )
