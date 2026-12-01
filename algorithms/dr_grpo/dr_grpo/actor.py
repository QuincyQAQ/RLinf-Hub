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

"""FSDP actor using the registered estimator without core's name whitelist."""

from typing import Any

import torch
from rlinf.algorithms.registry import get_adv_and_returns
from rlinf.scheduler import Worker
from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

from .config import validate_config


class DrGRPOFSDPActor(FSDPActor):
    """Reuse RLinf's rollout, forward/backward, optimizer, and checkpoint paths."""

    def __init__(self, cfg: Any, placement: Any) -> None:
        validate_config(cfg)
        super().__init__(cfg, placement)
        if self.total_batch_size_per_dp % cfg.algorithm.group_size:
            raise ValueError("Each actor rank must receive complete prompt groups.")

    def compute_advantages_and_returns(
        self, batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Compute group-centered rewards before the inherited actor shuffles."""
        if batch.get("advantages") is None:
            mask = self.get_response_loss_mask(batch).to(Worker.torch_device_type)
            advantages, _ = get_adv_and_returns("dr_grpo")(
                rewards=batch["rewards"].to(Worker.torch_device_type),
                loss_mask=mask.transpose(0, 1),
                group_size=self.cfg.algorithm.group_size,
            )
            batch["advantages"] = advantages.transpose(0, 1).contiguous()
        return batch

    def get_response_loss_mask(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Keep the loss denominator equal to the configured response capacity."""
        mask = super().get_response_loss_mask(batch)
        if mask.shape[1] != self.response_len:
            raise ValueError(
                f"Expected response width {self.response_len}, got {mask.shape[1]}."
            )
        return mask
