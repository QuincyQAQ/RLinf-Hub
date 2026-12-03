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

"""Validate the supported single-turn FSDP recipe before creating workers."""

from omegaconf import DictConfig, OmegaConf

_MISSING = object()


def validate_config(cfg: DictConfig) -> None:
    """Reject settings that alter Dr. GRPO normalization or worker semantics."""
    required = {
        "runner.task_type": "reasoning",
        "runner.enable_dynamic_batch_size": False,
        "runner.use_training_pipeline": False,
        "actor.training_backend": "fsdp",
        "actor.model.variable_seq_lengths": False,
        "actor.enable_dp_load_balance": False,
        "algorithm.adv_type": "dr_grpo",
        "algorithm.loss_type": "dr_grpo",
        "algorithm.normalize_advantages": False,
        "algorithm.use_valid_token_scale": False,
        "algorithm.kl_beta": 0.0,
        "algorithm.reinpp_kl_beta": 0.0,
        "algorithm.entropy_bonus": 0.0,
        "algorithm.importance_sampling_fix": False,
        "algorithm.clip_ratio_c": None,
        "critic.use_critic_model": False,
        "data.type": "math",
        "cluster.num_nodes": 1,
    }
    for path, expected in required.items():
        actual = OmegaConf.select(cfg, path, default=_MISSING)
        if actual is _MISSING:
            raise ValueError(f"Missing required setting {path}; expected {expected!r}.")
        if actual != expected:
            raise ValueError(f"Expected {path}={expected!r}, got {actual!r}.")
    if OmegaConf.select(
        cfg, "rollout.rollout_backend", default="sglang"
    ) == "sglang" and OmegaConf.select(cfg, "rollout.enforce_eager", default=False):
        raise ValueError(
            "SGLang FSDP weight synchronization requires rollout.enforce_eager=false."
        )
    group_size = cfg.algorithm.group_size
    if group_size < 2:
        raise ValueError(f"Expected algorithm.group_size >= 2, got {group_size}.")
    response_length = cfg.actor.model.encoder_seq_length - cfg.data.max_prompt_length
    if (
        response_length <= 0
        or response_length != cfg.algorithm.sampling_params.max_new_tokens
    ):
        raise ValueError(
            "Expected max_new_tokens to equal the positive padded response width."
        )
    if cfg.actor.model.encoder_seq_length != cfg.runner.seq_length:
        raise ValueError(
            "Expected actor encoder_seq_length to equal runner.seq_length."
        )
