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

from collections.abc import Mapping

from omegaconf import DictConfig, OmegaConf

_MISSING = object()


def validate_config(cfg: DictConfig) -> None:
    """Require fresh on-policy batches and one full-batch optimizer update."""
    required = {
        "runner.task_type": "reasoning",
        "runner.enable_dynamic_batch_size": False,
        "runner.use_training_pipeline": False,
        "actor.training_backend": "fsdp",
        "actor.model.variable_seq_lengths": False,
        "actor.enable_dp_load_balance": False,
        "algorithm.adv_type": "rloo",
        "algorithm.loss_type": "rloo",
        "algorithm.normalize_advantages": False,
        "algorithm.use_valid_token_scale": False,
        "algorithm.kl_beta": 0.0,
        "algorithm.reinpp_kl_beta": 0.0,
        "algorithm.entropy_bonus": 0.0,
        "algorithm.importance_sampling_fix": False,
        "algorithm.n_minibatches": 1,
        "algorithm.clip_ratio_c": None,
        "critic.use_critic_model": False,
        "data.type": "math",
        "cluster.num_nodes": 1,
        "algorithm.sampling_params.do_sample": True,
        "algorithm.sampling_params.temperature": 1.0,
        "algorithm.sampling_params.top_p": 1.0,
        "algorithm.sampling_params.top_k": 1000000,
        "algorithm.sampling_params.min_new_tokens": 0,
        "algorithm.sampling_params.repetition_penalty": 1.0,
    }
    for path, expected in required.items():
        actual = OmegaConf.select(cfg, path, default=_MISSING)
        if actual is _MISSING:
            raise ValueError(f"Missing required setting: {path}.")
        if actual != expected:
            raise ValueError(f"Expected {path}={expected!r}, got {actual!r}.")
    gen_batches = cfg.algorithm.get("max_num_gen_batches", 1)
    if type(gen_batches) is not int or gen_batches != 1:
        raise ValueError(
            f"Expected algorithm.max_num_gen_batches to be the integer 1, got {gen_batches!r}."
        )
    down_sampling = cfg.algorithm.get("down_sampling", {})
    if not isinstance(down_sampling, Mapping):
        raise TypeError(
            "Expected algorithm.down_sampling to be a mapping. "
            "Omit it or set algorithm.down_sampling.do_down_sampling=false."
        )
    if down_sampling.get("do_down_sampling", False):
        raise ValueError("RLOO requires complete, unfiltered prompt groups.")
    if OmegaConf.select(
        cfg, "rollout.rollout_backend", default="sglang"
    ) == "sglang" and OmegaConf.select(cfg, "rollout.enforce_eager", default=False):
        raise ValueError(
            "SGLang FSDP weight synchronization requires rollout.enforce_eager=false."
        )
    if OmegaConf.select(cfg, "rollout.sampling_params") is not None:
        raise ValueError(
            "Expected rollout.sampling_params=null; use algorithm.sampling_params "
            "to keep rollout and actor sampling distributions aligned."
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
