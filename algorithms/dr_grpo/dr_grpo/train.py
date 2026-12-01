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

"""Launch single-node, colocated Dr. GRPO with the standard reasoning runner."""

import os

import hydra
from omegaconf import DictConfig
from rlinf import omegaconf_register

from . import register
from .config import validate_config

# Hydra resolves --cfg before calling main.
omegaconf_register()


@hydra.main(
    version_base="1.1", config_path="../configs", config_name="qwen2.5-1.5b-dr-grpo"
)
def main(cfg: DictConfig) -> None:
    """Create the custom actor and reuse RLinf's data, reward, rollout, and runner."""
    from rlinf.config import validate_cfg
    from rlinf.data.datasets.reasoning import create_reasoning_datasets
    from rlinf.models.tokenization.hf import hf_tokenizer
    from rlinf.runners.reasoning_runner import ReasoningRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import ModelParallelComponentPlacement, PlacementMode
    from rlinf.workers.reward.reward_worker import RewardWorker

    from .actor import DrGRPOFSDPActor
    from .rollout import get_rollout_worker

    os.environ["RLINF_EXT_MODULE"] = "dr_grpo"
    register()
    validate_config(cfg)
    cfg = validate_cfg(cfg)
    validate_config(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    if placement.placement_mode != PlacementMode.COLLOCATED:
        raise ValueError(
            "Dr. GRPO requires colocated actor, rollout, and reward workers."
        )
    rollout = (
        get_rollout_worker(cfg)
        .create_group(cfg, placement)
        .launch(
            cluster,
            name=cfg.rollout.group_name,
            placement_strategy=placement.get_strategy("rollout"),
        )
    )
    actor = DrGRPOFSDPActor.create_group(cfg, placement).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    reward = RewardWorker.create_group(cfg).launch(
        cluster,
        name=cfg.reward.group_name,
        placement_strategy=placement.get_strategy("reward"),
    )
    tokenizer = hf_tokenizer(cfg.actor.tokenizer.tokenizer_model)
    train_dataset, val_dataset = create_reasoning_datasets(cfg, tokenizer)
    runner = ReasoningRunner(
        cfg=cfg,
        placement=placement,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        rollout=rollout,
        actor_inference=None,
        actor=actor,
        reward=reward,
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
