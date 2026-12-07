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

"""Run the stock GRPO comparison with the Dr. GRPO recipe's seeded rollout worker."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def train() -> None:
    import hydra
    from dr_grpo.rollout import get_rollout_worker
    from rlinf import omegaconf_register
    from rlinf.config import validate_cfg
    from rlinf.data.datasets.reasoning import create_reasoning_datasets
    from rlinf.models.tokenization.hf import hf_tokenizer
    from rlinf.runners.reasoning_runner import ReasoningRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import ModelParallelComponentPlacement, PlacementMode
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor
    from rlinf.workers.reward.reward_worker import RewardWorker

    omegaconf_register()

    @hydra.main(
        version_base="1.1", config_path="../configs", config_name="qwen2.5-1.5b-dr-grpo"
    )
    def main(cfg):
        assert cfg.rollout.sglang.random_seed == 340771286
        cfg = validate_cfg(cfg)
        assert cfg.algorithm.adv_type == "grpo"
        assert cfg.algorithm.loss_type == "actor"
        assert cfg.algorithm.normalize_advantages is True
        cluster = Cluster(cluster_cfg=cfg.cluster)
        placement = ModelParallelComponentPlacement(cfg, cluster)
        assert placement.placement_mode == PlacementMode.COLLOCATED
        rollout = (
            get_rollout_worker(cfg)
            .create_group(cfg, placement)
            .launch(
                cluster,
                name=cfg.rollout.group_name,
                placement_strategy=placement.get_strategy("rollout"),
            )
        )
        actor = FSDPActor.create_group(cfg, placement).launch(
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

    main()


def launch() -> None:
    import ray

    overrides = [
        "algorithm.adv_type=grpo",
        "algorithm.loss_type=actor",
        "algorithm.normalize_advantages=true",
        "runner.experiment_name=grpo-baseline",
    ]
    with tempfile.TemporaryDirectory(prefix="grpo-", dir="/tmp") as directory:
        try:
            context = ray.init(
                address="local",
                num_cpus=4,
                num_gpus=1,
                include_dashboard=False,
                object_store_memory=1024**3,
                _temp_dir=directory,
            )
            env = dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"])
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    *overrides,
                    *sys.argv[1:],
                ],
                env=env,
                check=True,
            )
        finally:
            ray.shutdown()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        del sys.argv[1]
        train()
    else:
        launch()
