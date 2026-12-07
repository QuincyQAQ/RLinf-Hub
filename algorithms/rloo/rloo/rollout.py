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

"""Select the rollout worker with SGLang 0.5.4's two-tag offload protocol."""

from __future__ import annotations

from importlib.metadata import version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from rlinf.scheduler import Worker


class SGLangSeedMixin:
    """Forward the configured rollout seed to every SGLang worker version."""

    def _build_server_args(self) -> dict[str, Any]:
        args = super()._build_server_args()
        seed = self._cfg_rollout.sglang.get("random_seed")
        if seed is not None:
            args["random_seed"] = int(seed)
        self.log_info(f"RLOO_EFFECTIVE_ROLLOUT_SEED={args['random_seed']}")
        return args


class SGLang054MemoryTags:
    """Keep CUDA graphs resident; 0.5.4 offloads only weights and KV cache."""

    async def offload_engine(self) -> None:
        if not self._is_model_instance_entry:
            return
        assert self.weight_reload == "sync"
        await self._backend.offload(tags=["weights", "kv_cache"])

    async def onload_kv_cudagraph(self) -> None:
        if not self._is_model_instance_entry:
            return
        await self._backend.onload(tags=["kv_cache"])


def get_rollout_worker(cfg: DictConfig) -> type[Worker]:
    """Forward SGLang seeds and adapt the pinned old engine's memory tags."""
    from rlinf.workers.rollout.utils import get_rollout_backend_worker

    worker_cls = get_rollout_backend_worker(cfg)
    if cfg.rollout.rollout_backend != "sglang":
        return worker_cls

    class SeededSGLangWorker(SGLangSeedMixin, worker_cls):
        pass

    if version("sglang") != "0.5.4":
        return SeededSGLangWorker

    class SGLang054Worker(SGLang054MemoryTags, SeededSGLangWorker):
        pass

    return SGLang054Worker
