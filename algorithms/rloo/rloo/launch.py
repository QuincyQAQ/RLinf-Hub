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

"""Own a private one-GPU Ray head and forward Hydra overrides to training."""

import os
import signal
import subprocess
import sys
import tempfile
from contextlib import nullcontext


def main() -> None:
    """Launch one training child and clean up only this launcher’s Ray instance."""
    import ray

    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    ray_tmpdir = os.environ.get("RAY_TMPDIR")
    temporary_dir = (
        nullcontext(ray_tmpdir)
        if ray_tmpdir
        else tempfile.TemporaryDirectory(prefix="rl-", dir="/tmp")
    )
    with temporary_dir as temp_dir:
        child = None
        try:
            context = ray.init(
                address="local",
                num_cpus=4,
                num_gpus=1,
                include_dashboard=False,
                object_store_memory=1024**3,
                _temp_dir=temp_dir,
            )
            env = dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"])
            child = subprocess.Popen(
                [sys.executable, "-m", "rloo.train", *sys.argv[1:]], env=env
            )
            if code := child.wait():
                raise SystemExit(code)
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            ray.shutdown()


if __name__ == "__main__":
    main()
