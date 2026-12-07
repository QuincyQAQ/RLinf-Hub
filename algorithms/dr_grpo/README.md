# Dr. GRPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This extension implements [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) for single-turn math reasoning on RLinf `0.4.0`, commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`. It registers `adv_type: dr_grpo` and `loss_type: dr_grpo` through `RLINF_EXT_MODULE` and supplies a colocated FSDP training entry point.

## Scope

The estimator subtracts each prompt group's mean reward without standard-deviation normalization. The PPO-clipped policy loss divides the masked token sum by `B * L_max`, where `B` counts completions and `L_max` is the fixed padded response width. The bundled recipe leaves `algorithm.clip_log_ratio_min` and `algorithm.clip_log_ratio_max` unset. Setting either adds a clamp before exponentiating the log ratio and changes the objective. The formula follows the [official implementation](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308).

The recipe supports single-node colocated FSDP with complete prompt groups per actor rank. Multi-turn agents, Megatron, disaggregated placement, variable-length packing, advantage whitening, KL penalties, and entropy bonuses are outside its scope. The supplied actor adapter handles custom reasoning advantages on the pinned RLinf revision. SGLang `0.5.4` uses a two-tag offload adapter; the configured seed is forwarded on all SGLang versions, with real-model validation limited to `0.5.4`.

## Install

Start in the RLinf-Hub root on x86-64 Linux with CUDA 12.8, a C/C++ toolchain, CMake, Git, and curl installed. If you only have the Hub checkout, run `git clone https://github.com/RLinf/RLinf.git ../RLinf` once from its root. For an existing checkout elsewhere, set `RLINF_REPO` to its absolute path. `--no-root` leaves system packages to the host; `TEST_BUILD=1` skips the Megatron-specific native build for this FSDP recipe.

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
(
  cd "$RLINF_REPO" &&
  git checkout c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf &&
  TEST_BUILD=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
    --sglang 0.5.4 --transformers 4.57.1 --no-flash-attn --no-apex --no-root
) && "$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/dr_grpo/requirements.txt
```

## Shell setup

From the Hub root, run this block before the download, training, and verification commands. Repeat it in each fresh terminal or GPU allocation, using the same RLinf checkout path. Preserve the device visibility assigned to your process.

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
source "$RLINF_REPO/.venv/bin/activate"
export PYTHONPATH="$PWD/algorithms/dr_grpo${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=dr_grpo
export DR_GRPO_MODEL_PATH="$PWD/outputs/dr_grpo_assets/model"
export DR_GRPO_TRAIN_DATA="$PWD/outputs/dr_grpo_assets/data/AReaL-boba-106k.jsonl"
export DR_GRPO_OUTPUT_DIR="$PWD/outputs/dr_grpo"
python -c "from dr_grpo import register; register(); print('dr_grpo registered')"
```

Expected output: `dr_grpo registered`. Keep this shell open for the remaining commands.

## Download model and dataset

Download the pinned public assets into the ignored `outputs/` directory.

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir "$DR_GRPO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir "$(dirname "$DR_GRPO_TRAIN_DATA")"
```

## Run training

The bundled Hydra recipe is [`configs/qwen2.5-1.5b-dr-grpo.yaml`](configs/qwen2.5-1.5b-dr-grpo.yaml). Inspect it after shell setup, before starting GPU workers.

```bash
python -m dr_grpo.train --cfg job --resolve
```

Expected output includes `adv_type: dr_grpo`, `loss_type: dr_grpo`, `return_logprobs: false`, and `save_full_model_weights: false`.

Use one GPU with at least 48 GB memory and 4 available CPU cores. After shell setup on that host, define and run this shell helper. It starts a private Ray head, forwards Hydra overrides, and cleans up its own Ray instance and temporary directory on exit.

```bash
run_dr_grpo() {
  python - "$@" <<'PYTHON'
import subprocess
import sys
import tempfile
import os
import ray

with tempfile.TemporaryDirectory(prefix="drg-", dir="/tmp") as directory:
    try:
        context = ray.init(address="local", num_cpus=4, num_gpus=1,
                           include_dashboard=False, object_store_memory=1024**3,
                           _temp_dir=directory)
        env = dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"])
        subprocess.run([sys.executable, "-m", "dr_grpo.train", *sys.argv[1:]],
                       env=env, check=True)
    finally:
        ray.shutdown()
PYTHON
}
```

Start the recipe with the helper.

```bash
run_dr_grpo
```

The recipe runs 10 updates on the first 256 dataset rows: 8 prompts per rollout, 4 completions per prompt, a 512-token prompt limit, and a 1,024-token fixed padded response width. Actor/data seed is `1234`, rollout seed is `340771286`, and learning rate is `1e-6`.

Expected completion is `Step limit given by max_steps=10 reached. Stopping run` and `$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10/`, containing `actor/` and `data/`. Checkpoints use RLinf's distributed format; standalone full-model export is disabled.

To restore that checkpoint and complete one more update, use the same shell helper and environment. In a fresh shell, repeat Shell setup and define the helper again before this command.

```bash
run_dr_grpo runner.max_steps=11 \
  "runner.resume_dir=$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10"
```

Expected output includes restoration from step 10 and `global_step_11/`. When changing lengths, keep `runner.seq_length - data.max_prompt_length`, `actor.model.encoder_seq_length - data.max_prompt_length`, and `algorithm.sampling_params.max_new_tokens` equal.

## Verify

After Shell setup, run the offline CPU contract tests from the Hub root.

```bash
python -m pytest -q algorithms/dr_grpo/tests/test_dr_grpo.py
```

Expected result: `40 passed, 1 skipped`; the CUDA test is opt-in. Tests cover reference losses and gradients, clipping with nonzero old-policy log probabilities, group centering, masks, microbatch/rank averaging, real registries, the actor adapter, Hydra composition, missing/unsupported settings, and version-specific rollout behavior.

Check extension loading and backward in two CPU Ray processes.

```bash
python algorithms/dr_grpo/tests/ray_smoke.py
```

Expected result: two distinct process IDs followed by `DR_GRPO_RAY_OK`.

With a GPU available, run the optional CUDA objective check in the same environment.

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q \
  algorithms/dr_grpo/tests/test_dr_grpo.py -k gpu_objective
```

Expected result on this test version: `1 passed, 40 deselected`. This check compares loss and gradients with a CPU reference and verifies an optimizer update without loading a language model.

### Verification evidence

| Level | Observed result |
|---|---|
| Offline CPU | `f58f8ef`: `40 passed, 1 skipped`; CPU/Ray environment: Python `3.12.13`, Torch `2.10.0+cu128` on CPU, Hydra `1.3.8`, Ray `2.60.1` |
| Ray | Two distinct CPU workers; `DR_GRPO_RAY_OK` |
| CUDA objective | Historical A40 check: `1 passed, 27 deselected` on an earlier 28-test version; Torch `2.7.1+cu126` |
| Real-model training | A40 48 GB, Python `3.11.9`, Torch `2.8.0+cu128`, SGLang `0.5.4`: 10 updates; all 339 model tensors finite and changed between steps 5 and 10 |
| Separate-process restore | Earlier source: restore step 2 and complete step 3; actual engine seed `340771286` in both phases; all 338 Adam counters and the data batch count advance from 2 to 3 |
| Task-level benchmarks | Controlled algorithm comparisons and held-out performance unverified |

The A40 smoke runs took 10 updates each. Dr. GRPO and the GRPO baseline logged rewards of −0.8125 and −1.0 at step 0, and −0.875 for both at step 8. They used different rollout seeds. The nine logged steps show the behavior of those two runs. See “Historical training smoke scalars (independent runs)” for the full reward, loss and gradient-norm series, and the adjacent section for the step 2→3 recovery record. [PR #4 verification evidence](https://github.com/RLinf/RLinf-Hub/pull/4)

The restore outputs passed a corrected CPU check after private validation-script failures; the PR description retains those failures and the detailed evidence. The review fixes have CPU regression coverage; real-model GPU training has not been repeated after them. Multi-rank GPU execution and equivalence to uninterrupted sampling remain unverified.
