# Dr. GRPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This extension implements [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) for single-turn math reasoning on RLinf `0.4.0`, commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`. It registers `adv_type: dr_grpo` and `loss_type: dr_grpo` through `RLINF_EXT_MODULE` and supplies a colocated FSDP training entry point.

## Scope

The estimator subtracts each prompt group's mean reward without standard-deviation normalization. The PPO-clipped policy loss divides the masked token sum by `B * L_max`, where `B` counts completions and `L_max` is the fixed padded response length. The bundled recipe leaves `algorithm.clip_log_ratio_min` and `algorithm.clip_log_ratio_max` unset; setting either adds a clamp before exponentiating the log ratio and changes the objective. The formula follows the [official implementation](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308).

- **Supported:** single-node colocated FSDP with padded batches and complete prompt groups per actor rank.
- **Out of scope:** multi-turn agents, Megatron, disaggregated placement, variable-length packing, advantage whitening, KL penalties, and entropy bonuses.

Launch through `python -m dr_grpo.train`, which automatically handles RLinf `0.4.0` custom advantage dispatch, rollout seed forwarding across SGLang versions, and SGLang `0.5.4` weight/KV-cache offload compatibility. Real-model GPU validation covers SGLang `0.5.4` only.

## Install

Requirements: an x86-64 Linux host with CUDA 12.8, a C/C++ toolchain, CMake, Git, and curl. If you only have the Hub checkout, run `git clone https://github.com/RLinf/RLinf.git ../RLinf` once from the RLinf-Hub root; if your RLinf checkout lives elsewhere, set `RLINF_REPO` to its absolute path first.

Run the commands below from the RLinf-Hub root to install RLinf `0.4.0` and the extension requirements (`--no-root` leaves system packages to the host; `TEST_BUILD=1` skips the Megatron native build for this FSDP recipe).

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

From the Hub root, run this block before downloading assets, training, or running verification tests, and repeat it in each fresh terminal or GPU allocation using the same RLinf checkout path. Keep your existing `CUDA_VISIBLE_DEVICES` setting (for example, from Slurm). The bundled Hydra config reads `DR_GRPO_MODEL_PATH`, `DR_GRPO_TRAIN_DATA`, and `DR_GRPO_OUTPUT_DIR`, so you can point them at existing local copies if you already have the assets.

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

The bundled Hydra recipe is [`configs/qwen2.5-1.5b-dr-grpo.yaml`](configs/qwen2.5-1.5b-dr-grpo.yaml). Inspect the resolved config on CPU after shell setup, before starting GPU workers.

```bash
python -m dr_grpo.train --cfg job --resolve
```

Expected output includes `adv_type: dr_grpo`, `loss_type: dr_grpo`, `return_logprobs: false`, and `save_full_model_weights: false`.

Use one GPU with at least 48 GB memory and 4 available CPU cores. After shell setup on that host, define this shell helper to start a private Ray head, forward Hydra overrides, and clean up its own Ray instance and temporary directory on exit.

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

The recipe runs 10 updates on the first 256 dataset rows: 8 prompts per rollout, 4 completions per prompt, a 512-token prompt limit, and a 1,024-token fixed padded response length. Actor/data seed is `1234`, rollout seed is `340771286`, and learning rate is `1e-6`.

Expected completion is `Step limit given by max_steps=10 reached. Stopping run` and `$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10/`, containing `actor/` and `data/`. Checkpoints use RLinf's distributed format; standalone full-model export is disabled.

To restore that checkpoint and complete one more update, use the same shell helper and environment. In a fresh shell, repeat Shell setup and define the helper again before this command.

```bash
run_dr_grpo runner.max_steps=11 \
  "runner.resume_dir=$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10"
```

Expected output includes restoration from step 10 and `global_step_11/`.

When overriding sequence lengths, keep `runner.seq_length - data.max_prompt_length`, `actor.model.encoder_seq_length - data.max_prompt_length`, and `algorithm.sampling_params.max_new_tokens` equal.

## Verify

After Shell setup, run the offline CPU unit tests from the Hub root.

```bash
python -m pytest -q algorithms/dr_grpo/tests/test_dr_grpo.py
```

Expected result: `40 passed, 1 skipped`; the CUDA test is opt-in. Tests cover reference losses and gradients, clipping with nonzero old-policy log probabilities, group centering, masks, microbatch/rank averaging, real registries, the actor adapter, Hydra composition, missing/unsupported settings, and version-specific rollout behavior.

Check extension loading and a backward pass in two CPU Ray processes.

```bash
python algorithms/dr_grpo/tests/ray_smoke.py
```

Expected result: two distinct process IDs followed by `DR_GRPO_RAY_OK`.

With a GPU available, run the optional CUDA objective check in the same environment.

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q \
  algorithms/dr_grpo/tests/test_dr_grpo.py -k gpu_objective
```

Expected result: `1 passed, 40 deselected`. This check compares loss and gradients with a CPU reference and verifies an optimizer update without loading a language model.

### Verification results

One H100 (80 GB) ran the pinned Qwen2.5-Math-1.5B recipe with Python `3.11.14`, PyTorch `2.8.0`, SGLang `0.5.4`, and Transformers `4.57.1`.

| Check | Result |
|---|---|
| Tests in a newly installed environment | CPU: `40 passed, 1 skipped`; two CPU Ray workers returned `DR_GRPO_RAY_OK`; CUDA loss and gradient check: `1 passed, 40 deselected` |
| Training and recovery | Trained for 10 updates, then loaded step 10 in a separate process and completed update 11. Both SGLang processes used seed `340771286`. |
| Checkpoint contents | All 338 Adam step counters and the dataloader batch count advanced from 10 to 11. All 339 model tensors were finite; 339 changed. |

After recovery, check both saved states on CPU from the Hub root.

```bash
python algorithms/dr_grpo/tests/verify_checkpoints.py "$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b" --steps 10 11
```

### Small held-out math comparison

Both Dr. GRPO and stock RLinf GRPO trained for 10 updates with the same model, dataset, batching, optimizer and configured seeds. The baseline used RLinf's GRPO advantage, actor loss and advantage normalization. After the first 5,000 JSONL rows, we selected the first 32 distinct prompts within the 512-token limit, excluding whitespace-normalized matches to the 256 training rows. Each model generated one greedy answer per prompt (up to 1,024 new tokens). RLinf's math verifier graded each answer against the dataset solutions.

| Completed updates | Dr. GRPO correct / 32 | GRPO correct / 32 |
|---:|---:|---:|
| 0 (shared initial model) | 6 | 6 |
| 5 | 9 | 9 |
| 10 | 10 | 4 |

At step 10, both models answered four questions correctly; Dr. GRPO alone answered six more. This diagnostic covers one training seed and a small sample from the same corpus. Broader task performance, multi-rank execution and sampling equivalence to uninterrupted training remain unverified.

Run the stock control from the same Hub shell. It uses the same seeded SGLang worker and starts its own Ray head. Its checkpoints go under `$DR_GRPO_OUTPUT_DIR/grpo-baseline/checkpoints/`.

```bash
python algorithms/dr_grpo/tests/grpo_baseline.py
```

From the Hub root, score the step-10 checkpoint. For the initial model, omit `--checkpoint` and write to `heldout-base.json`. To score the control, select `grpo-baseline/checkpoints/global_step_10` under the same output directory and write to `heldout-grpo-step10.json`. The JSON includes the dataset row, prompt hash, response and grade for each question.

```bash
python algorithms/dr_grpo/tests/evaluate_math.py \
  --model "$DR_GRPO_MODEL_PATH" --dataset "$DR_GRPO_TRAIN_DATA" \
  --checkpoint "$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10" \
  --output "$DR_GRPO_OUTPUT_DIR/heldout-step10.json"
```
