# RLOO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This extension implements sequence-level REINFORCE Leave-One-Out (RLOO) for single-turn math reasoning on RLinf `0.4.0`, commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`. It registers `adv_type: rloo` and `loss_type: rloo` through `RLINF_EXT_MODULE`.

## Scope

For each prompt group, each completion's baseline is the mean reward of the other completions. The objective averages sequence log likelihoods weighted by leave-one-out advantages over completions: valid token log probabilities are summed within each response. This follows the sequence estimator in [Ahmadian et al., ACL 2024, section 2.3](https://aclanthology.org/2024.acl-long.662/), with verifier rewards and zero KL coefficient for this math recipe.

Training uses one optimizer update per fresh rollout batch, temperature 1, no forced minimum response length, and no advantage whitening or PPO ratio clipping. The recipe supports dense, single-node colocated FSDP; multi-turn, replay, multiple minibatch updates, KL/entropy regularization, Megatron, and dynamic packing are outside its scope. Sampling, model updates, rewards, and checkpoints use the pinned RLinf implementation; SGLang `0.5.4` uses a version-scoped weight/KV offload adapter. The supplied training entry point includes the actor hook required for custom reasoning advantages in this RLinf revision.

## Install

Start in the RLinf-Hub root on an x86-64 Linux host with CUDA 12.8, a C/C++ toolchain, CMake, Git, and curl installed. Set `RLINF_REPO` to your RLinf checkout, then install its agentic environment and the RLinf package. `--no-root` leaves system packages to the host; `TEST_BUILD=1` skips the Megatron-specific native build for this FSDP recipe.

```bash
RLINF_HUB_ROOT=$PWD
cd "$RLINF_REPO"
git checkout c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf
TEST_BUILD=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
  --sglang 0.5.4 --transformers 4.57.1 --no-flash-attn --no-apex --no-root
source .venv/bin/activate
```

Installation reports conflicts in the legacy engine's dependency metadata. RLinf documents its FlashInfer/FFI override in the [pinned recipe](https://github.com/RLinf/RLinf/blob/c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf/requirements/agentic/sglang_0.5.4_cu12.txt).

Return to the RLinf-Hub root for the remaining commands. Install the extension requirements and register it in each process.

```bash
cd "$RLINF_HUB_ROOT"
python -m pip install -r algorithms/rloo/requirements.txt
export PYTHONPATH="$PWD/algorithms/rloo${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rloo
python -c "from rloo import register; register(); print('rloo registered')"
```

Expected output: `rloo registered`. The extension adds advantage and loss entries while preserving the built-in entries.

## Download assets

Download the pinned public model and dataset into the ignored `outputs/` directory.

```bash
mkdir -p outputs/rloo_assets
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir outputs/rloo_assets/model
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir outputs/rloo_assets/data
export RLOO_MODEL_PATH="$PWD/outputs/rloo_assets/model"
export RLOO_TRAIN_DATA="$PWD/outputs/rloo_assets/data/AReaL-boba-106k.jsonl"
```

## Run training

Inspect the resolved recipe without allocating GPUs.

```bash
python -m rloo.train --cfg job --resolve
```

Expected output includes `adv_type: rloo`, `loss_type: rloo`, `n_minibatches: 1`, and `save_full_model_weights: false`.

Inside a single-GPU allocation with at least 4 CPU cores and 64 GB RAM, launch the two-update recipe. The launcher owns a private Ray head and gives its exact address to training and spawned SGLang workers. Preserve the scheduler's `CUDA_VISIBLE_DEVICES` setting.

```bash
export RLOO_OUTPUT_DIR="$PWD/outputs/rloo"
python -m rloo.launch
```

The recipe uses the first 256 dataset rows, 8 prompts with 4 completions each, actor/data seed `1234`, rollout seed `340771286`, and learning rate `1e-6`. The prompt limit is 512 tokens and response capacity is 1,024 tokens. The expected completion message is `Step limit given by max_steps=2 reached. Stopping run`; the output contains `rloo-qwen2.5-math-1.5b/checkpoints/global_step_2/actor/` and `data/data.pt`.

Resume the saved state in a separate process and complete one additional update. `runner.max_steps` counts total updates, including the two already saved.

```bash
python -m rloo.launch runner.max_steps=3 \
  "runner.resume_dir=$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2"
```

Expected output includes `Setting global step to 2`, the step-3 completion message, and a `global_step_3/` checkpoint. Checkpoints use RLinf's distributed format; the standalone full-model export is disabled.

## Verify

Run the offline objective, gradient, registry, actor-hook, and config checks from the Hub root.

```bash
python -m pip install pytest
python -m pytest -q algorithms/rloo/tests/test_rloo.py
python algorithms/rloo/tests/ray_smoke.py
```

The CPU suite covers scalar leave-one-out references, sequence loss and gradients, empty responses, nonfinite padding, equal microbatch/rank averaging, and rejection of multiple updates or altered sampling distributions. The Ray check expects two distinct worker process IDs and `RLOO_RAY_OK`.

Run the optional CUDA numerical check inside a GPU allocation.

```bash
RLOO_GPU_SMOKE=1 python -m pytest -q algorithms/rloo/tests/test_rloo.py -k gpu_objective
```

Independent reproduction used a fresh Python `3.11.14` environment and one NVIDIA H100 with 80 GB GPU memory, with PyTorch `2.8.0`, SGLang `0.5.4`, and Transformers `4.57.1`. Verified public model, dataset, and package caches were reused, with dependencies downloaded through a public PyPI mirror. Both training phases ran through `python -m rloo.launch` with the pinned model, dataset, and configuration above.

| Check | Observed result |
|---|---|
| Offline CPU tests | `44 passed, 1 skipped` (optional CUDA test) |
| CPU Ray registration | Two distinct workers; `RLOO_RAY_OK` |
| CUDA objective test | `1 passed, 44 deselected` |
| Fresh GPU training | Completed 2 optimizer updates; saved `global_step_2` |
| Checkpoint restore | Loaded step 2 and completed update 3; all 338 Adam step counters and the data batch counter advanced from 2 to 3 |
| Saved model | All 339 tensors were finite and changed after the resumed update |
| Rollout seed | Actual SGLang engine seed was `340771286` in both phases |

The public Ray, CUDA, fresh training, and resumed training commands exited successfully, and saved checkpoint validation passed. An earlier A40 (48 GB) run also covered two updates followed by checkpoint recovery with the same default recipe. Task-performance comparisons and paper-scale RLHF reproduction remain unverified.
