# RLOO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This extension implements sequence-level REINFORCE Leave-One-Out (RLOO) for single-turn math reasoning on RLinf `0.4.0`, commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`. It registers `adv_type: rloo` and `loss_type: rloo` through `RLINF_EXT_MODULE`.

## Scope

For each prompt group, each completion's baseline is the mean reward of the other completions. The objective averages sequence log likelihoods weighted by leave-one-out advantages over completions: valid token log probabilities are summed within each response. This follows the sequence estimator in [Ahmadian et al., ACL 2024, section 2.3](https://aclanthology.org/2024.acl-long.662/), with verifier rewards and zero KL coefficient for this math recipe.

Each update consumes one fresh rollout batch with complete prompt groups. The defaults are one generation batch and no reward down-sampling. To set both explicitly on the command line, pass `+algorithm.max_num_gen_batches=1 +algorithm.down_sampling.do_down_sampling=false`. Training uses temperature 1, no forced minimum response length, and no advantage whitening or PPO ratio clipping. The recipe supports dense, single-node colocated FSDP; multi-turn, replay, multiple minibatch updates, KL/entropy regularization, Megatron, and dynamic packing are outside its scope. Sampling, model updates, rewards, and checkpoints use the pinned RLinf implementation; SGLang `0.5.4` uses a version-scoped weight/KV offload adapter. The supplied training entry point includes the actor hook required for custom reasoning advantages in this RLinf revision.

## Install

Start in the RLinf-Hub root on an x86-64 Linux host with CUDA 12.8, a C/C++ toolchain, CMake, Git, and curl installed. The commands assume the RLinf checkout is at `../RLinf`. If you only have the Hub checkout, run `git clone https://github.com/RLinf/RLinf.git ../RLinf` once from its root. If it is elsewhere, set `RLINF_REPO` to its absolute path first. `--no-root` leaves system packages to the host; `TEST_BUILD=1` skips the Megatron-specific native build for this FSDP recipe.

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
(
  set -e
  cd "$RLINF_REPO"
  git checkout c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf
  TEST_BUILD=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
    --sglang 0.5.4 --transformers 4.57.1 --no-flash-attn --no-apex --no-root
)
```

Installation reports conflicts in the legacy engine's dependency metadata. RLinf documents its FlashInfer/FFI override in the [pinned recipe](https://github.com/RLinf/RLinf/blob/c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf/requirements/agentic/sglang_0.5.4_cu12.txt).

From the same Hub root, install the extension requirements into the new environment.

```bash
"$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/rloo/requirements.txt
```

## Set up each shell

From the Hub root, run this block in each new terminal or GPU job. Set `RLINF_REPO` again if you use a different checkout. Use the same output directory when resuming a run.

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
source "$RLINF_REPO/.venv/bin/activate"
export PYTHONPATH="$PWD/algorithms/rloo${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=rloo
export RLOO_MODEL_PATH="$PWD/outputs/rloo_assets/model"
export RLOO_TRAIN_DATA="$PWD/outputs/rloo_assets/data/AReaL-boba-106k.jsonl"
export RLOO_OUTPUT_DIR="$PWD/outputs/rloo"
python -c "from rloo import register; register(); print('rloo registered')"
```

Expected output: `rloo registered`. The extension adds advantage and loss entries while preserving the built-in entries.

## Download the model and dataset

Download the pinned public model and dataset into the ignored `outputs/` directory.

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir "$RLOO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir "$(dirname "$RLOO_TRAIN_DATA")"
```

## Run training

Inspect the resolved [`configs/qwen2.5-1.5b-rloo.yaml`](configs/qwen2.5-1.5b-rloo.yaml) recipe on CPU.

```bash
python -m rloo.train --cfg job --resolve
```

Expected output includes `adv_type: rloo`, `loss_type: rloo`, `n_minibatches: 1`, and `save_full_model_weights: false`.

On a host with one GPU, at least 4 CPU cores and 64 GB RAM, complete [shell setup](#set-up-each-shell) and launch the two-update recipe. This recipe has run on a 48 GB A40 and an 80 GB H100. The launcher owns a private Ray head and gives its exact address to training and spawned SGLang workers. Preserve the scheduler's `CUDA_VISIBLE_DEVICES` setting.

```bash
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

After shell setup, run the offline objective, gradient, registration, actor and configuration checks from the Hub root.

```bash
python -m pip install pytest
python -m pytest -q algorithms/rloo/tests/test_rloo.py
python algorithms/rloo/tests/ray_smoke.py
```

At `a07ae84`, the CPU suite including the binary-policy comparison below reported `62 passed, 1 skipped`. Commit `c359070` recorded `61 passed, 1 skipped`. The CPU suite covers scalar leave-one-out references, sequence loss and gradients, empty responses, nonfinite padding, equal microbatch/rank averaging, and rejection of multiple updates or altered sampling distributions. The Ray check expects two distinct worker process IDs and `RLOO_RAY_OK`.

Run the optional CUDA numerical check inside a GPU allocation.

```bash
RLOO_GPU_SMOKE=1 python -m pytest -q algorithms/rloo/tests/test_rloo.py -k gpu_objective
```

The selected CUDA test is expected to report `1 passed, 62 deselected` on this test version.

### CPU comparison with plain REINFORCE

This check uses a binary policy with equal probabilities for actions 0 and 1. The reward equals the action. It enumerates all 16 ordered batches of four independent answers and measures the loss gradient with respect to the policy logit. Plain REINFORCE uses the raw reward with no baseline.

```bash
python -m pytest -q -s algorithms/rloo/tests/test_rloo.py::test_binary_policy_gradient_against_reinforce
```

| Estimator | Mean loss gradient | Population variance |
|---|---:|---:|
| RLOO | −0.250000 | 0.010417 |
| Plain REINFORCE | −0.250000 | 0.015625 |

The mean loss gradient across all 16 batches is exactly −0.25 for each estimator. The variance difference applies to this binary policy. Held-out math accuracy was not measured. For the language-model recipe, the [agreed integration scope](https://github.com/RLinf/RLinf/issues/1943#issuecomment-7312789069) covers short training and checkpoint recovery.

### H100 reproduction at `9f22e0e`

The results in the table below were recorded with a fresh Python `3.11.14` environment and one NVIDIA H100 with 80 GB GPU memory, with PyTorch `2.8.0`, SGLang `0.5.4`, and Transformers `4.57.1`. Verified public model, dataset, and package caches were reused, with dependencies downloaded through a public PyPI mirror. Both training phases ran through `python -m rloo.launch` with the pinned model, dataset, and configuration above.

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
