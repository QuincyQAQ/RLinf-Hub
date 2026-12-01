# Dr. GRPO for RLinf

[English](README.md) | [简体中文](README.zh-CN.md)

This extension implements [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) for single-turn math reasoning with a dedicated FSDP launcher. The single-GPU recipe has passed 10 training updates on an NVIDIA A40. CPU validation uses RLinf `0.4.0` at commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`.

## Scope

The estimator subtracts each prompt group's mean reward without dividing by its standard deviation. The policy loss reuses RLinf's PPO clipping and divides the masked token sum by `B * L_max`, where `B` counts completions in the batch and `L_max` is the fixed padded response capacity. Advantage whitening, variable-length packing, KL penalties, and entropy bonuses are disabled.

The recipe supports single-node, colocated FSDP training with complete prompt groups on each actor rank. Multi-turn agents, Megatron, and disaggregated placement are outside its scope. The formula follows the [official implementation](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308).

## Install

Start in the RLinf-Hub root. Set `RLINF_REPO` to your RLinf checkout, then install its agentic environment and the RLinf package. `TEST_BUILD=1` skips the Megatron-specific native build; this recipe uses FSDP and PyTorch attention.

```bash
RLINF_HUB_ROOT=$PWD
cd "$RLINF_REPO"
git checkout c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf
TEST_BUILD=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
  --sglang 0.5.4 --transformers 4.57.1 --no-flash-attn --no-apex
source .venv/bin/activate
```

Return to the RLinf-Hub root for the remaining commands. Install the extension requirements and register it in each process.

```bash
cd "$RLINF_HUB_ROOT"
python -m pip install -r algorithms/dr_grpo/requirements.txt
export PYTHONPATH="$PWD/algorithms/dr_grpo${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=dr_grpo
python -c "from dr_grpo import register; register(); print('dr_grpo registered')"
```

Expected output: `dr_grpo registered`. The extension adds advantage and loss entries while preserving the built-in entries.

## Download assets

Download the pinned public model and dataset into the ignored `outputs/` directory.

```bash
mkdir -p outputs/dr_grpo_assets
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir outputs/dr_grpo_assets/model
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir outputs/dr_grpo_assets/data
export DR_GRPO_MODEL_PATH="$PWD/outputs/dr_grpo_assets/model"
export DR_GRPO_TRAIN_DATA="$PWD/outputs/dr_grpo_assets/data/AReaL-boba-106k.jsonl"
```

## Run training

Inspect the resolved recipe before allocating GPUs.

```bash
python -m dr_grpo.train --cfg job --resolve
```

Expected output includes `return_logprobs: false` and `save_full_model_weights: false`.

The recipe has been validated on one NVIDIA A40 with 48 GB of GPU memory.

Run the following command inside your allocation to start a private Ray head and train with its explicit address. SGLang's spawned workers inherit that address. Preserve the scheduler's `CUDA_VISIBLE_DEVICES` setting.

```bash
export RAY_TMPDIR="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/dr-grpo-ray.XXXXXXXX")"
python - <<'PY'
import os
import subprocess
import sys
import ray

try:
    context = ray.init(address="local", num_cpus=4, num_gpus=1,
                       include_dashboard=False, object_store_memory=1024**3,
                       _temp_dir=os.environ["RAY_TMPDIR"])
    env = dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"])
    subprocess.run([sys.executable, "-m", "dr_grpo.train"], env=env, check=True)
finally:
    ray.shutdown()
PY
```

The recipe runs up to 10 updates on the first 256 dataset rows, with 8 prompts per rollout, 4 completions per prompt, a 512-token prompt limit, and a 1,024-token response capacity.

It uses actor/data seed `1234`, recorded rollout seed `340771286`, and learning rate `1e-6`.

Set `DR_GRPO_OUTPUT_DIR` to change the output root (default: `./outputs/dr_grpo`). Expected completion is the log message `Step limit given by max_steps=10 reached. Stopping run` and a `dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10/` directory under that root, containing `actor/` and `data/`.

Checkpoints use RLinf's distributed format. `actor.fsdp_config.save_full_model_weights=false` matches the GPU validation runs and disables the additional standalone `full_weights.pt` export.

Keep `runner.seq_length - data.max_prompt_length`, `actor.model.encoder_seq_length - data.max_prompt_length`, and `algorithm.sampling_params.max_new_tokens` equal. The registered loss uses the dense response width as its constant denominator.

The pinned RLinf reasoning preprocessor accepts a fixed set of advantage names, so this entry calls the registered estimator directly and reuses RLinf's model update and checkpoint paths. For SGLang `0.5.4`, this recipe uses a compatibility worker that offloads weights and KV cache while retaining CUDA graphs on the GPU.

## Verify

Run the CPU tests from the Hub root with RLinf installed.

```bash
python -m pytest -q algorithms/dr_grpo/tests/test_dr_grpo.py
```

Expected result: `31 passed, 1 skipped` (the CUDA test is opt-in). Tests cover scalar-reference loss and gradient equality, group centering, padding, empty masks, equal-sized microbatch/rank averaging, real registry calls, actor input mapping, Hydra composition and resolved CLI output, and rejected configurations. The actor-hook tests initialize only the hook's state; they do not load a model or create GPU workers.

Run automatic extension loading and loss backward in two CPU Ray processes.

```bash
python algorithms/dr_grpo/tests/ray_smoke.py
```

Expected result: two distinct process IDs followed by `DR_GRPO_RAY_OK`.

CPU tests and the two-process Ray check passed on Linux x86-64 with Python `3.12.13`, Torch `2.10.0+cu128` running on CPU, Hydra `1.3.8`, and Ray `2.60.1`. Task-level reward comparisons remain unverified; the 10-update recipe is a smoke configuration.

A real two-update training check passed on one NVIDIA A40 with Python `3.11.9`, Torch `2.8.0+cu128`, and SGLang `0.5.4` (Slurm job `14251278`). It used 2 prompts, 4 completions per prompt, sequence length 768, a 256-token prompt limit, and a 512-token response capacity.

Both checkpoints were complete; all 339 saved model tensors were finite and changed between steps, and Adam step counters reached 2. The job took `3 min 41 s`, including startup, checkpoint writes, and verification. The two-update capacity check with the full batch and response capacity also passed on A40 (job `14251476`, `4 min 55 s`).

The full recipe completed 10 updates on A40 in `9 min 45 s` (job `14251544`). Checkpoints at steps 5 and 10 contained 339 finite model tensors, all changed between those steps, with Adam counters reaching 10.

These job timings include startup, checkpoint writes, and verification. The recorded sampling seed is fixed in the recipe for reproduction.

A separate GRPO run also completed 10 updates in `10 min 12 s` (job `14251690`), with the same checkpoint checks passing. Its rollout seed was `829346417`, while Dr. GRPO used `340771286`.

These are independent execution checks; controlled algorithm comparisons and held-out task performance remain unverified.

The seed-forwarding fix was tested on A40 with two training updates, followed by a separate process that resumed step 2 and completed step 3 (jobs `14254523` and `14255045`). Both SGLang engine instances used seed `340771286`.

All 339 saved model tensors were finite and changed between steps 2 and 3; all 338 Adam counters and the dataloader batch count advanced from 2 to 3. Ten sampled Adam moment tensors per checkpoint were finite and nonzero.

Both jobs retain Slurm exit code `1:0`: the first hit a private Ray socket path limit before restore, and the second failed an optional-log assertion after training and model checks succeeded. The corrected CPU checkpoint check passed without further training changes. Restore testing covers continued training; equivalence to uninterrupted sampling remains unverified.

Run the CUDA objective check inside a GPU allocation.

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q \
  algorithms/dr_grpo/tests/test_dr_grpo.py -k gpu_objective
```

The CUDA test passed on an NVIDIA A40 with Torch `2.7.1+cu126`, CUDA `12.6`, and driver `575.57.08`: `1 passed, 27 deselected` in `16.67 s`, Slurm job `14248173`. It checks the registered objective and gradients against the CPU reference and verifies an optimizer update; it does not load the language model.
