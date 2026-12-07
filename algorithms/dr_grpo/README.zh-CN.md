# RLinf 上的 Dr. GRPO

[English](README.md) | [简体中文](README.zh-CN.md)

本扩展在 RLinf `0.4.0`（commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`）上实现 [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) 单轮数学推理训练，通过 `RLINF_EXT_MODULE` 注册 `adv_type: dr_grpo` 和 `loss_type: dr_grpo`，并提供同卡部署的 FSDP 训练入口。

## 支持范围

优势估计只减去同一题目各回答的平均奖励，不除以标准差。策略损失使用 PPO 裁剪，将有效 token 的损失之和除以 `B * L_max`；`B` 是回答数量，`L_max` 是补齐后的固定回答长度。默认配置不设置 `algorithm.clip_log_ratio_min` 和 `algorithm.clip_log_ratio_max`，设置任一参数都会在取指数前额外裁剪对数概率比，从而改变目标函数。公式参照[官方实现](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308)。

- **已支持**：单节点同卡部署的 FSDP 与定长补齐（padded）张量，每个 actor rank 接收完整的题目分组。
- **暂不支持**：多轮 agent、Megatron、分离部署、变长打包、优势白化、KL 惩罚和熵奖励。

请通过 `python -m dr_grpo.train` 启动训练，该入口会自动处理 RLinf `0.4.0` 的自定义优势适配、各版本 SGLang 的 rollout 种子透传，以及 SGLang `0.5.4` 的权重与 KV 缓存卸载兼容。真实模型 GPU 验证仅覆盖 SGLang `0.5.4`。

## 安装

环境要求：x86-64 Linux 主机，已安装 CUDA 12.8、C/C++ 工具链、CMake、Git 和 curl。如果只有 RLinf-Hub 仓库，先在 RLinf-Hub 根目录运行一次 `git clone https://github.com/RLinf/RLinf.git ../RLinf`；如果 RLinf 源码在其他位置，先将 `RLINF_REPO` 设为其绝对路径。

在 RLinf-Hub 根目录执行以下命令，安装 RLinf `0.4.0` 与扩展依赖（`--no-root` 跳过系统包安装，由主机提供；`TEST_BUILD=1` 跳过本 FSDP 配置不需要的 Megatron 原生扩展构建）。

```bash
export RLINF_REPO="${RLINF_REPO:-$PWD/../RLinf}"
(
  cd "$RLINF_REPO" &&
  git checkout c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf &&
  TEST_BUILD=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
    --sglang 0.5.4 --transformers 4.57.1 --no-flash-attn --no-apex --no-root
) && "$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/dr_grpo/requirements.txt
```

## 设置终端环境

下载、训练和验证前，先在 Hub 根目录执行以下命令；新开终端或申请到 GPU 资源后也需使用同一 RLinf 路径重新执行。如果调度器（如 Slurm）已设置 `CUDA_VISIBLE_DEVICES`，保持不变即可。默认 Hydra 配置直接读取 `DR_GRPO_MODEL_PATH`、`DR_GRPO_TRAIN_DATA` 和 `DR_GRPO_OUTPUT_DIR`，本地已有文件时可直接指向对应路径。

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

预期输出为 `dr_grpo registered`。后续命令继续在这个终端中运行。

## 下载模型与数据集

将指定版本的公开模型和数据集下载到已被 Git 忽略的 `outputs/` 目录。

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir "$DR_GRPO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir "$(dirname "$DR_GRPO_TRAIN_DATA")"
```

## 运行训练

默认 Hydra 配置为 [`configs/qwen2.5-1.5b-dr-grpo.yaml`](configs/qwen2.5-1.5b-dr-grpo.yaml)。设置好终端环境后，先在 CPU 上检查展开结果，再启动 GPU worker。

```bash
python -m dr_grpo.train --cfg job --resolve
```

预期输出包含 `adv_type: dr_grpo`、`loss_type: dr_grpo`、`return_logprobs: false` 和 `save_full_model_weights: false`。

需要一张至少 48 GB 显存的 GPU 和 4 个可用 CPU 核心。在该主机设置好终端环境后，定义下方的 shell 函数，用于启动独立的 Ray head、透传 Hydra 参数，并在退出时清理自建的 Ray 实例和临时目录。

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

调用函数启动训练。

```bash
run_dr_grpo
```

配置读取数据集前 256 行，最多更新 10 次。每次 rollout 包含 8 道题，每题采样 4 个回答；prompt 上限为 512 token，固定回答长度为 1,024 token。actor 和数据种子为 `1234`，rollout 种子为 `340771286`，学习率为 `1e-6`。

预期完成信号是 `Step limit given by max_steps=10 reached. Stopping run`，以及 `$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10/`，其中包含 `actor/` 和 `data/`。checkpoint 使用 RLinf 的分布式格式，默认不额外导出完整模型权重。

从该 checkpoint 恢复并继续更新一步时，使用相同的终端环境和 shell 函数。新开终端后，先重新设置终端环境、定义函数，再执行以下命令。

```bash
run_dr_grpo runner.max_steps=11 \
  "runner.resume_dir=$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10"
```

预期日志显示从第 10 步恢复，并生成 `global_step_11/`。

调整序列长度时，需保持 `runner.seq_length - data.max_prompt_length`、`actor.model.encoder_seq_length - data.max_prompt_length` 和 `algorithm.sampling_params.max_new_tokens` 相等。

## 验证

设置好终端环境后，在 Hub 根目录运行离线 CPU 单元测试。

```bash
python -m pytest -q algorithms/dr_grpo/tests/test_dr_grpo.py
```

预期结果为 `40 passed, 1 skipped`，CUDA 测试需显式启用。测试覆盖参考损失与梯度、旧策略对数概率非零时的裁剪行为、组均值基线、mask、microbatch 与 rank 平均、真实注册接口、actor 适配、Hydra 配置、缺失或不支持的设置，以及不同版本的 rollout 行为。

在两个 CPU Ray 进程中检查扩展加载和反向传播。

```bash
python algorithms/dr_grpo/tests/ray_smoke.py
```

预期输出包含两个不同的进程 ID，最后为 `DR_GRPO_RAY_OK`。

有可用 GPU 时，在相同环境中运行可选的 CUDA 目标函数检查。

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q \
  algorithms/dr_grpo/tests/test_dr_grpo.py -k gpu_objective
```

预期结果为 `1 passed, 40 deselected`。该测试将损失和梯度与 CPU 参考结果对照，并检查优化器更新，不加载语言模型。

### 验证记录

在单张 H100（80 GB）上使用上文固定版本的 Qwen2.5-Math-1.5B 完成验证。环境为 Python `3.11.14`、PyTorch `2.8.0`、SGLang `0.5.4` 和 Transformers `4.57.1`。

| 检查项 | 结果 |
|---|---|
| 新装环境测试 | CPU 测试 `40 passed, 1 skipped`；两个 CPU Ray 进程返回 `DR_GRPO_RAY_OK`；CUDA 损失和梯度检查 `1 passed, 40 deselected` |
| 训练与恢复 | 完成 10 次更新，另起进程加载第 10 步断点，完成第 11 次更新。两个进程中的 SGLang 引擎实际种子均为 `340771286`。 |
| 断点内容 | 全部 338 个 Adam 步数计数器和数据批次计数均从 10 增至 11。339 个模型参数张量均为有限值，其中 339 个发生变化。 |

恢复完成后，在 Hub 根目录用 CPU 核对前后两个断点。

```bash
python algorithms/dr_grpo/tests/verify_checkpoints.py "$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b" --steps 10 11
```

### 数学留出题对照

Dr. GRPO 和 RLinf 自带的 GRPO 使用相同的模型、数据、批次设置、优化器和种子，各训练 10 步。基线使用 RLinf 的 GRPO 优势估计、actor 损失和优势归一化。跳过 JSONL 的前 5,000 行，从后续数据中顺序取 32 道不超过 512 个 token 的题。按统一空白字符后的题干去重，同时排除与训练所用前 256 行重复的题。每个模型对每道题贪心生成一次，最多生成 1,024 个新 token。评分使用 RLinf 的数学验证器和数据集参考答案。

| 已完成更新数 | Dr. GRPO 答对数（共 32 题） | GRPO 答对数（共 32 题） |
|---:|---:|---:|
| 0（同一初始模型） | 6 | 6 |
| 5 | 9 | 9 |
| 10 | 10 | 4 |

第 10 步两个模型共同答对 4 道，另有 6 道仅 Dr. GRPO 答对。本次对照仅覆盖一个训练种子和同一数据集中的少量留出题。更广泛的任务表现、多 rank 训练，以及断点恢复后采样结果与未中断运行的一致性仍待验证。

在同一个 Hub 终端启动标准 GRPO 对照。此命令会建立独立的 Ray 实例，使用相同的 SGLang 采样种子。基线断点保存在 `$DR_GRPO_OUTPUT_DIR/grpo-baseline/checkpoints/`。

```bash
python algorithms/dr_grpo/tests/grpo_baseline.py
```

在 Hub 根目录运行以下命令可评测第 10 步断点。评测初始模型时省略 `--checkpoint`，并将输出改为 `heldout-base.json`。评测基线时，改用同一输出目录下的 `grpo-baseline/checkpoints/global_step_10`，并将输出改为 `heldout-grpo-step10.json`。输出的 JSON 包含每道题的数据行号、题干哈希、模型回答和评分。

```bash
python algorithms/dr_grpo/tests/evaluate_math.py \
  --model "$DR_GRPO_MODEL_PATH" --dataset "$DR_GRPO_TRAIN_DATA" \
  --checkpoint "$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10" \
  --output "$DR_GRPO_OUTPUT_DIR/heldout-step10.json"
```
