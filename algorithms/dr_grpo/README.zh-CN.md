# RLinf 上的 Dr. GRPO

[English](README.md) | [简体中文](README.zh-CN.md)

本扩展提供 [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) 的单轮数学推理训练配置，适用于 RLinf `0.4.0`，提交为 `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`。扩展通过 `RLINF_EXT_MODULE` 注册 `adv_type: dr_grpo` 和 `loss_type: dr_grpo`，并提供同卡部署的 FSDP 训练入口。

## 支持范围

优势估计只减去同一题目各回答的平均奖励，不除以标准差。策略损失使用 PPO 裁剪，将有效 token 的损失之和除以 `B * L_max`；`B` 是回答数量，`L_max` 是补齐后的固定回答宽度。本配方默认不设置 `algorithm.clip_log_ratio_min` 和 `algorithm.clip_log_ratio_max`。设置任一参数都会在取指数前额外裁剪对数概率比，从而改变目标函数。公式参照[官方实现](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308)。

配置支持单节点、同卡部署的 FSDP，各 actor rank 接收完整的题目分组。多轮 agent、Megatron、分离部署、变长打包、优势白化、KL 惩罚和熵奖励均不在支持范围内。入口自带 actor 适配，处理指定 RLinf 版本的自定义优势计算。SGLang `0.5.4` 使用双标签卸载适配；所有 SGLang 版本都会接收配置中的种子，真实模型验证仅覆盖 `0.5.4`。

## 安装

从 RLinf-Hub 根目录开始。主机需为 x86-64 Linux，并已安装 CUDA 12.8、C/C++ 工具链、CMake、Git 和 curl。如果目前只有 RLinf-Hub，请先在其根目录运行一次 `git clone https://github.com/RLinf/RLinf.git ../RLinf`。已有其他位置的源码时，将 `RLINF_REPO` 设为其绝对路径。`--no-root` 跳过系统包安装，由主机提供；`TEST_BUILD=1` 跳过本 FSDP 配置不需要的 Megatron 原生扩展构建。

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

下载、训练和验证前，先在 Hub 根目录执行以下命令。新开终端或申请到 GPU 资源后都需重新执行，使用同一 RLinf 路径。保留进程获分配的设备可见性设置。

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

随附的 Hydra 配置为 [`configs/qwen2.5-1.5b-dr-grpo.yaml`](configs/qwen2.5-1.5b-dr-grpo.yaml)。设置好终端环境后，先检查展开结果，再启动 GPU worker。

```bash
python -m dr_grpo.train --cfg job --resolve
```

预期输出包含 `adv_type: dr_grpo`、`loss_type: dr_grpo`、`return_logprobs: false` 和 `save_full_model_weights: false`。

需要一张至少 48 GB 显存的 GPU 和 4 个可用 CPU 核心。在该主机设置好终端环境后，定义并运行下方的 shell 函数。函数启动独立的 Ray head，将 Hydra 参数传给训练进程，退出时清理自己创建的 Ray 实例和临时目录。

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

配置读取数据集前 256 行，最多更新 10 次。每次 rollout 包含 8 道题，每题采样 4 个回答；prompt 上限为 512 token，固定回答宽度为 1,024 token。actor 和数据种子为 `1234`，rollout 种子为 `340771286`，学习率为 `1e-6`。

预期完成信号是 `Step limit given by max_steps=10 reached. Stopping run`，以及 `$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10/`，其中包含 `actor/` 和 `data/`。checkpoint 使用 RLinf 的分布式格式，关闭独立的完整模型导出。

从该 checkpoint 恢复并继续更新一步时，使用相同的终端环境和 shell 函数。新开终端后，先重新设置终端环境、定义函数，再执行以下命令。

```bash
run_dr_grpo runner.max_steps=11 \
  "runner.resume_dir=$DR_GRPO_OUTPUT_DIR/dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10"
```

预期日志显示从第 10 步恢复，并生成 `global_step_11/`。调整长度时，保持 `runner.seq_length - data.max_prompt_length`、`actor.model.encoder_seq_length - data.max_prompt_length` 和 `algorithm.sampling_params.max_new_tokens` 相等。

## 验证

设置好终端环境后，在 Hub 根目录运行 CPU 契约测试。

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

当前测试版本的预期结果为 `1 passed, 40 deselected`。该测试将损失和梯度与 CPU 参考结果对照，并检查优化器更新，不加载语言模型。

### 验证记录

| 层级 | 已观察到的结果 |
|---|---|
| CPU 离线测试 | `f58f8ef`：`40 passed, 1 skipped`；CPU/Ray 环境为 Python `3.12.13`、Torch `2.10.0+cu128`（使用 CPU）、Hydra `1.3.8`、Ray `2.60.1` |
| Ray | 两个不同的 CPU worker；`DR_GRPO_RAY_OK` |
| CUDA 目标函数 | 历史 A40 检查：`1 passed, 27 deselected`，来自较早的 28 项测试版本；Torch `2.7.1+cu126` |
| 真实模型训练 | A40 48 GB、Python `3.11.9`、Torch `2.8.0+cu128`、SGLang `0.5.4`：完成 10 次更新；第 5、10 步的 339 个模型张量均有限且发生变化 |
| 独立进程恢复 | 较早版本从第 2 步恢复并完成第 3 步；两个引擎的实际种子均为 `340771286`；338 个 Adam 计数和数据 batch 计数均从 2 增至 3 |
| 任务级评测 | 受控算法比较和留出集表现尚未验证 |

两次 A40 短训各完成了 10 次更新。第 0 步记录的奖励分别为 −0.8125（Dr. GRPO）和 −1.0（GRPO 基线），第 8 步均为 −0.875。两次采样使用不同的随机种子，这 9 个记录点描述的是各自的训练过程。展开 PR 正文中的“Historical training smoke scalars (independent runs)”可查看逐步奖励、损失和梯度范数，下一节记录了从第 2 步恢复到第 3 步的结果。[PR #4 验证记录](https://github.com/RLinf/RLinf-Hub/pull/4)

恢复产物在修正私有验证脚本后通过 CPU 检查；脚本失败记录和详细证据保留在 PR 说明中。本次评审修复有 CPU 回归测试覆盖，修复后尚未重跑真实模型 GPU 训练。多 rank GPU 执行和与不中断采样的等价性仍未验证。
