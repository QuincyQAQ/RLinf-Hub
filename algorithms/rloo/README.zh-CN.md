# RLOO（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

本目录在 RLinf `0.4.0`（commit `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`）上实现序列级 REINFORCE Leave-One-Out（RLOO）单轮数学推理训练，通过 `RLINF_EXT_MODULE` 注册 `adv_type: rloo` 和 `loss_type: rloo`。

## 支持范围

同一道题采样多个回答，每个回答用其他回答的平均奖励作基线。损失先对每个回答中有效 token 的对数概率求和，再按留一法优势加权，最后对回答取平均。估计器对应 [Ahmadian 等人的 ACL 2024 论文第 2.3 节](https://aclanthology.org/2024.acl-long.662/)；本配置使用数学验证奖励，KL 系数为零。

- **支持范围**：单节点共卡 FSDP 与定长补齐（padded）张量；每次更新使用一批新采样并保留每道题的整组回答（默认 `max_num_gen_batches=1`、关闭奖励下采样）；采样温度为 `1.0`，不强制最短回答长度，关闭优势白化和 PPO 比率裁剪。
- **暂不支持**：多轮 agent、经验回放、多 minibatch 更新、KL 和熵正则、Megatron 以及变长打包（dynamic packing）。

采样、模型更新、奖励和 checkpoint 均复用 RLinf。用 `python -m rloo.launch` 启动训练，用 `python -m rloo.train` 查看配置。启动器会调用本项目的优势估计函数，将采样种子传给 SGLang，并按 SGLang `0.5.4` 的接口卸载权重和 KV 缓存。

## 安装

环境要求：x86-64 Linux 主机，已安装 CUDA 12.8、C/C++ 编译工具链、CMake、Git 和 curl。如果只有 RLinf-Hub 仓库，先在 RLinf-Hub 根目录运行一次 `git clone https://github.com/RLinf/RLinf.git ../RLinf`；如果 RLinf 源码在其他位置，先将 `RLINF_REPO` 设为其绝对路径。

在 RLinf-Hub 根目录执行以下命令安装 RLinf `0.4.0`（`--no-root` 跳过系统软件安装；本配置使用 FSDP，`TEST_BUILD=1` 跳过 Megatron 专用的原生扩展编译）。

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

实测安装时出现三项依赖提示：compressed-tensors 要求更高版本的 PyTorch，FlashInfer 要求较早版本的 FFI，SGLang 声明依赖 torchaudio。下文的 GPU 验证使用 [RLinf 指定的引擎依赖](https://github.com/RLinf/RLinf/blob/c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf/requirements/agentic/sglang_0.5.4_cu12.txt)。

继续在 RLinf-Hub 根目录，用刚安装的环境安装扩展依赖。

```bash
"$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/rloo/requirements.txt
```

## 设置终端环境

每次新开终端或进入 GPU 作业，先切换到 RLinf-Hub 根目录并执行以下命令；如果 RLinf 路径不同，先重新设置 `RLINF_REPO`。训练和恢复时保持同一 `RLOO_OUTPUT_DIR`。默认 Hydra 配置直接读取 `RLOO_MODEL_PATH`、`RLOO_TRAIN_DATA` 和 `RLOO_OUTPUT_DIR`，本地已有文件时可直接指向对应路径。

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

预期输出为 `rloo registered`。扩展会注册 RLOO 的优势与损失函数，不影响 RLinf 原有内置算法。

## 下载模型和数据集

将指定版本的公开模型和数据集下载到 Git 忽略的 `outputs/` 目录。

```bash
hf download Qwen/Qwen2.5-Math-1.5B \
  --revision 4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2 \
  --local-dir "$RLOO_MODEL_PATH"
hf download --repo-type dataset inclusionAI/AReaL-boba-Data \
  AReaL-boba-106k.jsonl --revision 1799c00be3f1216ab55a5cae3562d654dbfd7d82 \
  --local-dir "$(dirname "$RLOO_TRAIN_DATA")"
```

## 运行训练

`rloo.train`（直接 Hydra 入口）和 `rloo.launch`（单卡私有 Ray 启动器）均默认加载 [`configs/qwen2.5-1.5b-rloo.yaml`](configs/qwen2.5-1.5b-rloo.yaml) 并支持传入 Hydra 参数覆盖。先在 CPU 上检查解析后的配置。

```bash
python -m rloo.train --cfg job --resolve
```

预期输出包含 `adv_type: rloo`、`loss_type: rloo`、`n_minibatches: 1` 和 `save_full_model_weights: false`。

在配有一张 GPU（已实测 48 GB A40 与 80 GB H100）、至少 4 个 CPU 核和 64 GB 内存的主机上，先[设置终端环境](#设置终端环境)，再启动两步训练。`rloo.launch` 会创建私有 Ray head、将其地址传给 `rloo.train` 与 SGLang 子进程并继承当前环境变量，保持调度器设置的 `CUDA_VISIBLE_DEVICES` 不变即可。

```bash
python -m rloo.launch
```

配置使用数据集前 256 行，每次采样 8 道题、每题 4 个回答。actor 和数据种子为 `1234`，rollout 种子为 `340771286`，学习率为 `1e-6`。prompt 上限为 512 token，回答长度上限为 1,024 token。

预期完成信号为 `Step limit given by max_steps=2 reached. Stopping run`。在 `$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2/` 下可找到 `actor/` 和 `data/data.pt`。

在独立进程中恢复已保存的状态，再训练一步（`runner.max_steps` 包含恢复前已完成的两步，表示累计更新次数）。

```bash
python -m rloo.launch runner.max_steps=3 \
  "runner.resume_dir=$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2"
```

预期输出包含 `Setting global step to 2`、第 3 步完成信号和 `global_step_3/` checkpoint。checkpoint 使用 RLinf 的分布式格式，默认不额外导出完整模型权重。

## 验证

设置好终端环境后，在 Hub 根目录检查目标函数、梯度、注册、训练 worker 和配置。

```bash
python -m pip install pytest
python -m pytest -q algorithms/rloo/tests/test_rloo.py
python algorithms/rloo/tests/ray_smoke.py
```

预期输出为 `62 passed, 1 skipped`（跳过可选 CUDA 测试）。CPU 测试对照逐样本参考公式验证留一法基线、序列损失和梯度，覆盖空回答、非有限值（NaN/Inf）padding、等大小 microbatch 和 rank 平均，并验证会拒绝多 minibatch 更新或改变采样分布等不支持的配置。Ray 检查预期输出两个不同的 worker 进程 ID 和 `RLOO_RAY_OK`。

在 GPU 终端中可运行 CUDA 数值检查。

```bash
RLOO_GPU_SMOKE=1 python -m pytest -q algorithms/rloo/tests/test_rloo.py -k gpu_objective
```

预期输出为 `1 passed, 62 deselected`。

### 在 CPU 上与普通 REINFORCE 对照

策略以相同概率选择动作 0 或 1，奖励等于动作值。每组独立采样 4 次，测试枚举全部 16 种有序结果，测量损失对策略 logit 的梯度。普通 REINFORCE 直接用原始奖励计算梯度，不减去基线。

```bash
python -m pytest -q -s algorithms/rloo/tests/test_rloo.py::test_binary_policy_gradient_against_reinforce
```

| 估计方法 | 损失梯度均值 | 总体方差 |
|---|---:|---:|
| RLOO | −0.250000 | 0.010417 |
| 普通 REINFORCE | −0.250000 | 0.015625 |

对全部 16 个批次取平均后，两种方法的损失梯度都精确等于 −0.25；表中的方差降幅适用于该二元策略用例。语言模型配置按[维护者确认的接入范围](https://github.com/RLinf/RLinf/issues/1943#issuecomment-7312789069)，主要验证短程训练与断点恢复。

### H100 复现记录

在单张 NVIDIA H100（80 GB）上运行上述配置，再启动独立进程从断点恢复。两个阶段均使用上文的启动命令、模型和数据集，沿用前次从零安装的 Python `3.11.14` 环境，PyTorch、SGLang 和 Transformers 版本分别为 `2.8.0`、`0.5.4` 和 `4.57.1`。另在从零安装的同版本环境中重跑了 CPU 测试、双进程 Ray 检查和 CUDA 目标函数测试，三项均通过。

| 检查项 | 实测结果 |
|---|---|
| 离线 CPU 测试 | `62 passed, 1 skipped`（跳过可选 CUDA 测试） |
| CPU Ray 注册 | 两个不同的 worker；输出 `RLOO_RAY_OK` |
| CUDA 目标函数测试 | `1 passed, 62 deselected` |
| GPU 初始训练 | 完成 2 次优化器更新，保存 `global_step_2` |
| checkpoint 恢复 | 从第 2 步恢复并完成第 3 次更新；全部 338 个 Adam 步数计数器与数据批次计数均从 2 推进到 3 |
| 保存的模型 | 恢复后全部 339 个模型参数张量均无 NaN/Inf 且全部更新 |
| rollout 种子 | 恢复前后两个阶段的 SGLang 引擎实际种子均为 `340771286` |

恢复完成后，在 Hub 根目录用 CPU 核对前后两个断点。

```bash
python algorithms/rloo/tests/verify_checkpoints.py "$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b" --steps 2 3
```

此前 A40（48 GB）也完成过相同默认配置的两步训练与第 3 步恢复。评测集数学准确率、任务表现对比和论文规模的 RLHF 复现均未验证。
