# RLOO（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

本目录提供序列级 REINFORCE Leave-One-Out（RLOO）的单轮数学推理训练实现，使用 RLinf `0.4.0`，commit 为 `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`。扩展通过 `RLINF_EXT_MODULE` 注册 `adv_type: rloo` 和 `loss_type: rloo`。

## 支持范围

同一道题采样多个回答，每个回答用其他回答的平均奖励作基线。损失先求和每个回答有效 token 的对数概率，再按留一法优势加权，最后对回答取平均。估计器对应 [Ahmadian 等人的 ACL 2024 论文第 2.3 节](https://aclanthology.org/2024.acl-long.662/)；本配置使用数学验证奖励，KL 系数为零。

每次更新使用一批新采样，并保留每道题的整组回答。默认只生成一批，奖励下采样关闭。如需在命令行显式指定，请传入 `+algorithm.max_num_gen_batches=1 +algorithm.down_sampling.do_down_sampling=false`。采样温度为 1，不强制最短回答长度，关闭 advantage 二次归一化和 PPO 比率裁剪。配置支持单节点共卡 FSDP 和补齐后的稠密张量；多轮 agent、重放、多 minibatch 更新、KL／熵正则、Megatron 和变长打包不在支持范围内。采样、模型更新、奖励和 checkpoint 复用指定版本的 RLinf；SGLang `0.5.4` 使用对应版本的权重／KV 卸载适配。随附训练入口包含此版本 RLinf 分发自定义推理优势所需的 actor 衔接。

## 安装

使用已安装 CUDA 12.8、C/C++ 编译工具链、CMake、Git 和 curl 的 x86-64 Linux 主机。从 RLinf-Hub 根目录运行以下命令。如果目前只有 RLinf-Hub，请先在其根目录运行一次 `git clone https://github.com/RLinf/RLinf.git ../RLinf`。默认使用相邻的 `../RLinf` 源码目录；如果位置不同，先将 `RLINF_REPO` 设为其绝对路径。`--no-root` 跳过系统软件安装；本配置使用 FSDP，`TEST_BUILD=1` 跳过 Megatron 专用的原生扩展编译。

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

安装过程会报告旧版引擎的依赖声明冲突。RLinf 已在[固定版本配方](https://github.com/RLinf/RLinf/blob/c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf/requirements/agentic/sglang_0.5.4_cu12.txt)中说明 FlashInfer/FFI 的版本覆盖。

继续在 RLinf-Hub 根目录，用刚安装的环境安装扩展依赖。

```bash
"$RLINF_REPO/.venv/bin/python" -m pip install -r algorithms/rloo/requirements.txt
```

## 设置终端环境

每次新开终端或进入 GPU 作业，都先切换到 RLinf-Hub 根目录并执行下面这段命令。如使用其他 RLinf 路径，先重新设置 `RLINF_REPO`。训练和恢复时使用同一输出目录。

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

预期输出为 `rloo registered`。扩展新增优势和损失条目，保留原有算法条目。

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

训练配置在 [`configs/qwen2.5-1.5b-rloo.yaml`](configs/qwen2.5-1.5b-rloo.yaml)。可以先在 CPU 上查看解析后的配置。

```bash
python -m rloo.train --cfg job --resolve
```

预期输出包含 `adv_type: rloo`、`loss_type: rloo`、`n_minibatches: 1` 和 `save_full_model_weights: false`。

在配有一张 GPU、至少 4 个 CPU 核和 64 GB 内存的主机上，先[设置终端环境](#设置终端环境)，再启动两步训练。已实测的显卡为 48 GB 显存的 A40 和 80 GB 显存的 H100。启动器创建私有 Ray head，将其地址传给训练与 SGLang 子进程；保留调度器设置的 `CUDA_VISIBLE_DEVICES`。

```bash
python -m rloo.launch
```

配置使用数据集前 256 行，每次采样 8 道题、每题 4 个回答。actor 和数据种子为 `1234`，rollout 种子为 `340771286`，学习率为 `1e-6`。prompt 上限为 512 token，回答容量为 1,024 token。

预期完成信号是 `Step limit given by max_steps=2 reached. Stopping run`。输出中应包含 `rloo-qwen2.5-math-1.5b/checkpoints/global_step_2/actor/` 和 `data/data.pt`。

在独立进程中恢复已保存的状态，再训练一步。`runner.max_steps` 包含恢复前已完成的两步，表示累计更新次数。

```bash
python -m rloo.launch runner.max_steps=3 \
  "runner.resume_dir=$RLOO_OUTPUT_DIR/rloo-qwen2.5-math-1.5b/checkpoints/global_step_2"
```

预期输出包含 `Setting global step to 2`、第 3 步完成信号和 `global_step_3/` checkpoint。checkpoint 使用 RLinf 的分布式格式，关闭额外的独立全量模型导出。

## 验证

设置好终端环境后，在 Hub 根目录检查目标函数、梯度、注册、训练 worker 和配置。

```bash
python -m pip install pytest
python -m pytest -q algorithms/rloo/tests/test_rloo.py
python algorithms/rloo/tests/ray_smoke.py
```

在 `a07ae84` 上运行包含下方二元策略对照的 CPU 测试，结果为 `62 passed, 1 skipped`。提交 `c359070` 的实测结果为 `61 passed, 1 skipped`。CPU 测试对照逐样本参考公式验证留一法基线、序列损失和梯度，并覆盖空回答、非有限 padding、等大小 microbatch／rank 平均，以及多次更新或改变采样分布等不支持的配置。Ray 检查预期输出两个不同的 worker 进程 ID 和 `RLOO_RAY_OK`。

在 GPU 终端中可运行 CUDA 数值检查。

```bash
RLOO_GPU_SMOKE=1 python -m pytest -q algorithms/rloo/tests/test_rloo.py -k gpu_objective
```

按当前测试版本，单独运行该 CUDA 用例的预期输出为 `1 passed, 62 deselected`。

### 在 CPU 上与普通 REINFORCE 对照

策略以相同概率选择动作 0 或 1，奖励等于动作值。每组独立采样 4 次，测试枚举全部 16 种有序结果，测量损失对策略 logit 的梯度。普通 REINFORCE 直接用原始奖励计算梯度，不减去基线。

```bash
python -m pytest -q -s algorithms/rloo/tests/test_rloo.py::test_binary_policy_gradient_against_reinforce
```

| 估计方法 | 损失梯度均值 | 总体方差 |
|---|---:|---:|
| RLOO | −0.250000 | 0.010417 |
| 普通 REINFORCE | −0.250000 | 0.015625 |

对全部 16 个批次取平均后，两种方法的损失梯度都精确等于 −0.25。表中的方差差异只适用于这个二元策略。此次未在留出的数学题上测量模型答对率。语言模型配方按[维护者确认的接入范围](https://github.com/RLinf/RLinf/issues/1943#issuecomment-7312789069)验证了短训和断点恢复。

### H100 复现记录（`9f22e0e`）

下表记录了该版本的实测结果。复现使用新建的 Python `3.11.14` 环境和单张 NVIDIA H100（80 GB 显存），环境为 PyTorch `2.8.0`、SGLang `0.5.4` 和 Transformers `4.57.1`。使用已校验的公开模型、数据与安装包缓存，并通过公开 PyPI 镜像下载依赖。两阶段训练均从 `python -m rloo.launch` 启动，使用上文固定版本的模型、数据集和配置。

| 检查项 | 实测结果 |
|---|---|
| 离线 CPU 测试 | `44 passed, 1 skipped`，跳过可选 CUDA 测试 |
| CPU Ray 注册 | 两个不同的 worker；输出 `RLOO_RAY_OK` |
| CUDA 目标函数测试 | `1 passed, 44 deselected` |
| GPU 初始训练 | 完成 2 次优化器更新，保存 `global_step_2` |
| checkpoint 恢复 | 从第 2 步恢复并完成第 3 次更新；338 个 Adam 步数计数器与数据批次计数均从 2 推进到 3 |
| 保存的模型 | 恢复后 339 个张量全部为有限值，且均发生更新 |
| rollout 种子 | 两阶段 SGLang 引擎的实际种子均为 `340771286` |

公开的 Ray、CUDA、初始训练和恢复训练命令均正常退出，保存的 checkpoint 验证通过。此前 A40（48 GB）也完成过相同默认配置的两步训练与恢复。任务表现对比和论文规模的 RLHF 复现仍待验证。
