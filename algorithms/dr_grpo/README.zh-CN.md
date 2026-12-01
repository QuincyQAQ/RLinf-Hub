# Dr. GRPO（RLinf 接入）

[English](README.md) | [简体中文](README.zh-CN.md)

本目录提供 [Dr. GRPO](https://github.com/sail-sg/understand-r1-zero) 的单轮数学推理训练实现，使用独立的 FSDP 启动入口。单 GPU 配置已在 NVIDIA A40 上通过 10 次训练更新验证。CPU 验证对应 RLinf `0.4.0`，commit 为 `c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf`。

## 支持范围

优势计算只减去同一道题各回答的奖励均值，不除以组内标准差。策略损失复用 RLinf 的 PPO 裁剪，并将有效 token 的损失之和除以 `B * L_max`。其中 `B` 是 batch 中的回答数，`L_max` 是固定的回答容量，包含补齐位置。训练关闭 advantage 二次归一化、变长打包、KL 惩罚和熵奖励。

训练配置支持单节点、actor 与 rollout 共用 GPU 的 FSDP 模式。每个 actor rank 必须收到完整的题目分组。多轮 agent、Megatron 和分离式部署不在这份配置的支持范围内。公式对照[官方实现](https://github.com/sail-sg/understand-r1-zero/blob/dfca49dd460ee7cc8e4a5a162c876a7fd6993b87/train_zero_math.py#L286-L308)。

## 安装

从 RLinf-Hub 根目录开始，将 `RLINF_REPO` 设为 RLinf 源码目录，再安装 agentic 环境与 RLinf 包。`TEST_BUILD=1` 跳过 Megatron 专用的原生扩展编译；本配置使用 FSDP 和 PyTorch attention。

```bash
RLINF_HUB_ROOT=$PWD
cd "$RLINF_REPO"
git checkout c663d6f32ecc251ce5c16ca7b09a86a5544bdbdf
TEST_BUILD=1 bash requirements/install.sh agentic --install-rlinf --engine sglang \
  --sglang 0.5.4 --transformers 4.57.1 --no-flash-attn --no-apex
source .venv/bin/activate
```

后续命令都在 RLinf-Hub 根目录执行。先安装扩展依赖，再设置各进程的注册入口。

```bash
cd "$RLINF_HUB_ROOT"
python -m pip install -r algorithms/dr_grpo/requirements.txt
export PYTHONPATH="$PWD/algorithms/dr_grpo${PYTHONPATH:+:$PYTHONPATH}"
export RLINF_EXT_MODULE=dr_grpo
python -c "from dr_grpo import register; register(); print('dr_grpo registered')"
```

预期输出为 `dr_grpo registered`。扩展新增优势和损失条目，保留原有算法条目。

## 下载资产

将指定版本的公开模型和数据集下载到 Git 忽略的 `outputs/` 目录。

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

## 运行训练

申请 GPU 前，先检查展开后的配置。

```bash
python -m dr_grpo.train --cfg job --resolve
```

预期输出包含 `return_logprobs: false` 和 `save_full_model_weights: false`。

配置已在单张 NVIDIA A40（48 GB 显存）上验证。

取得 GPU allocation 后，运行以下命令，启动作业独占的 Ray head 并将其地址传给训练进程。SGLang 子进程会继承该地址。保留调度器设置的 `CUDA_VISIBLE_DEVICES`。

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

配置最多运行 10 次更新，使用数据集前 256 行。每次 rollout 包含 8 道题，每道题采样 4 个回答；prompt 上限为 512 token，回答容量为 1,024 token。

actor 和数据种子为 `1234`，记录并固定的 rollout 种子为 `340771286`，学习率为 `1e-6`。

可用 `DR_GRPO_OUTPUT_DIR` 设置输出根目录，默认输出根目录为 `./outputs/dr_grpo`。预期完成信号是日志中的 `Step limit given by max_steps=10 reached. Stopping run`，以及输出根目录下的 `dr-grpo-qwen2.5-math-1.5b/checkpoints/global_step_10/`，其中包含 `actor/` 和 `data/`。

checkpoint 使用 RLinf 的分布式格式。`actor.fsdp_config.save_full_model_weights=false` 与 GPU 验证设置一致，关闭额外的独立 `full_weights.pt` 导出。

修改长度时，保持 `runner.seq_length - data.max_prompt_length`、`actor.model.encoder_seq_length - data.max_prompt_length` 和 `algorithm.sampling_params.max_new_tokens` 相等。损失函数用补齐后的回答宽度作为固定分母。

指定版本的 RLinf 通用优势预处理不接受自定义算法名，本入口直接调用已注册的估计器，并复用 RLinf 的模型更新和 checkpoint 逻辑。本配置为 SGLang `0.5.4` 使用兼容 worker，卸载权重与 KV 缓存，CUDA Graph 则保留在 GPU 上。

## 验证

安装 RLinf 后，在 Hub 根目录运行 CPU 测试。

```bash
python -m pytest -q algorithms/dr_grpo/tests/test_dr_grpo.py
```

预期结果为 `31 passed, 1 skipped`，CUDA 测试需显式启用。测试对照逐 token 参考公式检查 loss 和梯度，并覆盖组均值基线、padding、空 mask、等大小 microbatch 与 rank 平均、真实注册接口、actor 输入衔接、Hydra 配置与 CLI 展开输出，以及不支持的设置。actor 测试只初始化待测方法所需的状态，不加载模型或创建 GPU worker。

在两个 CPU Ray 进程中检查自动注册和损失反向传播。

```bash
python algorithms/dr_grpo/tests/ray_smoke.py
```

预期输出包含两个不同的进程 ID，最后为 `DR_GRPO_RAY_OK`。

CPU 测试和双进程 Ray 验证已通过，环境为 Linux x86-64、Python `3.12.13`、Torch `2.10.0+cu128`（使用 CPU）、Hydra `1.3.8` 和 Ray `2.60.1`。任务级奖励对比尚未验证；默认的 10 次更新配置用于检查运行链路。

单张 NVIDIA A40 上的两步真实训练检查已通过，使用 Python `3.11.9`、Torch `2.8.0+cu128` 和 SGLang `0.5.4`，Slurm 作业号为 `14251278`。该检查使用 2 道题、每题 4 个回答，序列长度为 768，prompt 上限为 256 token，回答容量为 512 token。

两份 checkpoint 均完整，339 个模型张量全部有限且在两步之间发生变化，Adam 步数达到 2。作业耗时 `3 分 41 秒`，包含启动、checkpoint 写入与验证。完整 batch 和回答长度的两步容量检查也已在 A40 上通过，作业号为 `14251476`，耗时 `4 分 55 秒`。

完整配置已在 A40 上完成 10 次更新，作业号为 `14251544`，耗时 `9 分 45 秒`。第 5、10 步 checkpoint 均包含 339 个数值有限的模型张量，全部在这两步之间发生变化，Adam 步数达到 10。

上述作业耗时均包含启动、checkpoint 写入与验证。配置固定了本次日志中的采样种子，供复现使用。

另一次 GRPO 运行也完成了 10 次更新，并通过相同的 checkpoint 检查，作业号为 `14251690`，耗时 `10 分 12 秒`。该次运行的 rollout 种子为 `829346417`，Dr. GRPO 为 `340771286`。

这两次结果用于独立运行验证；受控的算法比较和留出集任务表现仍待验证。

采样种子透传修复已在 A40 上验证：先训练 2 步，再用独立进程从第 2 步恢复并完成第 3 步，作业号为 `14254523` 和 `14255045`。两个 SGLang 引擎的实际种子均为 `340771286`。

第 2、3 步之间，339 个模型张量全部有限且发生变化；338 个 Adam 计数和 dataloader 已读取的 batch 数均从 2 增至 3。每份 checkpoint 抽查的 10 个 Adam 动量张量均有限且非零。

两个作业均保留 Slurm 退出码 `1:0`：第一个在恢复前遇到私有 Ray 的 socket 路径长度限制，第二个在训练和模型检查成功后，因可选日志断言而退出。修正检查脚本后，现有 checkpoint 通过 CPU 复核，训练代码未再修改。本次验证确认了恢复后可以继续训练，尚未验证采样结果与不中断训练一致。

取得 GPU allocation 后，可运行 CUDA 目标函数检查。

```bash
DR_GRPO_GPU_SMOKE=1 python -m pytest -q \
  algorithms/dr_grpo/tests/test_dr_grpo.py -k gpu_objective
```

CUDA 测试已在 NVIDIA A40 上通过，使用 Torch `2.7.1+cu126`、CUDA `12.6` 和驱动 `575.57.08`。Slurm 作业 `14248173` 的结果为 `1 passed, 27 deselected`，耗时 `16.67 s`。测试将注册目标函数的 loss、梯度与 CPU 参考结果对照，并检查优化器更新；它不加载语言模型。
