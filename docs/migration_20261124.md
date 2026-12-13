# 迁移与恢复说明（2026-11-24）

huawei2 将重启或更换服务器。本文记录当前进度、哪些东西必须带走、在新服务器上怎样恢复。

## 1. 当前进度

- 闭环方案 [closed_loop_plan_20261124.md](closed_loop_plan_20261124.md) 的**阶段 0 已全部完成**（2026-11-24 15:18 UTC）：
  - r5 第 50 步评测完成（r50 比 GROW 高 +9.6 [+6.5, +12.9]，基准估计 0.708）。结论：RL 一律用 150 次迭代。
  - 完整方法的工程自检（2 次迭代）通过，日志 `outputs/rl_runs/_launch/smoke_full.log`。
  - 干净划分的 SFT 数据已生成：`outputs/sft/rft_clean_data.jsonl`（74,107 个样本）、`outputs/sft/rft_clean_plain_data.jsonl`（44,096 个样本）。
- **下一步 = 阶段 1**：在干净划分上做 SFT，得到 v1c（带提示蒸馏）和 rftc（只用不带提示的成功轨迹）。然后在"训练过的任务"评测集上测一次 GROW。
- 当前服务器上没有正在运行的任务。huawei2 已在 2026-11-24 约 16:48 UTC 重启过一次，`/tmp` 已清空，`/mnt` 上的数据都还在。

## 2. 必须带走的东西

### 2.1 本地已有（随本仓库一起走）

- 代码、配置、文档：本地是远端的超集（2026-11-24 逐文件 md5 核对，远端没有本地缺的文件）。
- 远端实验结果快照：`outputs/remote_snapshot_20261124/results_20261124.tgz`（414 MB，md5 `0f81ba5f70fd0a846e38699619218089`）。内容是远端 `outputs/` 下除权重（`*.pt`、`*.safetensors`、`*.bin`）、帧图片（`*_frames`）和 `probe_v*` 以外的全部文件，包括所有 `episodes.jsonl`、分析 json、训练和评测日志，以及两份干净划分的 SFT 数据。

### 2.2 只在远端、无法重新下载（需要从 huawei2 直接拷到新服务器）

| 路径（相对 `MCVLA/outputs/`） | 大小 | 用途 |
|---|---|---|
| `sft/rft1_v1/` | 16 G | v1（第一轮提示蒸馏），HF 格式 |
| `rl_runs/rl5_v1/hf/step_150/` | 16 G | r5，当前最好的模型，HF 格式 |
| `rl_runs/rl5_v1/hf/step_50/` | 16 G | r50，HF 格式（可选） |
| `rl_runs/rft1_frames/` | 8.3 G | SFT 数据里的图片。`rft_clean*.jsonl` 里写的是绝对路径 `/mnt/liyang/xingqinghua/MCVLA/outputs/rl_runs/rft1_frames/...`，换路径时要整体替换前缀 |
| `rl_runs/rl5_v1/ckpt/global_step_150/` | 47 G | rl5 的 FSDP 检查点（含优化器）。只有继续训练 rl5 时才需要，闭环方案不需要（可选） |
| `rl_runs/rl5_v1/ckpt/global_step_100/` | 16.5 G | 只剩模型分片（优化器已删），验证集最高（0.719）。可选 |

阶段 1 的最小集合：`rft1_frames` + 两份 `rft_clean*.jsonl`（已在本地快照里）。r5 / v1 用来做对照和评测。

### 2.3 可以在新服务器上重新下载

| 本地名（`assets/models/`） | 来源 | 修订号 |
|---|---|---|
| `GROW-b7d0a0b886b8` | Hugging Face `sys555/GROW` | `b7d0a0b886b8fa3fee52efc3c202f230c6f4cc5c`（**必须固定这个修订号**，GROW 基线分数都是用它测的） |
| `minecraft-openha-qwen2vl-7b-2509` | OpenHA 官方 | `e27c299fdc9b8e20a489633873c45dd8467c6063` |
| `JarvisVLA-Qwen2-VL-7B` | JarvisVLA 官方 | `27e83fb89ddf9fe2a3340b9db0a85ba9c3b9c971` |
| `CrossAgent-qwen2vl-7b` | CrossAgent 官方 | 未记录 |
| `Qwen2.5-VL-32B-Instruct` | Qwen 官方（只有 `scripts/audit/judge_qwen.py` 用到，可不下） | `7cfb30d71a1f4f49a57592323337a4a4727301da` |

训练框架：`third_party/GROW` = `https://github.com/wuxiongbin123/GROW.git` @ `f7101ceebef7bf9949368bfb23f40e0db0bd825b`，子模块 OpenHA @ `2127a3448831aad52dadc19f70c7d1b5d21a5fe0`。我们的改动不直接写进去：`train_grow.sh` 每次启动都会运行 `scripts/rl/patch_mtrl.py` 打补丁，所以拉干净的副本即可。

## 3. 运行环境（目前借用 V2A 的环境，迁移时需要重建）

`scripts/env.sh` 依赖 V2A 里的三样东西：

1. Python 环境 `V2A/.conda/envs/v2a-openha`：Python 3.10，torch 2.6.0+cu124，vllm 0.8.5，minestudio 1.1.5。
2. Java `V2A/.conda/envs/v2a-jarvis`：OpenJDK 1.8.0_472（Zulu 8）。
3. 软件渲染 `V2A/.cache/render/sysroot`：Xvfb + mesa。

之后用 `scripts/setup_rl_env.sh` 在上面叠一个 `.venv-rl`（ray 2.43.0、transformers 4.51.1、flash-attn 2.7.4.post1、deepspeed 0.16.7、tensordict ≤ 0.6.2，以及 `pip install -e MTRL`）。

新服务器上的两种做法：
- **直接拷贝**（最省事）：把 `V2A/.storage/.conda`（30 G）和 `V2A/.storage/.cache/render`（在 4.9 G 的 `.cache` 里）一起拷过去，并保持同样的绝对路径，或者改 `scripts/env.sh` 里的 `V2A_ROOT`。conda 环境里写死了绝对路径，换路径之后最好重建。
- **重建**：新建 conda 环境，Python 3.10、torch 2.6 cu124、`vllm==0.8.5`、`minestudio==1.1.5`、`openjdk=8`；用 apt 或 conda 装 Xvfb 和 mesa；再运行 `setup_rl_env.sh`。MineStudio 的游戏引擎首次运行时会下载到 `runtime/minestudio/engine`（594 M，也可以直接拷）。

需要改的路径：`scripts/env.sh`，以及 `scripts/` 下写死 `/mnt/liyang/xingqinghua/MCVLA` 的脚本（`grep -rl /mnt/liyang/xingqinghua scripts`）。

## 4. 新服务器上的恢复顺序

1. 拷代码（本仓库），改 `scripts/env.sh` 和各脚本里的根路径。
2. 准备环境（见第 3 节），运行 `scripts/setup_rl_env.sh`，看到 `SETUP_OK`。
3. 下载或拷贝基座权重到 `assets/models/`（GROW 要固定修订号）。
4. 拷第 2.2 节的检查点和 `rft1_frames`；解压本地快照到 `outputs/`；批量替换 `rft_clean*.jsonl` 里的图片路径前缀。
5. 自检：`bash scripts/rl/smoke_full.sh`（2 次迭代），对照 `outputs/rl_runs/_launch/smoke_full.log`。再用 `scripts/rl/eval_ckpt.sh` 在步数 0 上跑一个小评测，确认初始验证集分数接近 0.5。
6. 继续阶段 1（见闭环方案第 4 节）。

## 5. 2026-11-24 的清理记录

删掉了已有结论的轮次里的 FSDP 检查点，`MCVLA/outputs` 从 4.1 T 降到 149 G。脚本和日志：`outputs/rl_runs/_launch/cleanup_20261124.{sh,log}`。
- 删除的整个 `ckpt/`：pilot_*、r2_*、r2cal_*、r3_*、r3bad_*、verify_*、smoke_*。这些目录里的 `train.log`、`episodes.jsonl` 和评测结果都保留了。
- rl5_v1：删除了 FSDP 第 1、25、50、75、125 步，第 100 步的优化器状态，以及 `hf/step_25`。
