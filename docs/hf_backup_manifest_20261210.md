# 迁移前备份清单（2026-12-10）

盘点对象：huawei2 上的 `/mnt/liyang/xingqinghua/MCVLA`（= `/mnt/chenhanting/liyang/xingqinghua/MCVLA`），这是唯一的权威副本；本地 Windows 仓库只是旧备份。
盘点时 ecL 第 7 段（`ecLs7`）正在训练，本清单不动它，它的新检查点等跑完再补传。

## 0. 总量

| 类别 | 大小 | 处理 |
|---|---|---|
| FSDP 检查点 `rl_runs/*/ckpt/global_step_*`（含优化器，47.5 GB/个，共 73 个） | ≈ 3.46 TB | **不传**；除正在跑的 ecLs7 外全部可删 |
| HF 格式权重（15.8 GB/个）：`rl_runs/*/hf/step_*` 22 个 + `sft/*` 20 个 | ≈ 664 GB | 只传 7 个必需 + 少量推荐 |
| 训练帧 `rl_runs/*_frames`（抽样估计） | ≈ 100 GB，几百万个小 jpg | 必须打包成 tar 再传；按需选择 |
| 代码 / 配置 / 文档 / 结果 / 日志（不含权重和帧） | ≈ 15 GB | 全部按原路径上传 |
| 运行环境（conda ×2、.venv-rl、渲染库、MineStudio 引擎、third_party/GROW） | ≈ 25 GB | 建议打包上传，作为保险 |

## 1. 必须上传的权重（论文主表 + 剩余实验的起点）

| 路径（相对 `MCVLA/outputs/`） | 模型名 | 用途 |
|---|---|---|
| `sft/ec0_s6/` | ec0 | EC 序列 0 最终模型（第 6 次巩固后）；ecL 的起点；benches 要评 |
| `sft/ec1_s6/` | ec1 | EC 序列 1 最终模型；两次训练平均 |
| `rl_runs/e4/hf/step_150/` | e4 | 普通 RL（GROW eq.4）序列 0，主对照 |
| `rl_runs/e4b/hf/step_150/` | e4b | 普通 RL 序列 1 |
| `sft/e4bF/` | e4bF | 只在最后巩固一次（周期 vs 最后一次的消融） |
| `rl_runs/e4L/hf/step_172/` | e4c | 计算量持平对照（207.95 GPU-h） |
| `rl_runs/e4L/hf/step_250/` | e4L | 普通 RL 延长到 250 次迭代（平台期证据） |

合计 7 × 15.8 ≈ **111 GB**。之后补传：`sft/ecL_s10/`（ecL 最终）、`rl_runs/eor/hf/step_150/`（只重置优化器消融）。

基座和外部基线不用传，按固定修订号从 HF 重新下载：GROW `sys555/GROW@b7d0a0b886b8fa3fee52efc3c202f230c6f4cc5c`；OpenHA `minecraft-openha-qwen2vl-7b-2509@e27c299f…`；JarvisVLA `@27e83fb8…`；**CrossAgent 没记录修订号**，迁移前要补记，或者把 `V2A/.storage/models/CrossAgent-qwen2vl-7b` 一起传上去。

## 2. 推荐上传（体积可控、以后可能用到）

| 内容 | 大小 | 理由 |
|---|---|---|
| `rl_runs/c0g/hf/step_150/` | 15.8 GB | 干净划分上的普通 GROW RL；记忆探针 / ma 都从它出发 |
| `sft/memprobe_a/`（ma） | 15.8 GB | "一次性 RFT ≪ 周期巩固"的对照；EC 之前最好的模型 |
| `rl_runs/ec0_frames` → tar | ≈ 22 GB | ec0 的成功缓冲区原始画面；`sft/ec0_s*_data.jsonl` 引用它；继续 ecL 或重做巩固必需 |
| `rl_runs/ecL_frames` → tar（ecL 跑完后） | 待定 | 同上，延长段 |
| `rl_runs/ec1_frames`、`rl_runs/e4b_frames` → tar | ≈ 27 + 27 GB | ec1 / e4bF 的训练数据，复现用 |
| 运行环境打包 | ≈ 25 GB | 见第 4 节 |

可选（已停的路线，附录里也许提到）：`sft/v1c/`（干净划分提示蒸馏）、`rl_runs/c2g/hf/step_150/`（模块组合）。

## 3. 代码和结果：按原项目结构上传

上传整个 `MCVLA/`，路径保持不变，排除：

- `outputs/**/ckpt/`、`outputs/**/hf/`、`outputs/sft/*/`（权重目录，按第 1、2 节单独传；`outputs/sft/*.jsonl` 和 `*.summary.json` 要传）
- `outputs/**/*_frames/`（按第 2 节打包成 tar 单独传）
- `outputs/rl_runs/_attempts/**/ckpt/`（保留 README.json 和日志）
- `outputs/probe_v2/`、`outputs/probe_v3/`（11 月的 credit 探针画面，29.7 GB，该路线已搁置）
- `logs/xvfb_server.log`（420 MB 无用日志）
- **`API/APIKEY.md`（密钥文件，绝不上传）**
- `.venv-rl/`、`runtime/`、`third_party/`（放进第 4 节的环境包）

包括：`src/ scripts/ configs/ docs/ tools/ README.md .git/ chat_backups/ results_20261124.tgz`，以及 `outputs/` 下的全部 `episodes.jsonl`、`train.log`、评测目录（`eval/ec_phase2_all` 3.9 GB、`rl_runs/eval_*`）、分析 json/md、`_launch/` 日志。

## 4. 运行环境包（保险）

`V2A/.conda/envs/v2a-openha`（9.2 GB）、`V2A/.conda/envs/v2a-jarvis`（8.2 GB）、`V2A/.cache/render`（0.3 GB）、`MCVLA/.venv-rl`（1 GB）、`MCVLA/runtime/minestudio`（0.5 GB）、`MCVLA/third_party/GROW`（5.8 GB）。

conda 环境里写死了绝对路径，所以恢复时最省事的做法是在新机器上保持同样的路径：

```
/mnt/liyang/xingqinghua/{MCVLA,V2A}
/mnt/chenhanting/liyang -> 同一位置（SFT 数据 jsonl 里写的是这个前缀）
```

## 5. HF 仓库布局

两个私有仓库，仓库内路径 = `MCVLA/` 下的相对路径，恢复时 `hf download <repo> --local-dir MCVLA` 一次到位：

- `mcvla-workspace`（dataset 类型）：第 3 节的代码和结果 + `outputs/rl_runs/<name>_frames.tar` + `env/*.tar`
- `mcvla-ckpts`（model 类型）：`outputs/sft/ec0_s6/…`、`outputs/rl_runs/e4/hf/step_150/…` 等

注意：
- 帧目录每个有约百万个文件，HF 单仓库文件数有上限，必须打包。
- 私有仓库有存储配额（取决于账户类型），必需 + 推荐约 300 GB，上传前先在 HF 设置页确认配额。
- 服务器能直连 huggingface.co（实测 0.5 s）。token 在 `/root/.cache/huggingface/token`，但 `scripts/env.sh` 把 `HF_HOME` 改到了项目目录并设了 `HF_HUB_OFFLINE=1`，上传要在不 source env.sh 的 shell 里做。
- 上传用 `nice`/`ionice`，不影响正在跑的 ecL。

## 6. 可以清理的内容（上传核对完之后再删）

**不要动**：`rl_runs/ecLs7/`（正在跑）、`rl_runs/ecL_frames/`、`rl_runs/ec0_frames/`（ecL 的巩固要读）、第 1 节的 7 个权重（剩余 benches 要评）、`sft/ec0_s6_data.jsonl` 等数据文件。

| 内容 | 大小 | 说明 |
|---|---|---|
| 全部 FSDP `ckpt/global_step_*`（ecLs7 除外）：c0g×7、c0gb×3、c2g×7、c2gb×7、e4×7、e4b×7、e4L×5、ec0s1–6×12、ec1s1–6×12、esmk1/2×2、rl5_v1×2、_attempts×2 | ≈ 3.4 TB | 剩余实验（eor、每 50 次巩固、benches）都从 GROW 基座或 HF 权重出发，不需要续训；e4L 不再延长 |
| EC 每段中间权重：`rl_runs/ec{0,1}s{1..6}/hf/step_25/`（12 个）、`sft/ec{0,1}_s{1..5}/`（10 个） | ≈ 350 GB | 每段的开发集评测已完成并存档；只有想对中间段再测新基准才需要 |
| 旧路线权重：`rl_runs/rl5_v1/` 全部、`sft/rft1_v1/`（含测试泄漏的 v1）、`rl_runs/c0gb/`（停在 51 步）、`rl_runs/c2gb/hf/`、`sft/rftc/`、`sft/memprobe_b/`、`sft/ec_smoke*/`、`rl_runs/esmk1/hf/` | ≈ 250 GB | 结论都已写进文档，评测结果保留 |
| 小帧目录：`rftpx_frames`、`hinton/hintoff_frames`、`ec_smoke*_frames`、`memprobe_smoke_frames`、`e7smk_frames` | ≈ 3 GB | 自检 / 旧实验 |
| 可选：`memprobe_frames`（≈ 9 GB）、`rft1_frames`（≈ 8 GB）、`outputs/probe_v{2,3}`（29.7 GB） | ≈ 47 GB | 已停路线的训练数据 |

合计可释放约 **4 TB**。
