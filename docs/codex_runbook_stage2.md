# 阶段 2 执行与监控手册（给 Codex）

> **2026-11-30 已结束（Claude）**：阶段 2 到 c2gb 为止，c0gb 改由 `docs/codex_runbook_memprobe.md` 第 4 节单独运行，c2v 不再跑。旧队列 `stage2_queue.sh` 不要恢复。现在按 `docs/codex_runbook_memprobe.md` 执行。

## 当前用户指令（2026-11-30，优先于下面的原始队列安排）

用户要求先分析现有算法贡献，暂不设计或启动后续试验。Stage 2 父队列 PID 1838402 已暂停，c2gb 正在进行的独立评测继续；不要自动恢复队列或启动 c0gb。提示筛选准备已归档，未运行。具体状态见 `outputs/rl_runs/_launch/stage2_short_pilot_priority_hold.json` 与 `quick_guidance_status.json`，本次审计见 `docs/codex_log.md` 最后记录。下文保留原始研究方案作为历史执行依据。

本文是阶段 2 的执行说明。Codex 负责启动、监控、修复**工程问题**。实验设计由 Claude 决定，Codex 不改动。
所有改动都记录到 `docs/codex_log.md`（时间、现象、原因、改了哪个文件哪几行、怎么验证的）。

## 0. 背景（一段话）

论文方法："特权引导的组内信用分配"。在 GROW 式组内强化学习（同一任务 8 局，组内对折扣回报做 z 归一化）上加三个模块：
1. 按能力调度任务，让每组"有成有败"的概率最大（`src/mcvla/rl/scheduler.py`）。
2. 调度器判断会全失败的组，一半局在任务描述后附加特权提示（`src/mcvla/rl/hints.py`）。
3. 带提示的局用"不带提示的提示词"训练（提示词替换，`patch_mtrl.py` 的 `_mcvla_swap_prompt`）。每步优势乘以 softplus(Δ)，其中 Δ = log π(a|s,h) − log π(a|s)，每局归一化到均值 1（`advantage.py` 的 `compute_hint_delta` / `apply_delta_weights`）。

评测协议与 GROW 相同，不带提示。任务按干净划分：155 个未见任务（测试集）从不参与训练。

## 1. 要跑什么

一条命令跑完三组，每组跑完立刻合并并评测：

```bash
cd /mnt/liyang/xingqinghua/MCVLA
setsid nohup bash scripts/rl/stage2_queue.sh > outputs/rl_runs/_launch/stage2.log 2>&1 < /dev/null &
```

| 实验名 | 评测名 | 起点 | 组别 | 训练序列 | 作用 |
|---|---|---|---|---|---|
| c2g | c2g | GROW 官方权重 | full（完整方法） | 0 | 主方法，第一次训练 |
| c0g | c0g | GROW 官方权重 | base（GROW 原算法） | 0 | 等算力对照，与 c2g 只差算法 |
| c2gb | c2b | GROW 官方权重 | full | 1 | 主方法，第二次独立训练 |
| c0gb | c0b | GROW 官方权重 | base | 1 | 对照，第二次独立训练 |
| c2v | c2v | outputs/sft/v1c | full | 0 | 冷启动（提示蒸馏）在完整方法之上的增益 |

每组训练约 23 h + 评测约 4 h，五组共约 5.6 天，按表中顺序依次运行。
训练序列 `MCVLA_TRAIN_SEQ`（队列脚本自动设置）决定任务顺序、环境种子和调度器的随机数；同一组的两次训练只在这一点上不同。
第三轮里，同配置的两次训练在留出任务上差过 23.5 个点，所以主比较每组跑两次，取平均后再比较（`scripts/rl/analyze_seeds.py`）。

全部设置固定在 `scripts/rl/launch_clean.sh`：每次迭代 8 个任务 × 8 局，每局最多 600 步，学习率 2e-6，150 次迭代，每 25 次存检查点并验证。

**不要改：** 任务表、先验、迭代数、学习率、组大小、步数上限、评测种子和任务表、`MAX_UPDATE_ROWS`。要改的话先停下来问 Claude（通过用户）。

## 2. 健康检查（每隔几小时看一次）

```bash
cd /mnt/liyang/xingqinghua/MCVLA/outputs/rl_runs
tail -5 _launch/stage2.log                     # 进行到哪一组、哪一步
E=c2g                                          # 当前实验名
cat $E/ckpt/latest_checkpointed_iteration.txt  # 最新检查点
grep -o "step:[0-9]* " $E/train.log | tail -1  # 当前迭代
grep -o "val/success_rate:[0-9.]*" $E/train.log           # 第 0、25、50… 步的验证成功率
grep -o "actor/entropy_loss:[0-9.]*" $E/train.log | tail -3
grep -o "timing_s/step:[0-9.]*" $E/train.log | tail -3     # 每次迭代约 500–650 秒
head -3 _launch/$E.log                                    # 第一行应写明 train_seq（c2gb / c0gb 为 1，其余为 0）
```

**正常范围：**
- 第 0 步验证：GROW 起点约 0.45–0.65，v1c 起点约 0.5–0.7。明显偏离（< 0.3）说明环境或模型加载有问题。
- 熵约 0.5–0.7，不应该一路掉到 0.3 以下。
- 每次迭代 8–11 分钟，150 次约 23 h。
- full 组额外有这些指标：
  - `mc/hint_rows`：带提示的行数。GROW 起点约占 0–30% 的行，会随在线后验变化。全程为 0 也不算错，说明调度器认为提示没有帮助。
  - `mc/delta_mean`、`mc/delta_std`、`mc/w_max`：w_max ≤ 5。
  - train.log 里每轮都有一行 `[sched] round r: [...] hinted=[...]`。
- `episodes.jsonl` 里，full 组组内奇数号局（env_id 为奇数）才可能 `hinted: true`。验证局（split=val）**永远**不带提示。

## 3. 常见问题与允许的处理

| 现象 | 处理 |
|---|---|
| 某一份评测第一次启动后几秒退出、重试成功 | 正常（以前的两个槽位同时打补丁的竞争已修复；偶发也无妨，`run_probe_queue.sh` 会重试） |
| 训练进程崩溃 | `launch_clean.sh` 会自动从最新检查点恢复（最多 4 次）。超过 4 次后队列会打印 `STOP` 并退出：查 `_launch/<实验名>.try*.log` 的第一个 Traceback，修好工程问题后重新运行 `stage2_queue.sh`（已完成的部分自动跳过） |
| Minecraft / Xvfb 启动失败（`GLFW`、`xkbcomp`、`libunwind` 等） | 环境问题，按 `scripts/env.sh` 里已有的做法修；`train_grow.sh` 启动前有渲染自检 |
| 机器重启后 `/mnt/liyang` 不存在 | `ln -sfn /mnt/chenhanting/liyang /mnt/liyang` |
| `/tmp/v2a/xkbcomp` 丢失 | `source scripts/env.sh` 会自动重建 |
| 磁盘 | 每个 FSDP 检查点 47 GB，三组共约 850 GB，`/mnt` 余量足够；**不要删除任何检查点** |
| Ray 套接字路径过长 | 实验名 ≤ 6 个字符，评测名 ≤ 3 个字符（脚本里已检查） |

## 4. 禁止事项

- 不设 `actor_rollout_ref.rollout.seed`（verl 会把它塞进每个请求，采样多样性塌缩）。
- 只按会话 / 进程号杀**本实验**的进程；不碰其他人的进程（包括 ACL27ST 相关）。
- 不改实验配置（第 1 节列出的项），不删检查点和评测结果。
- 从 Windows 上传的 shell 脚本必须是 LF 换行（上传后 `grep -c $'\r' 文件` 应为 0）。
- 不把 API key、密码之类写进任何文件或日志。

## 5. 需要汇报给用户的时间点

1. 每组的第 0 步验证出来后（确认起点正常）。
2. 每组训练结束、合并、评测完成后：贴出 `stage2.log` 的最后几行。
3. 全部结束后：贴出 `stage2.log` 末尾 `analyze_clean.py` 与 `analyze_seeds.py` 的完整输出（`outputs/rl_runs/clean_results.json` 也会更新）。
4. 任何 `STOP` 或需要改动代码的情况：说明现象、原因和改动，并记入 `docs/codex_log.md`。

## 6. Claude 的补充说明（2026-11-28）

- `scripts/rl/analyze_ckpt.py` 的 `load()` 已修复：以前的通配符会把评测名以 c 开头的模型（c2g、c0g…）的结果误读成 GROW 的。
  `outputs/rl_runs/_launch/c2g_independent_results.json` 是修复前生成的，**作废**。以后一律用 `analyze_clean.py` / `analyze_seeds.py` 的输出，不要另写分析。
- 正确的 c2g 结果：未见任务对 GROW +8.4 [+5.0, +12.0]，训练过的任务 +7.6 [+4.2, +11.0]（见闭环方案第 7 节）。
- w_max 偶尔略超 5 是已知行为，不用处理。
