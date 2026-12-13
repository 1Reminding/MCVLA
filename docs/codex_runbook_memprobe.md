# 记忆检验执行手册（给 Codex，2026-11-30）

**背景**：方案见 `docs/next_experiments_20261130.md`。要检验的是：GROW 的策略每步只看当前一帧、没有记忆，这是不是 RL 停住的主要原因。

**分工**：
- Codex 负责执行、监控、修工程问题，所有改动记入 `docs/codex_log.md`。
- 规模、任务表、种子、超参数、提示词格式、判断规则都由 Claude 定，Codex 不改。要改先停下来，通过用户问 Claude。

**服务器**：huawei2，`cd /mnt/liyang/xingqinghua/MCVLA`。8 卡，所有步骤按顺序独占。

## 0. 开始前

1. 阶段 2 的旧队列 `stage2_queue.sh`（PID 1838402，状态 T）和它的僵尸子进程是我们自己的，**结束掉，不要恢复**。恢复会按旧计划接着跑 c0gb 和 c2v。确认 8 张卡空闲。
2. 任务表 `configs/mem_probe_tasks.json` 和统计 `configs/mem_probe_meta.json` 已由 Claude 放在服务器上，不要改。
3. 共享盘可用空间 ≥ 500 GB（采集约 16 GB，c0gb 的检查点约 280 GB）。共享盘最近下降很快，每次汇报都写上余量。

## 1. 采集（约 6 小时）

**规模（固定）**：
- 任务：训练池全部 506 个不同的任务（测试任务从不进来；去掉 3 个按配置做不成的任务）。
- 局数：每任务 8 局，共 4048 局。
- 策略：`outputs/rl_runs/c0g/hf/step_150`。
- 种子基数 80000001（与已用过的训练、采集、评测种子都不重叠）。
- 类别比例与基准接近：

  | | craft3x3 | craft2x2 | mine | kill | smelt |
  |---|---|---|---|---|---|
  | 本次采集 | 49.4% | 21.7% | 20.2% | 5.1% | 3.6% |
  | 基准 | 47.5% | 22.8% | 19.2% | 6.1% | 4.4% |

**代码改动**（只改 `src/mcvla/rl/grow_env.py` 保存 `meta.json` 的那段，不影响训练和评测逻辑）：
- `meta.json` 里加逐轮字段，与 `turn_ends` 对齐，第 k 个值对应第 k 轮开始前的状态：
  - `pos`：`[x, y, z, yaw, pitch]`，取自该步的 `player_pos`（先确认 MineStudio 里的键名）；
  - 挖掘和战斗再加 `seen` / `approach` / `aim`，取自 `components_mine` / `components_kill` 的同名数组。
- 已有的 `actions`（逐轮动作文本）和逐轮画面 `t{k}.jpg` 保持不变。
- 改完先用 1 个任务跑 2 局自检：确认字段齐全、长度等于轮数。

**命令**（沿用 `run_probe_queue.sh`，每份 8 个任务 × 8 局 = 64 局并发）：

```bash
export GROW_MODEL_OVERRIDE=$PWD/outputs/rl_runs/c0g/hf/step_150
export MCVLA_DUMP_DIR=$PWD/outputs/rl_runs/memprobe_frames MCVLA_DUMP_MOD=1
export MCVLA_HINT= MCVLA_SCHED= MCVLA_SCHED_HINT= MCVLA_PROMPT_SWAP= MCVLA_DELTA_W=
C="TAG=memprobe SEED_BASE=80000001 NCH=64 REP=8"
env $C nohup bash scripts/rl/run_probe_queue.sh 0,1,2,3 configs/mem_probe_tasks.json "$(seq -s ' ' 0 2 63)" > outputs/rl_runs/_launch/memprobe_A.log 2>&1 < /dev/null &
env $C nohup bash scripts/rl/run_probe_queue.sh 4,5,6,7 configs/mem_probe_tasks.json "$(seq -s ' ' 1 2 63)" > outputs/rl_runs/_launch/memprobe_B.log 2>&1 < /dev/null &
```

**验收**（不满足就报告，不要改规模）：
- 4048 局齐全，帧目录 4048 个，每局 `meta.json` 字段齐全。
- 没有带提示的局。
- 同一任务的 8 局种子各不相同。
- 总体成功率预计在 0.60–0.65（c0g 在训练过的任务上评测是 0.595，训练后期是 0.65）。落在 0.55–0.70 之外就报告；分类别列出。

## 2. 两组 SFT：只差"带不带历史"（约 2 小时）

**数据**：
- 用 `scripts/sft/build_rft_data.py` 从 `memprobe_frames` 取全部成功局，参数用默认值（每任务最多 600 个样本，种子 0）。预计约 2600 局成功、约 10 万个样本。
- A、B 两组的样本集合（局, 轮）必须**完全相同**，只有输入格式不同。

**A（对照，GROW 原格式）**：与现在完全一样：系统提示词写任务，用户消息是 "Your observation: " 加当前一帧（640×360）。

**B（带历史）**，用户消息依次是：
1. 文本 `Your recent actions (oldest first): `，接上最近 8 轮的动作输出原文（去掉结束符，按时间顺序直接拼接）。第 0 轮写 `none`；不足 8 轮就有几轮放几轮。
2. 文本 `Earlier observations (32, 8 and 2 turns ago): `，接 3 张更早的画面，缩到 320×180。分别取第 t−32、t−8、t−2 轮的画面；不存在时用第 0 轮的画面。
3. 文本 `Your observation: `，接当前一帧（640×360，不变）。

系统提示词与 A 相同，只在动作 token 上计算损失。

**训练**（两组完全相同）：
- 起点：c0g（`outputs/rl_runs/c0g/hf/step_150`）。
- 超参数与 v1c 相同：`scripts/sft/train_rft.py`，学习率 3e-6，1 个 epoch，cosine，warmup 0.03，有效批 64（4 × 2 × 8 卡），冻结视觉编码器。
- `--max-len`：A 用 1536，B 用 2560。

**验收**：
- 两组的样本数和样本键列表相同（附两组的 md5）。
- 两组都**没有任何样本被截断**：`train_rft.py` 从末尾截断，截断会把动作标签截掉。报告最大和 99% 分位的序列长度。
- B 的样本里，图片数恒为 4。

## 3. 评测（A 约 3.5 小时，B 约 4.5 小时）

**B 需要在推理时带历史**：
- `src/mcvla/rl/grow_manager.py` 的 `make_obs_view` 为每个环境维护最近的动作文本和画面缓存，reset 时清空，拼出与第 2 节**完全相同**的提示词。
- 确认 MTRL 的多图预处理可用。
- vLLM 要设 `limit_mm_per_prompt={"image": 4}`（默认是 1）。
- 历史功能用环境变量开关，默认关闭；关闭时行为必须与现在逐字节一致。

**一致性检查**（必须通过才开始评测）：任取 `memprobe_frames` 里 20 个样本，用 SFT 数据管线和 rollout 提示词构造各生成一次，提示部分的 token id 必须完全相同。

**命令**：
- 评测名 `ma`（A）、`mb`（B）。两组都在完整的两个评测集上跑：`bash scripts/rl/eval_clean.sh ma <A 目录>`；B 打开历史开关后同样运行。
- 每组 2392 局原始评测局，任务、种子、分份与以往所有模型相同，可以逐局配对。

**分析**：
```bash
python scripts/rl/analyze_clean.py --name ma mb --ref c0g
python scripts/rl/analyze_clean.py --name mb --ref ma
```
完整输出交给 Claude。

## 4. 接着跑 c0gb（约 27 小时）

评测完成后**立即**开始，不用等 Claude 的判断。无论检验结果如何，c0gb 都需要（它是普通 GROW RL 的第二次训练，是之后所有方法的对照）。

- 设置与 c0g 完全相同，只有训练序列改为 1：`run_arm c0gb base GROW configs/clean_sched_prior_grow.json c0b 1`。
- 从 `stage2_queue.sh` 里单独调用这一组。**不跑 c2v**。
- 完成后运行 `analyze_clean.py --name c0b --ref c0g` 和 `analyze_seeds.py`。

## 5. 汇报节点

1. 采集开始、过半、结束（附第 1 节的验收结果）。
2. 两组 SFT 结束（附第 2 节的验收结果）。
3. 一致性检查结果。
4. 两组评测结束：附第 3 节分析命令的完整输出。
5. c0gb 第 0 步验证、训练结束、评测结束。
6. 任何异常或需要改代码的地方：现象、原因、改了哪里、怎么验证的。

## 6. 禁止事项

- 不改任务表、局数、种子、起点权重、超参数、历史格式、评测设置。
- 不设 `actor_rollout_ref.rollout.seed`。
- 不删任何检查点、帧目录或评测结果。
- 只结束本实验自己的进程。
- 从 Windows 上传的 shell 脚本必须是 LF 换行。

## 7. 预先定好的判断（Claude 负责，写在这里是为了事先固定）

**门槛 1（描述性，用采集数据）**：
- 只比较每局前 40 轮，避免失败局更长造成的偏差。
- 每个类别的"没有记忆"特征：
  - 合成 / 熔炼：格子摆了又清掉 ≥ 2 次，或者回到 ≥ 10 轮前出现过的同一界面状态、中间没有进展；
  - 挖掘：目标不在视野时，有 ≥ 30% 的轮次回到 20 轮前到过的 2 格以内；或者前 30 轮的朝向变化不到 270°；
  - 战斗：目标连续 ≥ 10 轮不在视野内。
- 通过条件：按基准比例加权，带这些特征的失败局占全部失败的 ≥ 30%；并且至少 3 个类别里，失败局的特征率是成功局的 2 倍以上。

**门槛 2（决定性）**：
- 未见任务上 B − A 加权 ≥ +3，且按任务整群的 95% 区间不跨 0。训练过的任务和三栏（采集 / GUI / 战斗）一并报告。
- 如果 B − A 落在 +1.5 到 +4.5 之间，两组各换一个数据顺序种子再训一次、评一次，取平均后再判断。

**之后的走向**：
- 门槛 2 通过：做带历史的 RL，两次训练，与 c0g、c0gb 比较。
- 门槛 2 不过但门槛 1 明显通过：SFT 数据来自没有记忆的策略，可能低估了历史的作用，改用 RL 层面的小规模检验。
- 两个都不过：放弃记忆这条线，转去检验每任务局数不足的假设（H2）。
