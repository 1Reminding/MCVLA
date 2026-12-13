# 第四轮设计：在 GROW 没有信号的地方测过程信用（2026-11-22）

前情见 [rl_round3_results_20261122.md](rl_round3_results_20261122.md)：
- 在试点任务（初始成功率 25–75%）上，v3 的过程项只占 GROW 优势的 1–3%，v3 与 GROW 无可分辨差异。
- 试点规模下，训练之间的波动（留出任务约 ±9 个点）大于任何方法差异。

## 0. 一句话

**结果优势管成败可分的组，过程信用接管全失败的组。**

- 在全失败组里，GROW 的优势恒为 0。
- 过程信用用同族其他任务标定的里程碑价值给出方向：靠近出结果的状态为正，进错工作台为负。

第四轮把训练放到这个区域：一半训练任务是难任务，组内经常 8 局全失败。只有在这里，方法才可能有 25 个点以上、在当前噪声下测得出来的效应。

**重要更正（探测时发现）：**

- 第二、三轮在线训练时，craft / smelt 的 GUI 里程碑是坏的。原因是背包槽位键在线为整数，解析器只认字符串，详见第三轮结果文档开头的更正。
- 已修复。第四轮是 craft / smelt 过程信用第一次真正被训练用到。
- 第一次探测（`r4probe`，修复前）只跑完第 0、1 份就停掉了：其成败有效、里程碑无效。修复后用 `r4probe2` 重跑全部 8 份，选任务时成败两次合并（`--extra-tags r4probe`）。

## 1. 证据：为什么是这个区域、这些任务族

数据：第一次探测的 399 条初始模型轨迹，101 个任务（`outputs/phi_v3/`）。

- 脚本：`PYTHONPATH=src python scripts/analysis/r4_offline.py outputs/phi_v3/components.pkl outputs/phi_v3/trajectories.csv`，下面三项结果都由它给出。
- 它的估计与生产代码 `_LiftTables` 逐项一致，最大差 4e-16。

**(a) 全失败任务里，失败局并不都一样。** 熔炼和合成的难任务尤其如此：

| 族 | 失败局里程碑的典型差异 |
|---|---|
| smelt（brick、terracotta、glazed terracotta 等） | 有的局进错工作台（7），有的装好了料（4）、在烧（5）、甚至出了结果却没取（6） |
| craft（chest、bowl、fire_charge、powered_rail） | 有的局停在打开工作台（1），有的往网格放了东西（2–4） |
| mine 难任务（bricks、white_bed 等） | 失败局全都停在 0（没找到目标），过程信用与 GROW 一样为 0 |
| kill | 里程碑不可靠：见 (b) |

**(b) 里程碑价值能跨任务迁移（kill 除外）。**

检验方法（离开任务）：对每个有成有败的任务，藏起它自己的全部结果，只用同族其他任务标定价值，看整局净过程信用能否在该任务内部区分成败。

| 族 | 任务数 | AUC（第三轮估计 / 第四轮估计） |
|---|---|---|
| mine | 8 | 0.97 / 0.97 |
| craft | 18 | 0.998 / 0.997 |
| smelt | 9 | 0.93 / 0.92 |
| **kill** | 15 | **0.35 / 0.20（反向）** |

kill 的成功局常常检测不到伤害，所以 kill 的里程碑不能用：**ρ_kill 固定为 0**。这个检验也替代了第三轮的在线门控：在线门控不稳定，craft 被关掉、kill 没关掉。

**(c) 第三轮的价值估计在难任务上会失效。**

第三轮（shrink）的做法：任务级均值 V_t(m) 直接向族级收缩。一个一直失败的任务在缓存里攒的失败局越多，常去的里程碑的 V 越接近 0，罕见的里程碑仍保留族级值。

把同一难任务的失败局从约 3 局增加到约 24 局（训练中 8 步缓存的典型数量），熔炼全失败任务上的变化：

| 转移 | shrink（N≈3 → 24） | lift（N≈3 → 24） |
|---|---|---|
| 进入 7（进错工作台） | −0.095 → **−0.017**（惩罚几乎消失） | −0.199 → −0.199 |
| 进入 4（装好料） | +0.018 → **−0.063**（均值变号） | +0.102 → +0.102 |
| 进入 5 / 6（罕见） | 被放大到 +0.56 / +0.36 | +0.235 / +0.138 |

合成全失败任务上，"进入 2（往网格放东西）"在 shrink 下也从 −0.04 变成 +0.01。

## 2. 方法改动（只改 M2：里程碑价值怎么标定）

M1 里程碑、M3 过程项（完成前 δ = V(m') − V(m)，λ = 0.95 累加）、合成方式都与 v3 相同。

**M2′ 任务内提升量 + 按结果方差加权的族级迁移**（`value_mode=lift`，`src/mcvla/rl/advantage.py: _LiftTables`）：

    V_t(m) = c_t + L_t(m)
    c_t    = 本任务各局、各完成前里程碑上折扣回报 g 的均值（任务难度；δ 只用差值，c_t 在一局内抵消）
    y      = g − c_t（任务内中心化：在本任务里，处于 m 比平均好多少）
    w_t    = 4 p_t (1 − p_t)（本任务结果的方差，即伯努利的 Fisher 信息；p = 0.5 时为 1）
    L_f(m) = Σ_t w_t Σ y / (Σ_t w_t N_t(m) + κ_f)      族级提升量，向 0 收缩
    L_t(m) = (w_t Σ y + κ L_f(m)) / (w_t N_t(m) + κ)

为什么这样做，可以讲清楚：

- **任务难度和里程碑好坏分开。** shrink 把"这个任务难"和"这个里程碑不好"混在一起：在难任务里常见的里程碑，看起来就差。lift 先在任务内中心化，再在族内汇总。
- **只有结果有方差的任务才提供方向。**
  - 全失败或全成功的任务，结果没有方差，不能说明哪个里程碑更好，所以权重为 0。
  - 它的方向完全来自同族其他任务，不随它自己失败局的多少衰减（自检 9）。
  - 有成有败的任务按 p(1−p) 加权，这正是二项结果在 logistic 模型下的信息量。
- **仍然是势函数差，第三轮的性质都保留**，自检 1–8 在 lift 下都通过：
  - 沿一局可伸缩；来回刷里程碑无利可图；
  - 里程碑没有信息时恰好退化为 GROW；
  - 留一估计，而且是精确的（自检 11）。
- **全失败组的量级合适。** 在探测数据上，熔炼全失败组里有转移的那一轮，过程项约 ±0.6–0.8（除以 σ_floor = 0.25 之后），与混合组里 GROW 优势约 ±1 的量级相当；没有转移的轮为 0。

**M4′ 可信度**：不再在线估计，按第 1 节 (b) 的离线留任务检验固定：mine / craft / smelt 为 1，kill 为 0。

## 3. 任务（先探测，再按事先定好的规则选）

第一次探测每个任务只有 3–7 局，0/4 可能对应真实成功率 0–50%。所以先用初始模型重新探测候选任务：

- **候选**（`configs/r4_probe_tasks.json`，59 个）：
  - 全部 35 个熔炼任务；
  - 第一次探测里成功率 ≤ 25% 的 9 个合成任务；
  - 随机 15 个未探测过、需要两种以上原料的合成任务（种子 4）。
- **探测**：每任务 8 局，种子基数 30000001，记录里程碑序列。
  - 脚本：`scripts/rl/run_probe_queue.sh`，两个槽位并行。
  - 共 472 局，约 1 小时 GPU。

**选任务规则**（`scripts/rl/analyze_probe.py`；p̂ 合并两次探测的成败）：

- **分类：**
  - hard-structured：p̂ < 0.25；失败局的签名（走到的最远推进里程碑，是否进错工作台）至少两种；至少 25% 的失败局有推进或进错工作台。
  - hard-flat：p̂ < 0.25，但失败局都停在同一处。不选，因为过程信用与 GROW 一样为 0。
  - anchor：0.25 ≤ p̂ ≤ 0.8。
  - easy：p̂ > 0.8。不选。
- **分配：** 每族（smelt、craft）
  - hard-structured 按 p̂ 排序，交替分给训练 / 留出；训练优先凑满 4 个，留出最多 4 个。
  - anchor 按 |p̂ − 0.5| 排序，前 3 个训练，接下来 2 个留出。
  - 另加 2 个 kill 任务作阴性对照：`kill_entity:horse`、`kill_entity:salmon`。ρ_kill = 0，所以这两个任务上两臂的优势逐行相同；它们上的差异只能来自训练波动或跨任务迁移。
- **预期规模：** 训练 16 个任务（每族 4 难 + 3 锚，加 2 个 kill），留出最多 12 个。
- **写出的文件：**
  - `configs/r4_train_tasks.json`
  - `configs/r4_val_tasks.json`：留出任务，训练中每 10 步验证一次
  - `configs/r4_eval_tasks.json`：训练 + 留出，用于检查点评测
- **已知局限：** 16 种 glazed terracotta 结构相同，只是颜色不同。如果留出任务里多是 glazed terracotta，"留出泛化"的说服力有限，报告时单列。

### 3.1 探测结果与最终任务表（2026-11-22）

修复后的探测 `r4probe2`：59 个任务各 8 局，共 472 局。成功率合并了修复前 `r4probe` 的 128 局成败，以及第一次探测的成败。
完整表格在远端 `outputs/rl_runs/r4probe2_analysis.json`。

**分类结果：**

| 族 | hard-structured | hard-flat（不选） | anchor | easy |
|---|---|---|---|---|
| smelt | 18（其中 7 个 p̂ = 0） | 0 | 16 | 1 |
| craft | 6 | 2（powered_rail、iron_ingot：失败局几乎都没往网格放东西） | 12 | 4 |

- smelt 失败局里最常见的是**进错工作台**：多数难任务的失败签名都带 w，例如 terracotta 的失败局全都进过错误工作台。这正是 lift 估计会给负信用的转移。
- craft 失败局多停在往网格放了一部分（2–3）。

**规则修订（训练开始前）：** 原规则把 hard-structured 按 p̂ 排序后交替分配。smelt 有 18 个难任务，原规则选出的 8 个全是 p̂ = 0；p̂ 在 0.08–0.2、最可能学得动的任务一个都没有。
修订为：超过 8 个时，先在难度范围内均匀取 8 个（下标 round(linspace(0, n−1, 8))），再交替分配。原规则仍可用 `--no-spread` 复现。

**最终任务表：**

| | smelt | craft | kill |
|---|---|---|---|
| 训练·难 | cyan_glazed_terracotta 0/8、terracotta 0/20、brown_glazed_terracotta 1/8、smooth_sandstone 1/8 | blue_concrete_powder 0/8、chest 0/11、torch 1/11、pink_wool 3/16 | |
| 训练·锚 | cooked_beef 6/12、magenta_glazed_terracotta 6/12、smooth_quartz 8/15 | green_stained_glass_pane 4/8、black_concrete_powder 3/8、dark_oak_fence 6/16 | horse、salmon（阴性对照） |
| 留出·难 | popped_chorus_fruit 0/16、lime_glazed_terracotta 1/12、gray_glazed_terracotta 1/8、cooked_cod 3/15 | bowl 0/12、fire_charge 0/12 | |
| 留出·锚 | cooked_rabbit 11/20、green_glazed_terracotta 7/16 | green_terracotta 3/8、light_blue_banner 5/8 | |

- 训练难任务的初始成功率平均约 6.6%，留出难任务平均约 6.8%。
- 预计每步约 1.4 个全失败组，满足规则 5 的 1.5–2.5 的下限附近。
- 报告时，留出难任务中非 glazed terracotta 的（popped_chorus_fruit、cooked_cod、bowl、fire_charge）单列。
- blue_concrete_powder（难）与 black_concrete_powder（锚）配方结构相同，只差染料，是族内迁移最直接的一对。

### 3.2 用在线数据重做的非循环检验（修正第 1 节的证据强度）

第 1 节 (b) 的迁移 AUC 用整局净信用，有循环：成功局完成前的最后状态本来就是"即将完成"。另外，它用的是离线数据，每任务只有 3–7 局。

这里改用修复后的 472 局在线探测数据（`scripts/analysis/early_signal.py`）：

- 只看前 T0 轮，只保留到第 T0 轮还没结束的局；
- 价值只用同族其他任务标定；
- 在同一任务内部比较后来成功与失败的局。

| T0（轮） | smelt：第 T0 轮的提升量 AUC | craft：同左 |
|---|---|---|
| 10 | 0.63 | 0.62 |
| 20 | 0.68 | 0.65 |
| 40 | 0.71 | 0.59 |
| 60 | 0.80 | 0.53 |

smelt 有 28 个任务、224 局；craft 有 12–16 个任务、74–127 局。

- **smelt 的里程碑在结局之前就携带了成败信息**，这是第四轮的主要依据。
- **craft 的信号弱，接近随机。** 成功局多用配方书一步填满，手动放了一部分并不预示成功。所以 craft 难任务预期收益小，报告时单列。
- **"进错工作台"的作用要打折扣。**
  - 在有成有败的 smelt 任务里，进过错误工作台的局只有 3% 成功（3/108），没进过的 68%（79/116）。
  - 但失败局更长（中位 150 轮，成功局 80 轮），进错的机会更多，这里有暴露时间混淆。
  - 在等长前缀里，"前 T0 轮进过错"几乎不预测结局（AUC 0.50–0.54，T0 = 60 时为 0.42）。
  - 所以对进错工作台的负信用未必能直接转化为成功率；更可能起作用的是"推进到装好料、在烧"的正信用。

## 4. 实验臂与预算

除优势估计外，设置与第三轮完全相同：GROW 官方权重，学习率 5e-6，每步 4 任务 × 8 局，每局最多 600 步，每步更新 2048 行，60 步。

| 臂 | 优势 | 训练序列 |
|---|---|---|
| `r4_grow_a` / `r4_grow_b` | GROW | a / b |
| `r4_msvt_a` / `r4_msvt_b` | v3 + lift + 固定 ρ（kill 0），β = 1，λ = 0.95 | a / b |

- **训练序列**：`MCVLA_TRAIN_SEQ` 取 0 / 1，换任务顺序与种子。
  - 同一序列上两臂逐轮配对，也就是每轮的任务和种子相同。
  - 两条序列让结论不依赖某一种任务顺序。
  - 第三轮说明了，每组只跑 1 次训练是不够的。
- **λ 取 0.95，不取 1**：难任务里的推进常常是暂时的，例如装好料之后又退出来。
  - λ = 1 时，过程项是"完成前最后状态 − 当前状态"，暂时的推进净得 0。
  - λ < 1 时，推进那一轮仍拿到 (1 − λ^k) 倍的正信用，k 是之后退回所隔的轮数。
- **排法**：两个槽位，各 4 张卡。
  - 槽位 A：`grow_a → msvt_b`
  - 槽位 B：`msvt_a → grow_b`
  - 这样每个时间段两臂各有一个在跑，机器负载对两臂相同。
  - 难任务的失败局都跑满 600 步，预计每次训练约 10 小时（第三轮约 7.5 小时）。
- **评测**：
  - 第 50、60 步两个检查点，各 2 组种子，每任务 2 局，任务表 `r4_eval_tasks.json`。
  - 加初始模型同一任务表、同样种子的评测。
  - 约 18 个评测，两个槽位并行约 2 小时。
  - 第三轮的验证曲线相邻两次常差 10 个点以上，两个检查点取平均可以压掉一部分检查点之间的波动。
- **合计**：探测约 1 小时，训练约 20 小时，评测约 2 小时。

启动命令（远端；探测完成、任务表写出并核对之后再执行）：

```bash
# 探测（两个槽位）
TAG=r4probe2 SEED_BASE=40000003 nohup bash scripts/rl/run_probe_queue.sh 0,1,2,3 configs/r4_probe_tasks.json "0 2 4 6" > outputs/rl_runs/_launch/r4probe2_A.log 2>&1 &
TAG=r4probe2 SEED_BASE=40000003 nohup bash scripts/rl/run_probe_queue.sh 4,5,6,7 configs/r4_probe_tasks.json "1 3 5 7" > outputs/rl_runs/_launch/r4probe2_B.log 2>&1 &
# 选任务
python scripts/rl/analyze_probe.py --tag r4probe2 --extra-tags r4probe --old-csv outputs/phi_v3/trajectories.csv --write
# 训练
PREFIX=r4 LR=5e-6 nohup bash scripts/rl/run_queue_v2.sh 0,1,2,3 grow_a msvt_b > outputs/rl_runs/_launch/queue_r4A.log 2>&1 &
PREFIX=r4 LR=5e-6 nohup bash scripts/rl/run_queue_v2.sh 4,5,6,7 msvt_a grow_b > outputs/rl_runs/_launch/queue_r4B.log 2>&1 &
# 评测
EVAL_TASKS=$PWD/configs/r4_eval_tasks.json TAGP=r4b nohup bash scripts/rl/run_eval_queue.sh 0,1,2,3 \
  "r2_grow:0 r4_grow_a:50 r4_grow_a:60 r4_msvt_a:50 r4_msvt_a:60" > outputs/rl_runs/_launch/eval_queue_r4A.log 2>&1 &
EVAL_TASKS=$PWD/configs/r4_eval_tasks.json TAGP=r4b nohup bash scripts/rl/run_eval_queue.sh 4,5,6,7 \
  "r4_grow_b:50 r4_grow_b:60 r4_msvt_b:50 r4_msvt_b:60" > outputs/rl_runs/_launch/eval_queue_r4B.log 2>&1 &
# 分析
python scripts/rl/analyze_r4.py --arms grow=r4_grow_a,r4_grow_b msvt=r4_msvt_a,r4_msvt_b
```

**每次启动后先看训练前验证**：留出任务上应接近探测得到的初始成功率；如果明显偏低，先查采样设置，第三轮的种子事故就是这样发现的。

## 5. 判定规则（事先定好）

主指标：难任务（train-hard ∪ held-hard）上的成功率差 msvt − grow。

- **配对单位**：同一训练序列、同一检查点、同一 (任务, 种子)。
- **区间**：按任务做整群自助法，因为任务是推广的单位。

规则：

1. **方法成立**，三条同时满足：
   - 难任务的差 > 0，且 95% 区间不含 0；
   - 两条序列各自的差都 > 0；
   - 双重差分（难任务的差 − kill 对照的差）> 0。
2. **泛化**：只有在 held-hard 单独的区间不含 0 时，才说"在没见过的难任务上也更好"；否则只说"在训练的难任务上更好"。
3. **无害**：锚点任务（train-anchor ∪ held-anchor）上的差不低于 −5 个点。
4. **噪声检查**：如果 kill 对照上的差的绝对值不小于难任务上的差，整轮按噪声处理，不论规则 1 是否满足。
5. **训练诊断**（每步看）：
   - `msv/n_groups_allfail`：每步约 1.5–2.5 组，否则任务太易或太难；
   - `msv/abs_proc_allfail` > 0.05，否则过程项太弱；
   - `msv/telescope_err_max` ≈ 0，`msv/n_len_mismatch` = 0；
   - kill 组的优势与 GROW 逐行相同（ρ_kill = 0）。

**如果规则 1 不满足**：结论是"在当前规模下，过程信用在难任务上也没有可测的收益"。之后，要么把 β 加大到 2（`msvb2` 一类的臂），要么回到对训练稳定性本身的改进（降学习率、更大的批），不再在信用分配上加复杂度。

## 6. 改动清单

- `src/mcvla/rl/advantage.py`：`_LiftTables`、`_make_tables`、`_value_fn`，`msv_advantage(value_mode=…)`；新诊断 `msv/n_groups_allfail`、`msv/abs_proc_allfail`。默认 `shrink`，与第三轮逐行相同。
- `scripts/rl/check_msv.py`：1–8 在两种模式下都检查，另加 lift 专项 9–12。
- `scripts/rl/patch_mtrl.py`：第四轮补丁，把 `value_mode` 传给 msv。v3 补丁加了"已打过"的标志，保证重复执行不重复插入。
- `scripts/rl/train_grow.sh`：`+algorithm.msv.value_mode=${MSV_VALUE:-shrink}`。
- `src/mcvla/rl/grow_env.py`：`MCVLA_TRAIN_SEQ`（默认 0，与第一至三轮完全相同）。
- `src/mcvla/rl/grow_manager.py`：每局日志加 `ms`（里程碑序列）与 `fam`。
- `src/mcvla/state/gui_parser.py`：**修复**背包槽位键类型（在线为整数）；回归检查 `scripts/analysis/check_inventory_keys.py`。
- `scripts/rl/launch_pilot.sh`：臂 `grow_a|grow_b|msvt_a|msvt_b`。这些臂自动用 r4 任务表和对应序列；缺任务表时拒绝启动。
- `scripts/rl/run_eval_queue.sh`：`EVAL_TASKS`、`TAGP`，默认与第三轮相同。
- 新增：
  - `scripts/rl/run_probe_queue.sh`
  - `scripts/rl/analyze_probe.py`
  - `scripts/rl/analyze_r4.py`
  - `configs/r4_probe_tasks.json`
