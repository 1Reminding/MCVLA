# e4b 完成、开发集两次复现与 e4bF 评测恢复

最新队列核验：2026-12-08T18:15:18.146419-08:00（洛杉矶）。本报告的正式开发集比较仅使用已完成的 e4、ec0、ec1、e4b；e4bF 部分进度仅用于监控。

最主要的新结论：开发集的两次训练复现门槛通过。未见任务上，EC 两次平均 77.17%，RL 两次平均 69.62%，差 +7.55 个百分点，任务聚类配对 95% 区间 [5.08,10.09]。这支持效果复现；周期巩固相对末次 SFT、额外计算和优化器重置的独立贡献仍待后续对照。

## 当前进度与启动故障恢复

| 阶段 | 状态 |
|---|---|
| e4b RL150 | 12 月 8 日 08:52 PST 完成，150 次更新 / 9,600 个计划训练槽位 |
| e4bF 最后一次 SFT | 10:00 PST 完成，模型与数据验收通过 |
| e4bF 64 局诊断 | 10:09 PST 完成，40/64 → 41/64，健康检查通过 |
| e4b 开发集 | 13:44 PST 完成，2,392 个计划槽位，0 无效、0 重试 |
| e4bF 开发集 | 原名称校验失败后已恢复；别名 ebf，最新 128/2392 个槽位完成 |
| e4b All | 等待 e4bF 开发集和规定分析结束后自动启动 |
| e4c/e4L、ecL、其他评测 | 尚未启动，保留原规划顺序 |

原队列对评测名称长度的适配遗漏了 e4bF：冻结的 eval_clean.sh 为 Ray socket 路径限制要求名字不超过 3 个字符，而 e4bF 有 4 个字符。13:44:30 PST 在启动前校验失败，尚未运行任何 e4bF 正式评测局；原失败日志只有这条错误，未产生对应分块输出。模型训练和 SFT 均已成功。

按照此前继续实验的授权，新增独立恢复控制器，使用 ebf 作为 e4bF 的评测别名。模型路径、任务列表、种子、评测预算、重试与评分规则沿用冻结实现。原 STOP、日志及完成产物保留，没有重跑训练、SFT、64 局诊断或 e4b 开发集。已完成 e4b 的 2,392 局在 CPU 上重新核验覆盖、终态和初始化；恢复控制器共冻结 1,570 个输入文件。

当前控制器 PID 591737，阶段 eval_ebf，存活=True，STOP=False；已检查 128 个新完成评测局的终态和配置，当前无效局 0、重试 0。共享盘余量 124.27 TiB。

当前状态见 [恢复队列](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/rl_runs/_launch/ec_followup_resume_20261209/status.json)；旧队列目录中的 resumed_by.json 指向此处。新的分析口径来自 [Claude 12 月 8 日说明](/mnt/chenhanting/liyang/xingqinghua/MCVLA/docs/claude_notes_20261208.md)，执行顺序仍按 12 月 7 日说明。

## 开发集：两条训练序列的收益一致

主表为按基准家族比例加权的 ASR。开发集包含 137 个当前 RL 训练池外任务、138 个池内任务，各 8 局。每模型执行 2,392 个计划评测槽位，其中 192 个非熔炼 probe 记录不进入主评分，最终评分为 275×8=2,200 局；四模型共同无效集合为空。池外仅指当前 RL 训练池，不表示预训练未见。

| 模型 | 未见任务 ASR | 训练任务 ASR |
|---|---:|---:|
| e4 | 68.74% | 66.60% |
| ec0 | 76.23% | 73.42% |
| e4b | 70.50% | 66.90% |
| ec1 | 78.11% | 76.12% |
| RL 两次均值 | 69.62% | 66.75% |
| EC 两次均值 | 77.17% | 74.77% |

| 配对比较 | 未见任务差（百分点）[95% 区间] | 训练任务差（百分点）[95% 区间] |
|---|---:|---:|
| ec0 − e4 | +7.49 [+4.55, +10.52] | +6.82 [+4.07, +9.60] |
| ec1 − e4b | +7.61 [+4.53, +10.74] | +9.22 [+5.87, +12.60] |
| e4b − e4 | +1.76 [-1.12, +4.80] | +0.30 [-2.71, +3.24] |
| ec1 − ec0 | +1.87 [-0.51, +4.30] | +2.70 [-0.16, +5.60] |
| EC 两次均值 − RL 两次均值 | +7.55 [+5.08, +10.09] | +8.02 [+5.72, +10.36] |

预设判断为“未见任务两次平均增益 ≥3 个百分点，且任务聚类区间下界 >0”；实际为 +7.55 [5.08,10.09]，confirmed=true。基线第二次点估计提高 1.76 个百分点，EC 第二次提高 1.87，因而配对收益依然接近：+7.49 与 +7.61。两种方法各自的运行间差异区间均包含零，不声称第二次训练本身显著更强。

统计沿用 analyze_seeds.mean_over 与 analyze_clean.compare，在共同无效掩码后计算每个任务/种子的两次训练均值；按家族分层、任务名聚类重采样 10,000 次。区间反映任务不确定性，不代表仅凭两次训练已经充分估计训练随机性。

## 类别与效率：GUI 收益较稳定，采集和战斗仍有不确定性

| 开发集未见类别 | ec0 − e4 | ec1 − e4b | 两次平均差 [95% 区间] |
|---|---:|---:|---:|
| 3×3 合成 | +5.83 | +5.56 | +5.69 [+1.67, +10.28] |
| 2×2 合成 | +9.50 | +11.00 | +10.25 [+5.50, +15.00] |
| 采集 | +0.42 | +2.50 | +1.46 [-2.50, +5.21] |
| 战斗 | +5.63 | +8.12 | +6.87 [-0.31, +14.06] |
| 熔炼 | +48.53 | +33.82 | +41.18 [+32.35, +49.26] |

熔炼和两类合成在两条序列上均为正；两次平均的采集和战斗区间包含零，暂不作稳定类别提升结论。类别区间未做多重比较校正。这是新完成的开发集证据，不能直接套用前期训练中的类别差异。

| 未见任务指标 | e4b | ec1 |
|---|---:|---:|
| 100 步内加权成功率 | 33.46% | 36.34% |
| 200 步内加权成功率 | 54.38% | 58.30% |
| 300 步内加权成功率 | 61.66% | 67.28% |
| 400 步内加权成功率 | 65.81% | 71.81% |
| 600 步内加权成功率 | 70.50% | 78.11% |
| 0–600 步归一化曲线面积 | 0.5293 | 0.5781 |
| 至少成功一次的任务比例 | 89.05% | 91.24% |
| 8 局全部成功的任务比例 | 33.58% | 39.42% |
| 各自成功局平均步数 | 160.79 | 173.81 |

双方都成功的 619 局中，平均步数为 150.36→142.73，ec1 少 7.63 步；未见任务逐任务胜/平/负为 61/55/21。各自成功集不同，不能用它们的成功局平均步数直接判定哪一个模型更快。FT 和全 8 局成功比例是任务等权，ASR 与预算曲线采用基准家族权重。

![开发集复现与预算曲线](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/development_results.png)

## 完整训练与末次 SFT

e4b 完成 150 次更新、9,600 个训练槽位；3 个环境故障组整组排除后保留 9,576 局，训练成功率 67.68%。9,600 个请求配置与 ec1 对应，实际初始状态哈希有 755 处不同。完整训练帧验收已通过，诊断总量为 448 局。

| 更新窗口 | ec0 − e4（训练百分点） | ec1 − e4b（训练百分点） |
|---|---:|---:|
| 1–25（汇总排除） | -0.63 | -1.63 |
| 26–50 | +3.19 | -0.19 |
| 51–75 | +6.06 | +0.88 |
| 76–100 | +2.44 | +3.39 |
| 101–125 | +8.06 | +3.69 |
| 126–150 | +8.50 | +5.06 |

按最新说明，训练合计排除巩固前的第 1 段。第 26–150 次的共同有效局均增益为序列 0 +5.65、序列 1 +2.57 个百分点；若固定基准家族权重、家族内任务名等权，则分别 +5.62 [4.18,7.10]、+2.35 [0.94,3.81]。此处明确列出两种训练汇总口径，均为在训练过程中变化的策略所采样的数据，不是最终评测或因果估计。

序列 1 后两段训练收益增至 +3.69、+5.06；最后 25 次 e4b/ec1 成功率为 69.81%/74.88%。最后 10 次 entropy 为 e4b 0.5156、ec1 0.4821，未显示 EC 特有的更高熵。该日志是更新前 token 均值诊断，包含框架 padding，不等于轨迹加权熵正则项。

e4bF 使用 213,194 个样本，覆盖 463 个任务，来自筛选后的 5,324 条成功轨迹；每任务最多 600 样本、新的优先。执行 1 epoch、3,331 次优化器更新，有效 batch 64，学习率 3e−6，最长实际序列 513，0 截断。平均训练 loss 0.5042，日志范围 0.4754–0.5340，梯度和 loss 均有限。

末次 SFT 前后的 64 局诊断为 40/64→41/64，即 +1.56 个百分点，任务聚类区间 [-9.38, +12.50]。这不足以判断末次巩固收益，且诊断不包含熔炼；完整开发集正在运行。

![完整训练与诊断曲线](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/training_complete.png)

![末次 SFT loss 与梯度](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/e4bF_sft.png)

| 阶段 | 实测墙钟小时 | 分配 GPU 小时 |
|---|---:|---:|
| e4b RL + 训练诊断 | 21.964 | 175.715 |
| e4bF SFT 完整进程 | 0.926 | 7.409 |
| e4bF 64 局诊断 | 0.159 | 1.269 |
| e4b 开发集评测 | 3.580 | 28.641 |

其中 SFT 内部报告的纯训练计算为 6.782 GPUh；完整进程分配为 7.409 GPUh，两者包括的加载/保存开销不同。训练与 SFT/诊断总分配约 184.393 GPUh，开发集评测单独记账。

## All 与仍待解决的归因问题

当前没有新增 e4b All 成绩。已有 All 三类宏平均仍为 GROW 58.44%、e4 63.83%、ec0 68.95%、ec1 71.81%、EC 两次均值 70.38%；本次已确认 ec1 All 分析文件与上一快照一致。All 的三类等权宏平均与开发集的家族比例加权总分是不同指标。

开发集两次配对复现已经满足预设标准。还需要 e4bF − e4b、ec1 − e4bF 判断末次巩固和周期巩固的差异；e4c 判断等计算收益，重置优化器消融另按规划处理。当前不能将已有提升全部归因于周期巩固本身。

恢复队列接下来自动完成 e4bF 开发集→两次复现及末次 SFT 对照分析→e4b All；此控制器仍覆盖原计划第 1–2 步。e4c/e4L 与后续任务尚未启动。e4b 开发集实测约 3.58 小时，可作为 e4bF 吞吐参考，但不承诺完成时间，也不将部分评测分数外推为完整结果。

## 可复核产物

- [开发集 ASR/SD/Steps/预算/稳定性 CSV](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/development_metrics.csv)
- [各次训练及两次均值配对比较 CSV](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/paired_development_comparisons.csv)
- [完整训练分段配对 CSV](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/training_paired_windows.csv)
- [末次 SFT 损失曲线 CSV](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/e4bF_sft_curve.csv)
- [预设复现门槛与完整分类统计](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/paired_two_sequence.json)
- [完整分析和曲线数据](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/analysis.json)
- [开发集结果图 PDF](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/development_results.pdf)
- [完整训练图 PDF](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/training_complete.pdf)
- [末次 SFT 图 PDF](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/e4bF_sft.pdf)
- [恢复后的实时进度与首批验收](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/live_status.json)
- [本次分析脚本](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/analyze_current.py)
- [绘图脚本](/mnt/chenhanting/liyang/xingqinghua/MCVLA/outputs/analysis/ec_progress_20261209T0200Z/plot_results.py)
