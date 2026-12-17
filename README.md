# MCVLA · Minecraft 开放世界 VLA 研究归档

本仓库保留实验开发历史、实际运行的工作树、过程文档与可用于复核的结果。服务器迁移时先读 [恢复指南](docs/migration/README.md)。下载完整项目后再补充基座模型、训练帧、引擎、环境及所需检查点。

## 主要结果

2026 年 12 月 16 日完成本轮补测。周期巩固（EC）每 25 次强化学习更新，用已收集的成功轨迹做一次监督训练，每项任务最多取 600 行，优先使用近期样本。下表以同样的计划在线训练局数比较 150 次更新后的普通 RL 和 EC，每种方法取两条训练序列的均值。

| 评测 | 普通 RL | EC | 差值（百分点） | 配对任务 95% 区间 |
|---|---:|---:|---:|---:|
| [开发集 137 项](outputs/analysis/ec_evidence_20261217/controls_by_family.csv) | 69.62% | 77.17% | +7.55 | [+5.10, +10.21] |
| [MCU All zero](outputs/eval/ec_phase2_all/extensions/ecL/table.md) | 65.15% | 70.38% | +5.23 | [+3.27, +7.22] |
| [MCU All hard](outputs/eval/ec_robust_20261213/hard/table.md) | 32.63% | 35.63% | +3.00 | [+1.14, +4.85] |
| [MCU Mini](outputs/eval/ec_mcu_mini_extra_20261215/mini/table.md) | 80.33% | 88.83% | +8.50 | [+3.83, +13.17] |
| [MineDojo-300](outputs/eval/ec_minedojo300_extra_20261215r1/minedojo300/table.md) | 35.72% | 39.50% | +3.78 | [+1.56, +6.00] |

差值用未舍入的成功率计算。序列 0 比较 ec0 与 e4，序列 1 比较 ec1 与 e4b。区间反映固定检查点上的任务抽样差异，未涵盖重新训练的波动。EC 另有监督计算成本。开发集按任务族加权，All 两档对采集、GUI 和战斗三类等权。Mini 是 All 的子集，另测 30 项各 10 局。MineDojo-300 的 300 项各测 3 局，增益主要来自战斗，采集没有改善。

[完整实验总表](outputs/analysis/ec_evidence_20261217/README.md) · [最终分析与图表](outputs/analysis/ec_evidence_20261217/final/README.md) · [分模型成绩](outputs/analysis/ec_evidence_20261217/scores.csv) · [两次训练及配对区间](outputs/analysis/ec_evidence_20261217/primary.csv) · [分类指标和步数](outputs/analysis/ec_evidence_20261217/categories.md)

## 延长训练与消融

- **延长至 250 次更新。** 序列 0 的 [All 四模型配对比较](outputs/analysis/ec_evidence_20261217/extension.md)中，EC 为 70.10%，普通 RL 为 65.19%，差 +4.91 个百分点。两种方法从 150 到 250 次的提升之差为 −0.24，95% 区间为 [−4.46, +4.05]。EC 仍领先，现有数据无法确定延长训练能否扩大优势。
- **计算与优化器。** 在开发集上，ec0 比近等计算量的普通 RL（e4c）高 6.88 个百分点，比每 25 次只重置优化器的 eor 高 7.59 个百分点。[按任务族对照](outputs/analysis/ec_evidence_20261217/controls_by_family.csv)
- **巩固次数。** ec1 比只在结尾巩固的 e4bF 高 3.28 个百分点。两者的监督样本呈现次数与后续采样路径存在差异，结果无法单独识别巩固时机的作用。[监督样本和复用统计](outputs/analysis/ec_evidence_20261217/final/supervision.csv)

[六模型 MineDojo-300 复核](outputs/analysis/ec_minedojo_six_20261215T1101Z/README.md) · [Mini 配对分析](outputs/analysis/ec_evidence_20261217/mini_six/contrasts.csv) · [熔炼与流程迁移](outputs/analysis/ec_transfer_audit_20261215/README.md) · [重复成功与任务覆盖](outputs/analysis/ec_paper_audit_20261215/README.md) · [精选回放和训练画面](docs/ec_mc_visual_materials_20261215.md)

## 不用 GPU 复核

在仓库根目录运行 `python3 tools/verify_final_evals.py`。该[复核工具](tools/verify_final_evals.py)只用 Python 标准库，从逐局记录重算 55 个成功率，核对五组主比较、补测交接以及四模型和七模型两种有效试次集合。无需展开压缩日志。置信区间的重采样由各分析目录中的统计脚本完成。

[原始 All 六模型](tools/verify_openha_all.py)与 [Hard、Mini 和 MineDojo 首轮](tools/verify_extended_evals.py)仍可单独复核。Mini 和 MineDojo-300 的普通 RL 对照在看到首轮结果后补测，沿用原任务、种子和评分规则。详见[恢复与复核指南](docs/migration/README.md)。

## 研究与实验入口

- [研究背景及早期实验索引](README.server.md) 中的同步说明对应旧服务器。
- [Codex 执行日志](docs/codex_log.md) · [EC 方案](docs/codex_runbook_ec.md) · [第二阶段](docs/codex_runbook_ec_phase2.md) · [后续实验审核](docs/ec_remaining_plan_review_20261210.md)
- Claude 过程记录 [12 月 7 日](docs/claude_notes_20261207.md) · [12 月 8 日](docs/claude_notes_20261208.md) · [12 月 10 日](docs/claude_notes_20261210.md) · [清理说明](docs/claude_notes_20261211_cleanup.md)
- [评测口径](docs/paper_metrics_20261205.md) · [训练集审计](docs/ec_training_data_audit_20261205.md) · [鲁棒性评测启动](docs/ec_robust_launch_20261213.md)
- [MineDojo-300 补测记录](docs/ec_minedojo_extra_launch_20261215.md) · [Mini 与 e4L 计划](docs/ec_paper_followup_20261215.md) · [执行与交接](docs/ec_paper_followup_8gpu_20261216.md)
- [All 六模型评测表](outputs/eval/ec_phase2_all/extensions/ecL/table.md) · [各阶段分析](outputs/analysis/) · [训练与对照](outputs/rl_runs/_launch/) · [SFT 索引和报告](outputs/sft/)
- [模型和环境迁移清单](docs/hf_upload_manifest_20261213.md) · [检查点去留](docs/checkpoint_retention_20261211.md) · [原始提交与 GitHub 编号对照](docs/migration/commits.tsv)

## 仓库布局

| 路径 | 用途 |
| --- | --- |
| [src/mcvla](src/mcvla/) | 环境交互、状态、信用分配、强化学习实现 |
| [scripts](scripts/) | 训练、SFT、评测、审计、分析和环境设置 |
| [configs](configs/) | 任务划分、协议、队列与基线配置 |
| [third_party](third_party/) | OpenHA 和 MTRL 运行源码、补丁及 Hydra 配置，其余依赖按固定版本恢复 |
| [Player-1 评测依赖](runtime/ec_minedojo300/upstream/) | 仅收录版本锁内的源码、任务表、构建脚本和许可证，运行时另备引擎 |
| [outputs](outputs/) | 逐局结果、过程记录、统计分析、图表和清单 |
| [tools](tools/) | 迁移、复核和旧工作流的工具 |

历史方案可能已被后续实验证据修正。进度快照不能视为最终结果。归档中的旧路径仅反映实验时的环境。第三方代码遵循各自的原始许可。

大日志、SFT 索引与轨迹用 `.zst` 保存。[恢复工具](tools/restore_snapshot.py) 可在原路径展开数据，并从固定版本补齐第三方源码。
