# MCVLA · Minecraft 开放世界 VLA 研究归档

本仓库保留实验开发历史、实际运行的工作树、过程文档与可用于复核的结果。服务器迁移时先读 [恢复指南](docs/migration/README.md)。下载完整项目后再补充基座模型、训练帧、引擎、环境及所需检查点。

## 研究与实验入口

- [研究背景及早期实验索引](docs/migration/original_readme.md) · [原始同步说明](docs/migration/original_readme.md)记录的是旧服务器，迁移后不要直接执行旧同步脚本。
- [Codex 执行日志](docs/codex_log.md) · [EC 方案](docs/codex_runbook_ec.md) · [第二阶段](docs/codex_runbook_ec_phase2.md) · [后续实验审核](docs/ec_remaining_plan_review_20261210.md)
- Claude 过程记录 [12 月 7 日](docs/claude_notes_20261207.md) · [12 月 8 日](docs/claude_notes_20261208.md) · [12 月 10 日](docs/claude_notes_20261210.md) · [清理说明](docs/claude_notes_20261211_cleanup.md)
- [评测口径](docs/paper_metrics_20261205.md) · [训练集审计](docs/ec_training_data_audit_20261205.md) · [鲁棒性评测启动](docs/ec_robust_launch_20261213.md)
- [All 评测表](outputs/eval/ec_phase2_all/table.md) · [各阶段分析](outputs/analysis/) · [训练与对照](outputs/rl_runs/_launch/) · [SFT 索引和报告](outputs/sft/)
- [模型和环境迁移清单](docs/hf_upload_manifest_20261213.md) · [检查点去留](docs/checkpoint_retention_20261211.md) · [原始提交与 GitHub 编号对照](docs/migration/commits.tsv)

## 仓库布局

| 路径 | 用途 |
| --- | --- |
| [src/mcvla](src/mcvla/) | 环境交互、状态、信用分配、强化学习实现 |
| [scripts](scripts/) | 训练、SFT、评测、审计、分析和环境设置 |
| [configs](configs/) | 任务划分、协议、队列与基线配置 |
| [third_party](third_party/) | OpenHA 和 MTRL 运行源码、补丁及 Hydra 配置，其余依赖按固定版本恢复 |
| [outputs](outputs/) | 逐局结果、过程记录、统计分析、图表和清单 |
| [tools](tools/) | 迁移、复核和旧工作流的工具 |

历史方案可能已被后续实验证据修正。进度快照不能视为最终结果。归档中的旧路径仅反映实验时的环境。第三方代码遵循各自的原始许可。

---

# MCVLA：Minecraft 开放世界 VLA Agent 算法研究

目标：一个月内做出一个可训练的算法创新（不做 training-free），并在 OpenHA / MineStudio 等常用 benchmark 上取得提升。投稿目标是 ACL 或 ICML。

## 历史同步方式（旧服务器）

- 本地：`C:\Xing\USTC\MC`（git 仓库，分支 `main`）
- 远端：`huawei2:/mnt/liyang/xingqinghua/MCVLA`（git 工作区，允许直接接收 push）
- 本地改完代码后运行 `bash tools/sync.sh "提交说明"`，脚本会先提交，再推送到远端，远端工作区随之更新。
- 只有代码、配置和文档进 git。权重、数据和实验输出放在远端的 `assets/`、`outputs/`、`runs/` 下，这些目录已写进 `.gitignore`。

## 目录

| 目录 | 内容 |
|---|---|
| `docs/` | 调研、实验计划和结论 |
| `src/` | 算法实现 |
| `scripts/` | 训练和评测入口 |
| `configs/` | 实验配置 |
| `tools/` | 同步等工具脚本 |
| `paper/` | 本地论文 PDF，不进 git |
| `assets/`（仅远端） | 指向已下载权重的软链接，不复制大文件 |

## 与旧 V2A 目录的关系

`/mnt/liyang/xingqinghua/V2A` 里有大量失败或中途停掉的实验，结论一律不沿用。新项目只复用其中已下载的模型权重（通过软链接，只读使用）。基线代码（OpenHA、MineStudio、MCU 等）之后从官方仓库重新拉取干净版本，不使用 V2A 中改过的副本。

## 入口

- [领域调研（2026-11-17）](docs/survey_20261117.md)
- [信用分配 v3（当前方案）：结果定方向、过程定落点；里程碑价值由结果在线标定，按任务族门控](docs/credit_design_v3_20261121.md)
- [信用分配设计 v1（已被 v3 取代）](docs/credit_design_v1_20261117.md)
- [数据设计草案 v0（已被 v1 部分取代）](docs/credit_data_design_20261117.md)
- [info 探测结果](docs/probe_findings_20261117.md)
- [Φ 标注与动机统计 v2（399 条，当前版本）](docs/phi_motivation_v2_20261117.md)
- [Φ 三项小修与标签抽查](docs/phi_fixes_audit_20261117.md)
- [强模型评审执行规范（给 Codex）](docs/audit_runbook_codex.md)
- [强模型评审结果 audit_v3（Φ v1 未达标，问题清单）](docs/audit_v3_results_20261118.md)
- [Φ v2：修复与留出测试集评估](docs/phi_v2_20261118.md)
- [人工标注说明（60 条）](docs/human_labeling_guide.md)
- [人工标注结果与决定：转向 RL 训练](docs/human_audit_v1_results_20261118.md)
- [RL 试点方案（基于 CrossAgent MTRL / verl-agent）](docs/rl_pilot_plan_20261118.md)
- [RL 试点实验安排：对照组、规模依据、启动前修正的问题](docs/rl_pilot_experiments_20261119.md)
- [RL 试点结果：第一轮无差异（策略几乎未更新）；第二轮 grow 显著提升，ours 留出任务显著变差](docs/rl_pilot_results_20261120.md)
- [第三轮结果：v3 与 GROW 无可分辨差异；同配置 GROW 重跑留出低 23.5 个点，第二轮结论主要来自波动](docs/rl_round3_results_20261122.md)
- [第四轮设计：难任务为主，测"全失败组里的过程信用"；价值改为任务内提升量 + 按结果方差加权的族级迁移（lift）](docs/rl_round4_design_20261122.md)
- [任务图谱：811 个任务上的提升空间（合成 63%）、零梯度组（29%）、失败阶段、中间状态的预测力（AUC 0.56–0.71）](docs/task_atlas_20261122.md)
- [提示检查：初始模型带自动生成的特权提示后，40 个低成功率合成/熔炼任务 +15.0 个点（熔炼 +23.1），5/8 个全失败任务变成有成有败](docs/hint_check_20261122.md)
- [特权提示专家迭代第一轮（v1）：155 个任务逐局配对 +7.3 个点 [+4.1, +10.6]，熔炼 +19.3、合成 2x2 +10.0，无类别退步](docs/rft_v1_results_20261123.md)
- [在 v1 上做大规模强化学习（r5，150 次迭代）：比 GROW 高 +9.8 个点 [+6.6, +13.1]，基准总分估计 0.628 → 0.732；craft3x3 比 v1 高 +10.6，熔炼比 v1 低 −8.6](docs/rl5_results_20261124.md)
- [配置核对与闭环实验方案：除训练/评测任务重叠外配置无须改动；RL 中 32% 的组零梯度；方法 = 能力调度 + 循环内特权提示 + 反事实信用转移；三组 RL 闭环](docs/closed_loop_plan_20261124.md)
- [迁移与恢复说明（2026-11-24）：当前进度（阶段 0 完成，下一步阶段 1）、必须带走的检查点、环境重建、恢复顺序、清理记录](docs/migration_20261124.md)
- [Φ 标注与动机统计 v1](docs/phi_motivation_v1_20261117.md)
