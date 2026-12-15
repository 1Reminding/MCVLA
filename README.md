# MCVLA · Minecraft 开放世界 VLA 研究归档

本仓库保留实验开发历史、实际运行的工作树、过程文档与可用于复核的结果。服务器迁移时先读 [恢复指南](docs/migration/README.md)。下载完整项目后再补充基座模型、训练帧、引擎、环境及所需检查点。

## 已完成的扩展评测

| 评测 | 正式局数 | 比较 | 成功率 | 差值（百分点） |
|---|---:|---|---:|---:|
| [MCU All zero](outputs/eval/ec_phase2_all/extensions/ecL/table.md) | 14,364 | EC150 对 RL150 | 70.38% 对 65.15% | +5.23 |
| [MCU All hard](outputs/eval/ec_robust_20261213/hard/table.md) | 14,364 | EC150 对 RL150 | 35.63% 对 32.63% | +3.00 |
| [MCU Mini](outputs/eval/ec_mcu_mini_20261213/mini/table.md) | 900 | ec1、ecL 对 GROW | 91.33%、83.67% 对 71.67% | +19.67、+12.00 |
| [MineDojo-300 首轮](outputs/eval/ec_minedojo300_20261214r1/minedojo300/table.md) | 2,700 | ec1、ecL 对 GROW | 38.89%、39.11% 对 33.11% | +5.78、+6.00 |

差值按未舍入的成功率计算。All 两档均比较相同交互预算下的两次训练均值。Hard 取六个模型共同有效的 2,391 局，按任务记录算成功率，再对采集、GUI、战斗等权平均。EC 的优势主要来自 GUI，任务重采样得到的总分差 95% 区间为 [+1.14, +4.85] 个百分点，未涵盖重新训练的波动。

Mini 是 All 的任务子集，每项另测 10 局。MineDojo-300 每项 3 局，战斗和采集分别占 200 项和 100 项。首轮增益集中在战斗。两项三模型评测只能直接比较所列检查点。ec1 与 ecL 的训练序列和更新次数都不同，无法单独判断延长训练的效果。

[Hard 和 Mini 的分组与预算曲线](outputs/analysis/ec_eval_review_20261214T1431Z/README.md) · [MineDojo-300 首轮终局复核](outputs/analysis/ec_minedojo_final_20261215T0323Z/README.md) · [跨基准 CSV](outputs/analysis/ec_minedojo_final_20261215T0323Z/cross_benchmark.csv) · [评测配置与验收](docs/ec_mcu_queue_20261213.md)

## 不用 GPU 复核主表

在仓库根目录运行 `python3 tools/verify_openha_all.py`，只依赖 Python 标准库。脚本对齐六个模型的 14,364 条终局记录，按共同有效局复算三组宏平均。RL150 为 65.1481%，EC150 为 70.3765%，差值 +5.2284 个百分点。[查看原报告](outputs/eval/ec_phase2_all/extensions/ecL/table.md)

在仓库根目录运行 `python3 tools/verify_extended_evals.py`，可从 17,964 条正式终局记录复算 Hard、Mini 和 MineDojo-300 首轮。脚本只用 Python 标准库，核对任务、种子、完成凭据、共享无效局及恢复前后的记录，无需展开压缩日志。[复核脚本](tools/verify_extended_evals.py)

## 研究与实验入口

- [研究背景及早期实验索引](README.server.md) 中的同步说明对应旧服务器。
- [Codex 执行日志](docs/codex_log.md) · [EC 方案](docs/codex_runbook_ec.md) · [第二阶段](docs/codex_runbook_ec_phase2.md) · [后续实验审核](docs/ec_remaining_plan_review_20261210.md)
- Claude 过程记录 [12 月 7 日](docs/claude_notes_20261207.md) · [12 月 8 日](docs/claude_notes_20261208.md) · [12 月 10 日](docs/claude_notes_20261210.md) · [清理说明](docs/claude_notes_20261211_cleanup.md)
- [评测口径](docs/paper_metrics_20261205.md) · [训练集审计](docs/ec_training_data_audit_20261205.md) · [鲁棒性评测启动](docs/ec_robust_launch_20261213.md)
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
