# MCVLA · Minecraft 开放世界 VLA 研究归档

本仓库保留实验开发历史、实际运行的工作树、过程文档与可用于复核的结果。服务器迁移时先读 [恢复指南](docs/migration/README.md)。下载完整项目后再补充基座模型、训练帧、引擎、环境及所需检查点。

## 不用 GPU 复核主表

在仓库根目录运行 `python3 tools/verify_openha_all.py`，只依赖 Python 标准库。脚本对齐六个模型的 14,364 条终局记录，按共同有效局复算三组宏平均。RL150 为 65.1481%，EC150 为 70.3765%，差值 +5.2284 个百分点。[查看原报告](outputs/eval/ec_phase2_all/extensions/ecL/table.md)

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
| [outputs](outputs/) | 逐局结果、过程记录、统计分析、图表和清单 |
| [tools](tools/) | 迁移、复核和旧工作流的工具 |

历史方案可能已被后续实验证据修正。进度快照不能视为最终结果。归档中的旧路径仅反映实验时的环境。第三方代码遵循各自的原始许可。

hard 仅收录[已完成的四个模型批次](outputs/eval/ec_robust_20261213/archived_models.json)，完整对照仍待更新。大日志、SFT 索引与轨迹用 `.zst` 保存。[恢复工具](tools/restore_snapshot.py) 可在原路径展开数据，并从固定版本补齐第三方源码。
