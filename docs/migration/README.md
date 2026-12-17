# MCVLA 换机恢复与实验复核

初始公开归档以 2026-12-13 18:50:28 至 18:51:00 UTC 采集的工作树与结果为主，另于 2026-12-13T19:09:51+00:00 补入新代码、迁移清单、[Mini 基准核对](../../outputs/analysis/ec_benchmark_audit_20261213/README.md)。这里的“归档”指这个 Git 版本。其他服务器及 Hugging Face 的迁移计划仍以各自的验收结果为准。

2026 年 12 月 14 日补齐 Hard 六模型、MCU Mini 三模型与 MineDojo-300 首轮三模型，包含报告、任务与逐局记录、请求日志、评测脚本及恢复凭据。本文日期按洛杉矶时间，实验目录保留原有 UTC 编号。

2026 年 12 月 16 日更新。新增 5,994 局正式记录，含 MineDojo-300 的 2,700 局、MCU Mini 的 900 局与 e4L 的 All zero 2,394 局。补测沿用原有检查点，没有新增训练。首轮报告保留当时的模型范围，最终结论以[全模型报告](../../outputs/analysis/ec_evidence_20261217/README.md)及[终局复核](../../outputs/analysis/ec_evidence_20261217/final/README.md)为准。

## 先复核已经完成的实验

在 Linux 上使用支持 SHA-256 仓库的 Git（本次使用 2.43）和 Python 3.10+。运行下列命令不需要模型、GPU、Minecraft 或原服务器目录。校验命令应在仓库根目录执行。

```bash
git clone https://github.com/1Reminding/MCVLA.git
cd MCVLA
git rev-parse HEAD
sha256sum --quiet -c docs/migration/SHA256SUMS
python3 tools/verify_openha_all.py
python3 tools/verify_extended_evals.py
python3 tools/verify_final_evals.py
```

[逐局复核脚本](../../tools/verify_openha_all.py) 读取 6 个模型各 8 个工作进程的终局记录。每个模型有 798 条任务记录、2,394 局。对齐任务与种子，按 6 个模型的共同无效掩码排除 1 局，先算每条任务记录的成功率，再按采集、GUI、战斗三组等权计算宏平均。脚本同时和 [六模型原始报告](../../outputs/eval/ec_phase2_all/extensions/ecL/analysis.json) 比对。

| 同协议对照 | 两次训练均值 |
| --- | ---: |
| RL150（e4、e4b） | 65.1481% |
| EC150（ec0、ec1） | 70.3765% |

差值为 +5.2284 个百分点。这里复核的是已保存的终局记录，没有重训或重新运行模拟器。比较边界和不确定性见 [两次训练的分析](../../outputs/analysis/ec_progress_20261209T1223Z/report.md)。

| 想查的内容 | 入口 |
| --- | --- |
| 研究路线、历史负结果、脚本运行记录 | [开发记录](../codex_log.md)、[旧版索引](../../README.server.md)、[后续实验计划](../next_experiments_20261130.md) |
| EC 各阶段与数据构造 | [第一阶段](../ec_phase1_analysis_20261205.md)、[第二阶段复核](../codex_ec_phase2_review_20261205.md)、[训练数据审计](../ec_training_data_audit_20261205.md) |
| 两次序列及延长训练 | [All 六模型表](../../outputs/eval/ec_phase2_all/extensions/ecL/table.md)、[延长训练与优化器消融](../../outputs/rl_runs/_launch/ec_remaining_20261210/final/report.md)、[eor 配对差值](../../outputs/analysis/eor_final_20261213T060816Z/paired_differences.csv) |
| 评测协议 | [任务清单](../../configs/ec_openha_all_manifest.json)、[统计口径](../paper_metrics_20261205.md)、[扩展评测协议](../ec_robust_launch_20261213.md) |
| MCU All hard | [试跑](../../outputs/eval/ec_robust_20261213/pilot/table.md) · [正式六模型状态](../../outputs/eval/ec_robust_20261213/archived_models.json) · [主表](../../outputs/eval/ec_robust_20261213/hard/table.md) |
| MCU Mini 首轮 | [三模型主表](../../outputs/eval/ec_mcu_mini_20261213/mini/table.md) · [Hard 与 Mini 复核](../../outputs/analysis/ec_eval_review_20261214T1431Z/README.md) |
| MineDojo-300 首轮 | [协议](../ec_mcu_queue_20261213.md) · [三模型主表](../../outputs/eval/ec_minedojo300_20261214r1/minedojo300/table.md) · [逐任务对比与曲线](../../outputs/analysis/ec_minedojo_final_20261215T0323Z/README.md) |
| MCU Mini 六模型 | [完整表](../../outputs/eval/ec_mcu_mini_extra_20261215/mini/table.md) · [逐任务数据](../../outputs/analysis/ec_evidence_20261217/mini_six/tasks.csv) · [预检与恢复](../ec_paper_followup_8gpu_20261216.md) |
| MineDojo-300 六模型 | [完整表](../../outputs/eval/ec_minedojo300_extra_20261215r1/minedojo300/table.md) · [独立复核](../../outputs/analysis/ec_minedojo_six_20261215T1101Z/README.md) · [预算数据](../../outputs/analysis/ec_minedojo_budget_20261215/) |
| All 延长对照 | [四模型比较](../../outputs/eval/ec_phase2_all/extensions/e4L/table.md) · [四模型和七模型并列](../../outputs/analysis/ec_evidence_20261217/final/all_scores.csv) |
| 消融与训练统计 | [任务族分解](../../outputs/analysis/ec_evidence_20261217/controls_by_family.csv) · [留出分析](../../outputs/analysis/ec_evidence_20261217/controls_heldout.csv) · [训练样本统计](../../outputs/analysis/ec_evidence_20261217/final/supervision.csv) |

[最终复核工具](../../tools/verify_final_evals.py)读取未压缩的终局记录和任务计划，重算开发集 137 项、训练评测 138 项以及四套正式评测。它检查各模型任务与种子、共同排除项、两序列均值和增益，并与 [scores.csv](../../outputs/analysis/ec_evidence_20261217/scores.csv) 和 [primary.csv](../../outputs/analysis/ec_evidence_20261217/primary.csv) 逐项比对。工具只复算点估计。重采样、行为分析和绘图所需的依赖见相应研究脚本。

[扩展评测复核脚本](../../tools/verify_extended_evals.py)直接校对 3 份试次清单和 96 个 worker 的终局文件、初始化摘要及完成标记。Hard 从每个模型的 2,394 局中剔除共同无效的 3 个试次，按记录和类别两级平均，300 局试跑单列。Mini 每模型 30 项各 10 局。MineDojo-300 每模型 300 项各 3 局。后两项按任务等权，三模型都没有无效局。脚本复算成功率，区间和预算曲线的计算见各报告所列分析脚本。

**MineDojo-300 只计合并后的终局表。** 原目录 [ec_minedojo300_20261213](../../outputs/eval/ec_minedojo300_20261213/) 的失败标记记录共享盘中断。恢复目录中的 [recovery.json](../../outputs/eval/ec_minedojo300_20261214r1/recovery.json) 记录保留与重跑范围。GROW 已保留的 496 局和恢复执行的 404 局合计 900 局，40 个未完整提交的试次包含在后者中。脚本逐 worker 核对合并文件，防止重复计分。ec1 和 ecL 各 900 局。请勿重启历史控制器或沿用旧 PID。

## 如何合并补测记录

- **Mini 与 MineDojo-300。** 各自先跑 GROW、ec1、ecL，再补 e4、e4b、ec0。两份补测计划相对原计划只改了模型列表。正式总数分别为 1,800 局和 5,400 局。MineDojo 只取 [r1](../../outputs/eval/ec_minedojo300_extra_20261215r1/complete.json) 的新增模型，启动失败目录没有正式终局。Mini 交接中断前 e4、e4b 各 300 局已完成，[恢复记录](../../outputs/eval/ec_mcu_mini_extra_20261215/resume.json)只新增 ec0 的 300 局。旧失败标记、预检及交接文件用于审计，详见[最后的总控回执](../../outputs/eval/ec_paper_resume_20261217/complete.json)。
- **All zero。** 七模型共 16,758 条终局，GROW 有一个无效位置，故主表每模型用 2,393 个共同有效位置。序列 0 的 e4、ec0、e4L、ecL 均无无效位置，延长对照每模型用满 2,394 个位置。两表使用相同原始行，不能相加。ecL 在两表分别为 70.06% 和 70.10%。
- **画面材料。** [精选图册与逐帧索引](../ec_mc_visual_materials_20261215.md)已按文件归档。复核精选集可在 `outputs/analysis/ec_mc_materials_20261215/MC_frames` 运行 `sha256sum --quiet -c SHA256SUMS`。两份原机 ZIP、完整观测序列和排版临时目录留在服务器。复核评测分数无需这些材料。

## 还原较大的记录

大部分报告、代码、参数和逐局结果可直接打开。日志、SFT 索引、逐请求记录、早期轨迹等压缩为同目录的 `.zst` 文件。每个 `*_frames` 目录的 `metadata-*.tar.zst` 包含该实验按原相对路径保存的 `meta.json`。完整训练截图另存，论文精选图册单独保留。机器需提供系统 libzstd（Ubuntu 软件包 `libzstd1`）。建议在新克隆中操作，展开时建议额外预留至少 50 GB。

```bash
# 仅读取和校验，保持压缩状态
python3 tools/restore_snapshot.py
# 需要分析完整轨迹或复用原脚本时，再写回原路径
python3 tools/restore_snapshot.py --records
```

[清单](compressed.json) 每行依次记录原路径、展开字节数、展开 SHA-256、压缩字节数，元数据包另带成员数。共 2,738 个压缩文件，含 2,691 份独立记录和 47 个分组包，可还原 43,758 份逐局元数据。工具不覆盖内容不同的已有文件，完整性校验以公开副本为准。历史脚本中的旧哈希可能指向原始私有日志。

## 补齐源码与运行环境

项目代码按实际工作树收录，含当时未提交的源码和配置。GitHub 的初始化提交和许可证已保留。原 70 个提交从 SHA-1 转为 SHA-256 后与初始分支合并，个人提交邮箱使用 GitHub noreply 地址。[编号对照](commits.tsv) 可用旧 SHA-1 查新提交。原始工作树 README 见 [README.server.md](../../README.server.md)。根目录原名为 `--help` 的测试结果收在 [command_line_test_results.json](command_line_test_results.json)。

[依赖清单](dependencies.json) 固定了 GROW、OpenHA、SAM2 的源地址、版本和项目修改。OpenHA、MTRL 的运行源码、任务配置、许可证和 9 处工作树修改已按路径纳入。其余上游文件可通过以下任一方式补齐。工具从固定提交提取文件，保留本项目的修改，遇到冲突会停止。无需再应用 [OpenHA 补丁](OpenHA.patch)。

```bash
# 联网，从上游拉取指定版本
python3 tools/restore_snapshot.py --dependencies

# 或者使用从旧服务器单独带走的离线包目录
python3 tools/restore_snapshot.py --dependencies --bundles /path/to/private-migration-20261214
```

离线目录里应有 `GROW.bundle`、`OpenHA.bundle` 和 `SAM2.bundle`。另存的 `MCVLA.bundle` 保留迁移前的 SHA-1 Git 历史，只覆盖当时已提交的内容。完整公开归档可通过另存的 `MCVLA-github.bundle` 克隆。第三方代码分别遵循 [OpenHA 许可](../../third_party/GROW/third_party/OpenHA/LICENSE)、[MTRL 许可](../../third_party/GROW/third_party/OpenHA/CrossAgent/MTRL/LICENSE) 和各自上游的条款。

MineDojo-300 另用 [TencentARC/Player-1 固定版本](https://github.com/TencentARC/Player-1/tree/be3ee399bb351d5a1b05ed8ad6af1dd727f57ff9)。[来源清单](../../outputs/eval/ec_minedojo300_20261213/preparation/source_hashes.json)列出的 40 个文件已按原路径放在 [runtime/ec_minedojo300/upstream](../../runtime/ec_minedojo300/upstream/)，附[上游许可证](../../runtime/ec_minedojo300/upstream/LICENSE)。Mini 使用的 [STRL 任务表](../../third_party/GROW/third_party/OpenHA/CrossAgent/STRL/data_processor/utils/task_list.json)一并收录。独立适配的 MineStudio 引擎 `runtime/ec_minedojo300/minecraft/engine/build/libs/mcprec-6.13.jar` 需另行迁移或参考[上游构建脚本](../../runtime/ec_minedojo300/upstream/scripts/evaluation/build_minecraft_engine.sh)在独立运行副本重建。原引擎的 SHA-256 见[验收清单](../../outputs/eval/ec_minedojo300_20261213/preparation/acceptance.json)。离线分数复核不用此文件。

真正重跑时还需要以下资产和设置。

1. 对照 [清理后的迁移清单](../hf_upload_manifest_20261213.md)、[模型路径](../../outputs/analysis/hf_postcleanup_20261213/checkpoint_roots.tsv) 和 [基座版本](../../outputs/analysis/migration_review_20261211/base_models_lock.json) 恢复模型及必要的分词器、处理器文件。归档中的模型配置和索引本身不能加载权重。需要断点续训时核对完整优化器和 RNG 状态。
2. 对照 [SFT 引用统计](../../outputs/analysis/hf_postcleanup_20261213/sft_frame_coverage.json) 恢复原图。已有清单列出 1,263,872 个不同图像路径。索引及逐局动作不能代替图片。保留 `ec0_frames`、`ec1_frames`、`ecL_frames`、`e4b_frames` 和历史对照依赖的其他目录。单独迁移的模型与图像只补缺失文件，避免覆盖归档里的代码和日志。
3. 按 [环境版本](../../outputs/analysis/migration_review_20261211/environment_packages.json)、[外部依赖](../../outputs/analysis/migration_review_20261211/external_dependencies.json) 和 [旧链接](../../outputs/analysis/hf_postcleanup_20261213/project_links.json) 重建 V2A 环境、Java 8、MineStudio 引擎、Xvfb 和渲染库。包版本清单只能辅助重建。复核 [env.sh](../../scripts/env.sh)、[RL 叠加环境](../../scripts/setup_rl_env.sh)、绘图解释器和各入口的绝对路径。可为旧前缀建立路径映射，或在新的运行副本统一修改。
4. 先验证依赖导入、模型加载和少量固定任务。原队列、失败现场、状态文件与清理脚本均为历史记录。新实验使用新目录和新的运行标识，保留旧结果用于对照。

## 收录边界

公开副本保留原目录和研究过程文档，包含 Codex 日志、Claude 笔记、标签审计、图表、训练与评测元数据、失败尝试和关键运行日志。API 凭据、原始私人聊天及 SQLite、完整环境与缓存、模型与训练状态、批量帧图像、重复运行时日志、旧整包和原始探针的重复记录未纳入。保留了供标签审计使用的示例图片。部分运行记录已移除进程参数或节点标识，见 [改动路径](redacted_paths.txt)。历史代码和说明仍含原机器路径及旧网关配置。运行时按实际环境重新设置，不要使用旧版同步目标。

[SHA256SUMS](SHA256SUMS) 覆盖本次归档的所有受 Git 跟踪文件，校验文件自身除外。较早的服务器清单描述原文件和其他迁移计划，可能包含此处未打包的资产。
