# HF 迁移清单复核与实验回顾（2026-12-11，洛杉矶时间）

审查对象：docs/hf_backup_manifest_20261210.md 和用户转述的 Claude 建议。权威工作区为 /mnt/liyang/xingqinghua/MCVLA，实际解析到 /mnt/chenhanting/liyang/xingqinghua/MCVLA。

**结论：HF 适合作为本项目的迁移目的地，保留项目相对目录的方案合理；原清单不能直接当作上传白名单或删除清单。** 需要更新活动任务保护范围、容量、恢复步骤和环境依赖，并区分“后续计划不用”与“以后无法补做”。

本次是审查和盘点：没有上传、创建远端仓库、删除资产、启动新训练、停止进程或修改冻结实现。只增加独立盘点脚本、审查文档和 outputs/analysis/migration_review_20261211/ 下的凭据。

## 1. 当前状态和核验范围

- 盘点截面：2026-12-11 18:50 PST / 2026-12-12 02:50 UTC。文件名中的既有日期保持原样。
- ecL 已完成 250 次累计更新、最终 SFT、开发集和正常难度 All；不是还在 ecLs7。
- 当前控制器处于 train_eor；复核时 eor 已完成第 52 次更新，仍在推进。当前队列不包含其他基准和频率消融。
- 遵照本次要求，ecL 的新权重和新帧仍列为“后补”，eor 的活动产物也后补；“后补”不等于允许清理。
- 冻结输入共校验 1,628 个，SHA256 全部匹配；控制器仍存活。见 [活动队列校验](../outputs/analysis/migration_review_20261211/active_queue_verification.json)。
- 50 个 HF 权重目录的分片索引、配置/tokenizer/processor、safetensors 文件头和文件长度均通过结构检查。**没有读取全部权重计算 SHA256，也没有占用 GPU 加载模型**；不能把结构检查当成完整备份验收。
- 没有全量遍历百万级帧目录；主线帧和环境体积仍是旧清单估算。精确上传字节数应在分包时记账。

## 2. 实验回顾：每组在回答什么

差值 pp 表示百分点。开发集“按类别比例加权”、开发集任务平均、官方 All“三类宏平均”是不同指标，不能混用。早期实验也没有后来 EC 的完整初态配对协议。

| 实验/阶段 | 验证问题 | 已有结果与可支持的解释 |
|---|---|---|
| Φ v1/v2/v3、模型评审和 human_audit_v1 | 人工里程碑是否能提供可信过程信号 | 60 条人工抽查中 58 条有明确标签；Φ v2 与人工一致率约 28%，但样本刻意偏向争议项，不能当全分布准确率。发现并修复幽灵预览等问题，随后转向用实际 RL 效果检验。 |
| pilot_grow / phiseg03 / pbrs1，弱更新试点 | 结果优势加过程奖励能否优于 GROW；普通势函数塑形作为消融 | 训练总体差约 +0.3 / +0.1 pp，留出 phiseg03 与 GROW 持平；更新量太小，不能据此否定所有过程奖励。gigpo 等未完成组不能写成完整结论。 |
| r2_grow / r2_phiseg03；r3_grow2 / msv / msvnogate / msvmc | 增大更新量后过程信用是否有效，以及门控/强度的作用 | v3 留出比较均未显示可分辨优势；相同 GROW 配方的两次留出结果相差 23.5 pp。另发现在线 GUI 整数键解析 bug：craft/smelt 的设计信号实际上没有被完整测到。不能只归因为“方法没用”。 |
| r4probe / atlas / 失败诊断 | 全任务池的提升空间、零梯度组和里程碑信息量 | 从 811 任务池抽样 155 个任务、1,240 局；约 63% 的估计提升空间在合成、19% 在挖掘；约 29% 的组无组内比较梯度；中间信号 AUC 约 0.56–0.71。63% 不是合成成功率，也不是测完了 811 个任务。 |
| hinton / hintoff | 初始模型能否利用特权提示 | 特选的 40 个低成功率合成/熔炼任务上，28%→43%，+15.0 pp [8.1,21.9]；只验证这个子集的即时提示收益。 |
| rft1_v1（v1） | 把带提示的成功轨迹蒸馏为不带提示的策略是否有效 | 原 155 任务评测 +7.3 pp [4.1,10.6]；后来发现训练/测试任务重叠。保留历史结果，不能放进干净泛化主表。 |
| rl5_v1：r50 / r5 | 提示蒸馏后继续普通 RL 是否提高性能，以及 50/150 次更新差异 | r5 对 GROW 在旧评测上 +9.8 pp [6.6,13.1]；对 v1 的 craft3x3 +10.6、smelt −8.6。50→150 次的类别加权估计 70.8%→73.2%；同样继承旧任务重叠问题。 |
| v1c / rftc | 去掉测试泄漏后提示蒸馏还剩多少收益；无提示成功轨迹作为对照 | v1c 未见任务平均 +3.1 pp [0.2,6.1]，**类别加权为 +2.2 pp**。支持收益变小，不能把 +3.1 直接与后续加权主表比较。rftc 是独立对照，不能因旧路线停止就说其权重完全无用。 |
| c0g / c2g / c2gb（评测别名 c2b）；c0gb | 调度、循环内提示、prompt swap、Δ 加权组合是否超过普通 RL | 未见加权：c0g 68.68%、c2g 70.02%、c2gb 68.23%。c2g−c0g +1.34 pp；两次 full 的平均对同一个 c0g 约 +0.44 pp。c0gb 按授权停在 51/150，不能称为两对完整基线复验。没有确立组合模块的稳定总体收益。 |
| memprobe_a / memprobe_b（ma / mb） | 加动作和图像历史能否解决不稳定性；ma 同时测试终点一次 RFT | mb−ma 未见加权 −0.059 pp [−2.778,2.684]，未达到预设门槛；ma−c0g +1.65 pp [−1.40,4.87]。结论限于这套历史格式和离线成功数据，不能证明所有记忆方法无效。 |
| e4；ec0 | 每轨迹归一化目标与周期巩固是否改善同交互预算 RL | e4 与旧 c0g 的加权分数接近，但初态协议不同，不能视为严格单因素消融。新协议内 ec0−e4 未见加权 +7.49 pp [4.55,10.52]。 |
| e4b；ec1 | EC 优势是否能在第二条训练序列复现 | ec1−e4b 未见加权 +7.61 pp [4.53,10.74]；两次开发集均值差 +7.55 pp [5.08,10.09]。官方 All 两次均值：EC 70.38%、RL 65.15%，差 +5.23 pp [3.24,7.26]。 |
| e4bF（评测别名 ebf） | 周期 EC 是否优于只在 RL 终点巩固一次 | 开发集 e4bF−e4b +4.33 pp；ec1−e4bF +3.28 pp [0.79,5.70]。支持当前完整周期流程更好；不是证明周期巩固“必要”，也未单独分离巩固次数、数据分布等因素。 |
| e4c = e4L/step_172；e4L/step_250 | 收益是否只是额外计算；普通 RL 延长能否追上 | ec0−e4c +6.88 pp [3.70,10.09]；ec0−e4L +6.50 pp [3.51,9.52]。e4c 207.95 GPU h 对 ec0 207.20，是完整更新向上取整，约多 0.36%；e4L 296.30 GPU h，约多 43%。e4L−e4 最终 ASR +0.99 pp [−1.79,3.75]，仍有早期成功效率收益，不能证明已达不可突破的平台。 |
| ecL（已完成，本次不传新 CKP） | EC 延长 100 次更新后是否继续改善，并与 e4L 比较 | 开发集未见加权 78.25%；ecL−ec0 +2.02 pp [−0.68,4.79]，ecL−e4L +8.52 pp [5.28,11.89]。增益差中差 +1.03 pp [−2.67,4.81]。All 宏平均 70.06%，对 ec0 +1.12 pp [−2.03,4.07]。延长的边际收益尚不显著，不能写成已证明 EC 比 RL 更能随训练扩展。 |
| eor（正在训练） | 不做 SFT、只按边界重置 Adam 能解释多少 EC 收益 | 当前尚无最终结果。需要保留所有活动状态、重置凭据和错误账本。 |
| Mini / MineStudio Bench / hard；每 50 次巩固 | 外部/扰动评测与频率消融 | 不在当前 ecL→eor 队列的已完成结果中；不能按计划文件写成已完成。 |

主线 CI 为固定已训练模型后的任务整群 bootstrap，不充分覆盖训练随机性总体。All 的开发集外子集，两次均值差 +3.17 pp [−0.40,7.85]；不能宣称已独立证明外部分布泛化。

主要证据：
- 早期：[试点](rl_pilot_results_20261120.md)、[round3](rl_round3_results_20261122.md)、[atlas](task_atlas_20261122.md)、[提示检查](hint_check_20261122.md)、[v1](rft_v1_results_20261123.md)、[r5](rl5_results_20261124.md)、[干净划分](closed_loop_plan_20261124.md)。
- 旧模块与记忆：outputs/rl_runs/clean_results.json；outputs/rl_runs/_launch/memprobe_audit/analyze_mb_vs_ma.json；docs/codex_log.md 中 c0gb 停止记录。
- 主线：[两序列开发集](../outputs/analysis/ec_progress_20261209T0200Z/paired_development_comparisons.csv)、[All](../outputs/analysis/ec_progress_20261209T1223Z/All_macro_comparisons.csv)、[续训审核](ec_remaining_plan_review_20261210.md)。
- 最新：[ecL 完整开发集报告](../outputs/rl_runs/_launch/ec_remaining_20261210/ecL/report.md)、[All 新比较](../outputs/analysis/ecL_eor_progress_20261212T024214Z/All_macro_comparisons.json)。

## 3. 当前应保留并上传的模型

以下路径均相对 MCVLA/。上传每个**完整目录**，包括四个 safetensors 分片、索引、config、tokenizer、processor、chat template、generation config，以及 SFT 参数/报告。不要只传 safetensors。

| 级别 | 模型 | 路径 | 用途 |
|---|---|---|---|
| 必需 | ec0 | outputs/sft/ec0_s6/ | 序列 0 最终 EC；后续基准、ecL 起点 |
| 必需 | ec1 | outputs/sft/ec1_s6/ | 序列 1 最终 EC；双次主表 |
| 必需 | e4 | outputs/rl_runs/e4/hf/step_150/ | 序列 0 普通 RL |
| 必需 | e4b | outputs/rl_runs/e4b/hf/step_150/ | 序列 1 普通 RL |
| 必需 | e4bF | outputs/sft/e4bF/ | 终点一次巩固对照 |
| 必需 | e4c | outputs/rl_runs/e4L/hf/step_172/ | 等计算对照，注意没有独立 e4c 模型目录 |
| 必需 | e4L | outputs/rl_runs/e4L/hf/step_250/ | 延长普通 RL 对照 |
| 建议随首批上传 | c0g | outputs/rl_runs/c0g/hf/step_150/ | 旧普通 RL、记忆探针起点 |
| 建议随首批上传 | ma | outputs/sft/memprobe_a/ | 一次 RFT 对照与方法演化证据 |
| 建议保留历史终点 | c2g / c2gb | outputs/rl_runs/c2g/hf/step_150/；outputs/rl_runs/c2gb/hf/step_150/ | 模块组合的两次训练；便于后续统一协议重测 |
| 建议保留历史终点 | v1c / rftc | outputs/sft/v1c/；outputs/sft/rftc/ | 干净提示/无提示对照 |
| 建议保留历史终点 | mb | outputs/sft/memprobe_b/ | ma 的负结果配对模型，不能用 ma 代替 |

实测：每个完整模型约 16.599 GB = 15.459 GiB。
- **最低主线集合 7 个：116.193 GB / 108.213 GiB。**
- **实用首批 9 个（加 c0g、ma）：149.391 GB。**
- **保留全部上述历史终点共 14 个：232.386 GB。** 资源允许时建议采用这档，额外 5 个模型只比 9 个方案多约 83 GB，可避免日后为了重测重训。
- ecL 的 8 个新 HF 目录（4 个 RL 段末、4 个 SFT）、eor 活动目录本次不传，不列入首批大小。
- CrossAgent 单列：本地没有版本凭据，不能用今天的 upstream HEAD 追认。若以后仍需这个精确基线，应备份现有完整权重并记录内容哈希；否则作为独立可选项，不把它当成已核实可重新下载的资产。

旧 v1/r5 终点、r50 和 EC 中间模型仍是不可直接重新下载的研究资产。它们没有当前剩余计划依赖，但删除会放弃新评测能力；详见第 7 节。

## 4. 模型以外的必需资产

| 内容 | 处理与理由 |
|---|---|
| src/、scripts/、configs/、docs/、tools/、README.md、.gitignore、.gitattributes | 按当前工作目录原样快照，包含未提交/未跟踪代码。不能只按 Git HEAD 重建。 |
| third_party/GROW/ 的实际源码与子模块 | 必须保留实际工作树及补丁；包含 OpenHA、CrossAgent/MTRL、任务配置、配方、prompts、动作映射等资源。GROW 代码修订 f7101ceebef7bf9949368bfb23f40e0db0bd825b，OpenHA 2127a3448831aad52dadc19f70c7d1b5d21a5fe0。 |
| 全部训练/评测/分析记录 | 保留 episodes.jsonl、train.log、.hydra 配置、训练 data/*.parquet、评测 JSON/YAML、统计 CSV/JSON、图表、审计输入/标签、错误排除与重试记录、配对计划、健康检查、GPU h 账本和 _launch/ 凭据。异常/失败尝试也保留记录。 |
| outputs/sft/*.jsonl 和 *.summary.json | 全部保留；还要保留每个 SFT 目录的 rft_args.json、sft_report.json 等小元数据，即使决定不传该目录的权重。清单不能把这些一起排除掉。 |
| ec0_frames、ec1_frames、e4b_frames | 若目标包括 EC/终点 SFT 复现，升为必需。完整保留图像和逐局元数据/动作，不只打包 jpg。旧估算约 22/27/27 GB，本轮没有全扫确认。 |
| memprobe_frames、rft1_frames、rftpx_frames | 若保留旧 SFT 的复现能力，则与相应 JSONL 配套带走。旧盘点逻辑字节约 9.56/7.74/2.17 GB。**rftpx_frames 被 rft_clean_plain4_data.jsonl 引用，不是纯 smoke。** |
| atlas_frames、hinton/hintoff_frames | 小型历史可视化/诊断证据，建议保留；是否丢弃不影响主线已完成数值分析。 |
| ecL_frames、ecL SFT 数据与队列日志 | 活动队列保护；新帧和模型后补，已有小型结果可按快照截点备份。ecL 的 SFT JSONL 同时引用 ec0_frames 和 ecL_frames。 |
| Git 历史与聊天备份 | 分别审查后封装。HF 文件上传默认忽略 .git，不能假设会一起带走；Git bundle 也不包含未提交工作树。chat_backups/ 含会话与 SQLite，不能与代码采用同一无条件上传规则。旧 results_20261124.tgz 先查内容/去重，再决定归档。 |

当前普通代码/结果候选清单：16,935 个文件，17.089 GB；含活动队列已产生的数据，不含单独打包的环境、帧、模型、聊天和 Git 历史。上传时应重新记录截点和变化文件。

**本地原目录大小与实际传输大小不同：** 旧帧盘点有 allocated bytes 和 logical bytes；本轮模型采用文件逻辑字节，不把 GB/GiB/TB 混在一起。

## 5. 环境和外部依赖：原清单有遗漏

仅下载两个 HF 仓库不能直接运行。至少要恢复：

1. V2A/.storage/.conda/envs/v2a-openha：主 Python、torch、vLLM、MineStudio。
2. V2A/.storage/.conda/envs/v2a-jarvis：当前 JAVA_HOME 指向这里的 Java 8。若以后只保留 Java，需要单独验证，不能默认省掉整个依赖。
3. MCVLA/.venv-rl：基于 openha 的 system-site-packages 叠加环境，解释器软链接指向 V2A；其 editable verl 指向项目中的 CrossAgent/MTRL。
4. V2A/.storage/.cache/render、MCVLA/runtime/render、MCVLA/runtime/cuda_stub。
5. MCVLA/runtime/minestudio/engine 及必要静态资源。不要把活动 tmp/world/socket 目录当作环境快照。
6. **绘图解释器 V2A/.conda/envs/v2a-uitars-sft64/bin/python**：run_ec_pipeline.py 的 PLOT_PYTHON 被后续报告入口复用。原两环境清单漏了它。可完整备份，或在恢复副本中新建小绘图环境（当前 numpy 1.26.4、matplotlib 3.10.1）并重新绑定；本轮不修改冻结入口。
7. 恢复 V2A/.conda、V2A/.cache、assets/models/* 软链接，脚本可执行位，以及旧绝对路径前缀；不要只把 symlink 文件本身当成资产。

环境里还有指向旧 V2A 和 /workspace 路径的 editable 安装。主流程通过 PYTHONPATH 使用项目 GROW/OpenHA，但原始 Jarvis 外部基线的运行适配仍有待验收。不能保证“打包两个 conda 环境、放回路径就全部复现”。

已导出 [环境包版本](../outputs/analysis/migration_review_20261211/environment_packages.json)、[外部依赖](../outputs/analysis/migration_review_20261211/external_dependencies.json)、[软链接清单](../outputs/analysis/migration_review_20261211/symlinks.json)。包版本清单是恢复辅助，不是已验证的重建锁文件。旧清单约 25 GB 的环境估算未包括全部上述修正。

公开基座可以不重复上传：
- sys555/GROW @ b7d0a0b886b8fa3fee52efc3c202f230c6f4cc5c
- CraftJarvis/minecraft-openha-qwen2vl-7b-2509 @ e27c299fdc9b8e20a489633873c45dd8467c6063
- CraftJarvis/JarvisVLA-Qwen2-VL-7B @ 27e83fb89ddf9fe2a3340b9db0a85ba9c3b9c971

本次只读访问这三个精确 revision 的 HF API 均成功，均为未 gated、未 disabled 的公开模型；未下载全部 payload。版本锁和已有小文件哈希见 [base_models_lock.json](../outputs/analysis/migration_review_20261211/base_models_lock.json)。

## 6. HF 布局、容量、上传和恢复

保留“两私有仓库、同一项目相对路径”的方案：
- mcvla-workspace（dataset）：代码、结果、数据索引、分片帧 tar、环境包、恢复说明和版本锁。
- mcvla-ckpts（model）：选中的完整模型目录，仍使用 outputs/... 相对路径。
- 两仓库不能在相同路径放不同内容；尤其不要让第二个仓库的模型卡覆盖项目 README.md。仓库说明与项目文件应预先安排好位置。
- 两个仓库使用不同 staging 目录。当前安装 huggingface_hub 0.36.2 / hf_xet 1.7.0；这个版本的 upload-large-folder 会在本地目录写进度缓存，不能把同一 staging 目录轮流交给两个仓库。

**容量已发现实际约束：** 当前 token 对应 Reminding，whoami 返回 isPro=false，未列出组织成员关系。按 HF 当前标准，免费私有存储 100 GB，PRO 为 1 TB；最低 7 模型已经超过免费档。此处未查询账单/已用量，特殊配额仍需账号后台确认。拆成两个仓库不会增加账号配额。[HF 官方存储规则](https://huggingface.co/docs/hub/storage-limits)

粗略预算（帧/环境仍为估计）：
- 9 模型 + 主线帧 + 代码结果 + 环境：约 270–300 GB。
- 14 模型 + 历史 SFT 所需帧 + 环境：约 370 GB 起；绘图环境、CrossAgent、Git/聊天封装及其他可选项另计。
- 两份 FSDP 续训保险若也上传，额外约 99.54 GB；ecL/eor 新资产另批。
- 最终按打包后的逐文件 bytes 和远端配额验收，不把这些区间当成精确容量报价。

帧采用约 2–5 GB 的独立 tar 分片，按完整 episode 分包，tar 内保留 outputs/rl_runs/... 相对路径；保留成员表、字节数、SHA256、分片到原目录映射。已是 JPEG 的图像不需要为了压缩率消耗大量 CPU。HF 的每仓 <100k 文件是建议、每目录 10k 是限制；不能把所有限制都笼统说成“单仓文件数上限”。[HF 文件布局规则](https://huggingface.co/docs/hub/storage-limits)

上传前完成独立 staging；凭据留在原凭据目录，不放入 staging，不 source scripts/env.sh。不仅要避免覆盖 HF_HOME，还要确保 HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE 未开启。使用独立缓存和低并发，可按本机版本用 upload-large-folder --num-workers 2 断点续传；不启用会争抢 CPU/带宽的高性能模式。nice/ionice 不能保证共享文件系统完全无影响。[HF 上传指南](https://huggingface.co/docs/huggingface_hub/guides/upload)

服务器访问 HF 的小型元数据请求约 0.6 秒；**没有测试上传吞吐**。举例，300 GB 在持续 100 MB/s 下仅数据传输约 50 分钟，在 10 MB/s 下约 8.3 小时，另加打包、哈希和提交时间；这不是本机测速结果。

恢复不是“一条 hf download 就完成”。下载模板如下，变量应填入实际仓库、备份提交 SHA 和恢复目录；这些仓库尚未创建：

    hf download "$MCVLA_BACKUP_NAMESPACE/mcvla-workspace" --repo-type dataset --revision "$MCVLA_WORKSPACE_REVISION" --local-dir "$MCVLA_RESTORE_ROOT"
    hf download "$MCVLA_BACKUP_NAMESPACE/mcvla-ckpts" --repo-type model --revision "$MCVLA_CKPTS_REVISION" --local-dir "$MCVLA_RESTORE_ROOT"

之后还要校验 SHA256、按成员表解 tar、恢复 V2A 环境/软链接/执行权限、下载固定基座、处理绝对路径。确认 tokenizer/模型加载、Xvfb/Java/MineStudio 和少量固定任务 smoke 通过，才算恢复完成。不要在新服务器直接重播旧活动控制器；保留原队列记录，后续工作使用新的启动凭据。

## 7. 清理清单的正确边界

**本轮没有删除授权或删除动作；下面只有候选。** 清理前需要远端完整清单、哈希校验、至少一次独立下载/恢复验收，以及最后一次活动依赖复核。

当前实测：
- HF 权重 50 个目录，共 829.954 GB；
- 训练状态 84 个实体目录，共 4,147.342 GB；另有一个 symlink 未重复计量；
- 全量权重/训练状态合计约 4.98 TB（十进制），随 eor 继续增长；
- 完整 FSDP 约 49.768 GB / 46.35 GiB，**不是每个目录都一样**：rl5_v1/global_step_100 只剩模型分片，约 16.602 GB。

建议分三层：

| 分类 | 当前清单 | 决策边界 |
|---|---|---|
| 必须保护 | 当前 ecL/eor 队列全部目录、ecL_frames、ec0_frames、ecL 的 SFT/数据、7 个主线模型、活动 _launch/、环境、GROW 基座 | 不能只保护 ecLs7；所有必要输入与新产物都要保护。当前 ecL/eor 训练状态有 11 个，约 547.45 GB。 |
| 建议留本地续训保险 | e4/ckpt/global_step_150；e4L/ckpt/global_step_250 | 约 99.54 GB。不必进首批，但可防止后续改变续训计划。e4L/ckpt/global_step_150 实际是指向 e4 源状态的软链接，删源会使它失效。 |
| 无当前计划依赖的训练状态候选 | 逐路径见 checkpoint_decisions.tsv，共 71 个、约 3.500 TB | 在已放弃这些点的 Adam/RNG/调度器续训、必要 HF 模型和记录已验收后才清理。c0gb 的半程权重、部分失败/smoke 状态并没有对应最终 HF 导出，删除就放弃这些半程模型，不能称为全部有重复副本。 |

HF 模型另行决定：
- ec0/ec1 的 12 个 RL 段末 + 10 个 SFT 中间目录合计约 **365.18 GB**。已有曲线和评测可以只凭结果重算，但删除后不能补测这些中间模型，也不能直接重做某次 SFT 的前后消融。它们是可选研究资产，不是已确认完全无用。
- 如果预算允许，至少考虑额外保留 ec0s6/hf/step_25 和 ec1s6/hf/step_25，方便区分最终一次 SFT 的效果；这仍是可选项，不加入 7 模型必需集合。
- rft1_v1、rl5_v1 的旧终点/step_50 没有当前干净主线依赖；可以在放弃旧协议重测后不迁移。先保留完整结果和参数。
- **不建议直接把 c2gb、rftc、memprobe_b 归为垃圾**：它们分别是重复训练/无提示/记忆负结果的真实模型。新基准复测无法由结果 JSON 还原。
- 不要删除整个 rl5_v1、c0gb 等实验目录来清权重；只处理明确选定的 ckpt/global_step_* 或 HF 权重路径，保留日志/episodes/配置。
- “所有 SFT JSONL 保留，但相应帧都删除”只保留了数据索引，没有保留可用训练数据。

## 8. 上传排除与验收

默认排除整个 API/（不只 APIKEY.md）、HF token/stored_tokens、.aws/、.codex/ 或其他认证目录、.env、密钥、活动 runtime 临时目录。不要按“除几个大目录以外全上传”的黑名单直接推工作区。

已对 489 个源码/文档/聊天文件、约 299 MB 做高置信密钥模式扫描，未匹配到这些模式；没有输出任何密钥。**这不是完整无密钥证明**：日志、压缩包、Git 对象、环境包仍需 staging 时检查；聊天/SQLite 单独审查。见 secret_pattern_scan.json。

打包/上传时应补齐：
1. 最终明确文件白名单；完整模型、数据及外部依赖关系；每项的 byte size、SHA256、mode、symlink target。
2. 快照截点和来源：当前 Git HEAD 为 520434ec8b3dc465fdbe8f00dd1320b1bdd2eb0b；本轮 shell 无 git 命令，未生成 Git bundle/dirty diff，当前工作树须单独快照。
3. 两仓库 commit SHA、帧分包成员清单、环境/源码包内容清单、上传完成回执；失败/未验证项不能记作成功。
4. 当前 eor、ecL 后补资产使用新快照增量添加，不改写已验收的旧文件；活动日志标出截点并在结束后补齐。
5. 新服务器恢复验收通过后，再逐路径执行另行确认的清理方案。

## 9. 本次产物

- [逐检查点决策 TSV](../outputs/analysis/migration_review_20261211/checkpoint_decisions.tsv)：每个目录的字节数、GB/GiB、处理级别。
- [总量 JSON](../outputs/analysis/migration_review_20261211/summary.json)。
- [HF 模型结构检查与文件表](../outputs/analysis/migration_review_20261211/models.json)。
- [FSDP 状态文件表](../outputs/analysis/migration_review_20261211/training_states.json)。
- workspace_candidates.json：代码/结果候选文件，**不是已清除秘密的上传白名单**。
- sft_frame_references_sample.json：每份 JSONL 前 50 行的依赖样本；不是全部图像存在性检查。
- environment_packages.json、external_dependencies.json、base_models_lock.json、hf_metadata_checks.json。
- [只读盘点脚本](../tools/migration_inventory.py)：仅写入新审查目录，不上传、不删除、不使用 GPU；不会遍历帧目录或哈希全部大权重。

未完成的不是实验审查，而是实际迁移执行：容量落实、最终分包与全量哈希、上传、远端/恢复验收。本轮尚未做这些步骤。

