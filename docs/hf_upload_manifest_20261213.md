# MCVLA 清理后 HF 迁移清单

**本批预计上传 2,327.439 GB（2.117 TiB）。** 建议为两个私有仓库合计预留至少 **2.5 TB 可用空间**。后续如果补齐 eor、hard 和共享日志，按 **3 TB** 规划。实际账号剩余额度、计费占用、去重和网络吞吐未核实。[HF 存储规则](https://huggingface.co/docs/hub/storage-limits)

本次只盘点、生成清单和校验记录，没有删除、上传、生成 tar、占用 GPU 或改变评测队列。直接文件截点为 2026-12-13 10:36:01 PST，目录清单分批读取，直接文件复核时间为 2026-12-13 10:54:45 PST。盘点期间新增的文件不自动加入。这份清单取代 12 月 10 日与 11 日的**容量预算**，旧文档仍保留作历史记录。

## 范围与总数

按清理后保留的研究资产整批迁移，包含已完成的 ecL、旧路线、各段中间模型和同一步两种表示。遵照先前对 eor 的要求，eor 仍整批延后。当前 hard 评测的结果、审计、活动日志和后续新产物也延后。评测用的静态脚本、配置和已有说明属于代码快照。

| 类别 | 源文件数 | 源文件 GB | HF 文件数 | 预计上传 GB |
|---|---:|---:|---:|---:|
| HF 研究模型（含 ecL） | 931 | 780.157 | 931 | 780.157 |
| FSDP 完整状态（含 ecL） | 387 | 547.448 | 387 | 547.448 |
| FSDP 仅模型，同一步无 HF | 873 | 514.663 | 873 | 514.663 |
| FSDP 仅模型，同一步另有 HF | 478 | 282.234 | 478 | 282.234 |
| CrossAgent 本地基座 | 18 | 16.599 | 18 | 16.599 |
| 项目代码、文档与 GROW 工作树 | 4,286 | 0.254 | 262 | 0.260 |
| 训练、评测、分析、日志及清理记录 | 210,486 | 18.991 | 24,861 | 19.136 |
| SFT 输入与摘要 | 43 | 3.829 | 43 | 3.829 |
| 训练与诊断帧（14 个目录） | 3,472,816 | 97.848 | 35 | 100.630 |
| 旧探针记录（含失败记录） | 83,903 | 30.793 | 10 | 30.859 |
| 运行环境、绘图环境和外部源码 | 177,571 | 31.299 | 17 | 31.545 |
| 清单、报告、索引和链接表 | 80 | 0.080 | 80 | 0.080 |
| **合计** | 3,951,872 | 2,324.195 | 27,995 | 2,327.439 |

- 源文件逻辑总量 **2,324,195,321,423 字节**（2,324.195 GB）。按未压缩分卷计算，上传量预计 **2,327,438,987,073 字节**。GB、TB 均按十进制。统计普通文件的内容长度，不把链接目标重复计入，不按磁盘分配块计价。
- 原始业务文件中，27,850 个直传文件共 2,158,526,726,953 字节。另有 3,923,942 个小文件共 165,588,139,790 字节，规划成 65 个独立 tar，预计 168,831,805,440 字节。表中还计入 80 个报告与清单文件（80.455 MB）。实际分卷、上传校验记录和仓库管理文件会造成小幅差异。
- 含三个固定版本基座的目标机展开量约 **2,373.992 GB**。新机需另外给约 395 万个文件的块开销、目录、临时空间和后续任务留余量。边下载边归位可按 4 TB 可用盘规划，保留两份全量副本建议至少 5 TB。务必同时检查 inode 数。
- 单独列出早期“ecL 新 CKP 暂不传”的预算差异。若仍沿用该特例，可从计划中延后 `HF_ecL` 和 `FSDP_ecL` 两类合计 530.938 GB，降至约 1,796.501 GB。当前主清单包含两类，确保 ecL 可以重测。

## 按什么文件上传

[逐项上传清单](../outputs/analysis/hf_postcleanup_20261213/hf_upload_list.tsv) 共 27,995 行数据，覆盖两个仓库。只按该表选取内容。没有列入的目录和文件留在原机，不代表可删。

| 计划仓库 | 类型 | 文件数 | 预计 GB | 内容 |
|---|---|---:|---:|---|
| `mcvla-ckpts` | 私有 model | 2,687 | 2,141.100 | 全部选定的 HF、FSDP 目录与 CrossAgent 实体 |
| `mcvla-workspace` | 私有 dataset | 25,308 | 186.339 | 工作树、结果、数据、运行环境、分卷与恢复索引 |

两仓库都以原服务器上 `MCVLA/` 与 `V2A/` 的共同父目录为根。这样保留项目内部路径及两者的相邻关系，项目 README 也不会占用仓库首页。示例路径如下。

```text
mcvla-ckpts/
  MCVLA/outputs/rl_runs/e4/ckpt/global_step_150/…
  MCVLA/outputs/rl_runs/e4/hf/step_150/…
  MCVLA/outputs/sft/ecL_s10/…
  V2A/.storage/models/CrossAgent-qwen2vl-7b/…
mcvla-workspace/
  MCVLA/{src,scripts,configs,tools,docs,outputs,logs}/…
  MCVLA/outputs/analysis/hf_postcleanup_20261213/…
  _archives/MCVLA/outputs/rl_runs/ec0_frames/part-0001.tar
  _archives/V2A/.storage/.conda/envs/v2a-openha/part-0001.tar
```

- `direct` 和 `control` 的源路径等于 `remote_path`，相对于上述共同父目录。[直接文件明细](../outputs/analysis/hf_postcleanup_20261213/files_now.tsv) 给出大小、mtime、权限和分组。`control` 只含本次报告、恢复索引与必要校验表。本目录的工作脚本、进度缓存、临时索引和延后清单只留本地。
- `tar_planned` 尚未物化。`part_table_row` 指向[分卷表](../outputs/analysis/hf_postcleanup_20261213/archive_parts.tsv)除表头外从 1 开始的行号。每卷按 `table` 对应的 gzip TSV 中 `first_record` 到 `last_record` 的数据记录打包，首尾均包含，从 1 开始。成员全名是 `root/member`。每卷最多 4,000,000,000 字节，帧按整局划分。估算采用 GNU tar、UTF-8、每个普通文件独立存放、不跟随链接、不写目录头、每卷按 10,240 字节对齐。
- [31 个分卷根目录](../outputs/analysis/hf_postcleanup_20261213/archive_roots.tsv)列出逐文件表、表的 SHA-256、链接表和各目录容量。`skip_table` 仅供原机排除审查，不参与恢复。空的失败探针目录没有卷，可按根目录表创建。未索引普通文件的缓存或空子目录不保证原样复建。
- `sha256_if_available` 仅填已有校验值。空白表示待打包或上传时计算，清单自身的摘要需另存。禁止对项目、`outputs/`、`V2A/` 或 `third_party/` 整目录递归上传。避免根目录忽略规则、自动缓存及隐藏文件造成漏传或越界。[HF 上传指南](https://huggingface.co/docs/huggingface_hub/guides/upload)

## CKP 清理后还剩什么

[逐目录 CKP 表](../outputs/analysis/hf_postcleanup_20261213/checkpoint_roots_now.tsv) 同时标注大小、分片数量、是否含优化器、同一步 HF 路径和历史空壳。下面的路径以 `MCVLA/outputs/` 为起点，范围表示其中所有整数。

| 状态 | 目录数 | 对应路径或运行 | 恢复用途 |
|---|---:|---|---|
| HF / SFT | 22 | `sft/` 下的 `ec0_s1…s6`、`ec1_s1…s6`、`ecL_s7…s10`、`e4bF`、`memprobe_a/b`、`rft1_v1`、`rftc`、`v1c` | 可加载评测、继续 SFT 或作为新训练起点 |
| HF / RL | 25 | `rl_runs/<run>/hf/step_<n>`。e4、e4b、c0g、c2g、c2gb 各 150，e4L 的 172 和 250，rl5_v1 的 50 和 150，ec0s1–6、ec1s1–6、ecLs7–10 各 25 | e4c 对应 e4L 的 172。包含清理前已导出的中间段 |
| 完整 FSDP | 11 | `rl_runs/<run>/ckpt/global_step_<n>`。e4/150、e4b/150、e4L/250 以及 ecLs7–10 每段的 1 和 25 | 含模型、优化器、extra_state、数据进度及相应续训文件。沿用原训练配置前仍需验证加载 |
| 仅模型，未见同一步 HF | 31 | c0g、c2g、c2gb、e4、e4b 各 25/50/75/100/125，c0gb 的 25/50，e4L 的 175/200/225，rl5_v1 的 100 | 可合并导出供重测或新训练。失去原优化器续训能力 |
| 仅模型，有同一步 HF | 17 | c0g、c2g、c2gb、rl5_v1 各 150，e4L 的 172，ec0s1–6 和 ec1s1–6 各 25 | 两种格式均保留，未做逐参数等价验证 |
| 仅历史元数据 | 25 | 22 个已无模型分片的 FSDP 目录，另有 esmk1 的 HF 自检及 ec_smoke、ec_smoke2 | 约 0.403 GB 计入记录，不可按权重使用 |

47 个研究 HF 共 780.157 GB，59 个有模型的 FSDP 共 1,344.344 GB。连同无法确认上游修订的 CrossAgent 本地实体 16.599 GB，模型仓库共 2,141.100 GB。每个目录配套索引、分词器、配置、处理器和 SFT 参数按实存文件一起带走。`e4L/ckpt/global_step_150` 和三个旧预检路径指向 `e4/ckpt/global_step_150`，只恢复链接。

依照[两批清理回执](checkpoint_cleanup_tier1_receipt_20261211.md)，740 个已删路径均未列入。65 个 `CHECKPOINT_RETENTION_STATUS.json` 均在表内。旧的 `latest_checkpointed_iteration.txt` 只保留作历史记录。47 个本次清理后仅剩模型的目录加上原先即缺优化器的 `rl5_v1/100`，合计 48 个。

## 代码、结果和复现数据

1. 保留工作树 `src/`、`scripts/`、`configs/`、`tools/`、`docs/`、README、Git 忽略和属性文件。`chat_backups/` 仅列入 `backup.py` 源码。`third_party/GROW/` 含实际 OpenHA、SAM2、CrossAgent/MTRL、配置、任务资源和本地补丁。主仓、GROW、OpenHA 的参考提交分别为 `520434ec8b3dc465fdbe8f00dd1320b1bdd2eb0b`、`f7101ceebef7bf9949368bfb23f40e0db0bd825b`、`2127a3448831aad52dadc19f70c7d1b5d21a5fe0`。实际工作树可能含未提交改动。
2. 收录历史 `outputs/rl_runs/`、`outputs/eval/`、`outputs/analysis/`、审计标签、`logs/` 中稳定记录，含 episodes、训练数据 parquet、评测请求与结果、CSV/图表、失败与重试、流程凭据、清理回执、Hydra 配置。历史 OpenHA 引擎日志单独成卷 5.400 GB，截止到 eor 启动之前。
3. 保留 25 份 SFT JSONL 及摘要等 43 个文件。[逐文件摘要](../outputs/analysis/hf_postcleanup_20261213/sft_references.json)统计 3,343,962 行，[逐图路径核对](../outputs/analysis/hf_postcleanup_20261213/sft_frame_coverage.json)匹配 1,263,872 张不同图片，缺失 0。没有逐图解码。[22 个 SFT 模型的输入追溯](../outputs/analysis/hf_postcleanup_20261213/formal_sft_inputs.json)均能定位到本批模型或 GROW 固定版本及相应数据。
4. `outputs/rl_runs/` 下的 14 个 `*_frames` 目录共 97.848 GB，保留图片、动作与逐局元数据。e4b、ec0、ec1、ecL 各为 21.904、21.591、21.616、12.645 GB。ecL 依赖 ec0 与 ecL 两组图像。旧记忆、RFT 及诊断数据也保留，尤其 `rft_clean_plain4_data.jsonl` 仍用到 `rftpx_frames`。`probe_v2`、`probe_v3` 及旧失败探针另计 30.793 GB。

## 环境与外部模型

| 路径 | 源 GB | 恢复要点 |
|---|---:|---|
| `MCVLA/.venv-rl`、`runtime/{render,cuda_stub,minestudio/engine}` | 1.405 | RL 叠加环境使用 openha 的 Python 和系统包。保留 `mcprec-6.13.jar`、libunwind 和 nvcc 版本桩，版本桩无法编译 CUDA |
| `V2A/.storage/.conda/envs/v2a-openha` 和 `v2a-jarvis` | 17.713 | Python 3.10、torch 2.6 cu124、vLLM 0.8.5、MineStudio 1.1.5、Java 8 |
| `V2A/.storage/.conda/envs/v2a-uitars-sft64` 和 `v2a-uitars` | 11.633 | 绘图 venv 和实际的 Python 3.11 解释器环境都需要 |
| `V2A/.storage/.cache/render` | 0.318 | Xvfb、Mesa、XKB 等软件渲染资源 |
| `V2A/.storage/repos/{OpenHA,JarvisVLA}` | 0.230 | 外部 editable 安装引用的源码，含外部 SAM2。主线优先使用项目中的 GROW 与 OpenHA |

环境包名与版本见[已有版本表](../outputs/analysis/migration_review_20261211/environment_packages.json)。源机为 Ubuntu 24.04 系列 x86_64、NVIDIA 驱动 580.105.08。驱动、系统库和挂载布局由新机提供。环境归档不保证能在不同系统或不同前缀上直接启动。

**三个基座按固定 revision 下载到 `V2A/.storage/models/`**，合计 49.797 GB，未计入本批。目录名、别名和配置摘要见[版本锁](../outputs/analysis/hf_postcleanup_20261213/pinned_downloads.json)。若新机不能访问 HF，另行带走这三份，本批预算将变为约 2,377.236 GB。

| 仓库 | 固定修订 |
|---|---|
| `sys555/GROW` | `b7d0a0b886b8fa3fee52efc3c202f230c6f4cc5c` |
| `CraftJarvis/minecraft-openha-qwen2vl-7b-2509` | `e27c299fdc9b8e20a489633873c45dd8467c6063` |
| `CraftJarvis/JarvisVLA-Qwen2-VL-7B` | `27e83fb89ddf9fe2a3340b9db0a85ba9c3b9c971` |

`CrossAgent-qwen2vl-7b` 没有可靠的本地上游版本凭据，已计入模型仓库。早期评审 `scripts/audit/judge_qwen.py` 单独依赖 `Qwen/Qwen2.5-VL-32B-Instruct`，本地 31 个文件的下载记录均指向 `7cfb30d71a1f4f49a57592323337a4a4727301da`。仅重跑该评审时再下载 68.299 GB，见[可选版本锁](../outputs/analysis/hf_postcleanup_20261213/optional_audit_model.json)。已有标签随结果保存。

## 延后与不上传的范围

| 范围 | 处理 |
|---|---|
| eor 及混合输出 | 前序队列已完成 ecL 250、eor 150 次更新。按先前指定继续延后 eor。专属及混合目录 853 个文件计 365.515 GB，含 7 个 FSDP 和 1 个 HF，以及含 eor 的队列汇总、Hydra、分析和评测。原机 `files_eor.tsv` 单列。 |
| 当前 hard、进度和审计 | 整体排除 `outputs/eval/ec_robust_*`、`outputs/analysis/ec_hard_*`、`ec_robust_*`、`ec_benchmark_audit_*` 等新增目录。原机 `evaluation_snapshot.json` 只记录观察值，不进入上传清单。 |
| 持续写入的共享日志与临时文件 | 延后 eor 开始以来的 OpenHA 通用日志和 `logs/xvfb_server.log`。其中按 eor 运行时窗归类的通用日志约 0.355 GB，独立于上面的 365.515 GB，归属仅为时间估计。排除 MineStudio 临时世界、锁、进程缓存、HF/Gradle/XDG 缓存。 |
| 凭据、会话及历史 | 排除 `API/`（尤其 `API/APIKEY.md`）、令牌、密钥、会话内容、SQLite、原始 `.git/`。如需 Git 历史，另审查并封装主仓及各子模块，当前只保证工作树范围。旧 `results_20261124.tgz` 约 0.414 GB，2,582 项里 4 项与当前大小不同，其他也没有逐字节核对，保留在原机另审。 |

[队列入口](../scripts/eval/ec_robust.py)先跑 300 局试验，再评测 6 个模型各 2,394 局。现在选择的是 hard，完成后只汇总退出。[评测进程](../scripts/eval/ec_robust_worker.py)加载已有模型，`MCVLA_DUMP_DIR` 为空。已完成的四套正式结果每套 1.257–1.378 GB，预计整批评测主目录约 8 GB。仍会写请求、初始化、重试、结果和日志。当前脚本没有新训练 CKP 或大规模图像导出步骤。另行提交的新队列、重复运行、缓存和临时世界不在这个估计内。

## 上传前与新机验收

1. 仅从白名单建立两套独立暂存区。上传 shell 不加载 [env.sh](../scripts/env.sh)，其中重定向了 HF_HOME 并设置离线模式。凭据从项目外提供。上传前检查配额、第三方资产的存放权限和所有内容中的敏感信息。[小型文本初筛](../outputs/analysis/hf_postcleanup_20261213/static_text_review.json)覆盖 16,854 个直接文件，未命中高置信模式。大型日志、归档成员和二进制仍需复审。
2. 打包前核对路径、类型、大小、mtime、权限和已有摘要。若源文件有新改动，单列差异，不能默认把改动纳入本批。生成每个文件及分卷的 SHA-256，上传完成后固定两个仓库的 commit 和实际总量。不得按旧清理表、历史快照或文件名通配符补入缺失路径。
3. 新机将两个固定 commit 下载至独立暂存区，先验清单和摘要。直接文件按表汇合到同一父目录，分卷仅按预期成员安全解包，拒绝越界路径和冲突。按清单恢复权限及可执行位。根目录的 HF 管理文件、缓存和旧的锁不合并。再下载三个基座。
4. 按[项目链接表](../outputs/analysis/hf_postcleanup_20261213/project_links.json)恢复 11 个链接，按分卷根表所指的 `*.links.json` 恢复 3,631 个链接。让 `/mnt/liyang/xingqinghua` 和 `/mnt/chenhanting/liyang/xingqinghua` 指向同一内容。恢复 `V2A/{.conda,.cache,repos}` 到 `.storage` 的映射及 `MCVLA/assets/models/` 的四个别名。SFT 数据两种绝对路径都存在，单改环境变量覆盖不了。
5. [现机自检](../outputs/analysis/hf_postcleanup_20261213/validation.json)发现渲染目录原有 11 个失效链接，10 个为文档，另一个指向 `/etc/X11/rgb.txt`。新机核验 X11 资源和 Xvfb，加载项目环境后核对 `/tmp/v2a/xkbcomp`。Jarvis 的 editable 路径仍引用源机不存在的 `/workspace/xingqinghua/V2A/repos/JarvisVLA/jarvisvla`，在新机重绑至所带源码。核对 OpenHA、SAM2 和 MTRL 的实际导入路径。
6. 在新机隔离目录测试 Python、Java、渲染、模拟器、HF 推理、SFT 图片访问及选定的完整 FSDP 续训点。当前已核对直接文件、模型分片索引与头部、FSDP rank 和状态文件、分卷记录范围、链接以及 SFT 路径。没有全量读取张量或在新机做恢复演练。原机资料保持不动。

机器可读汇总见 [summary.json](../outputs/analysis/hf_postcleanup_20261213/summary.json)。

