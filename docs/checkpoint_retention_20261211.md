# CKP 保留决定与迁移容量表（2026-12-11，洛杉矶时间）

依据用户本轮决定：“建议保留的 CKP 就保留，避免以后需要时重新跑。” 本文件把上一轮建议固化为保留政策；目的地和容量由用户确认后，再安排传输。

**保留并不表示已经备份到第二处。** 本轮没有上传、打包大文件、删除、移动、修改 CKP 权限或停止任务。此前清单中的“可选/清理候选”不能据此直接执行删除；后续以本文件和新的逐路径保留表为准。

## 1. 已确认保留：首批 16 个 HF 模型 + 2 份 FSDP 续训状态

| 类别 | 数量 | 实测逻辑字节（GB，十进制） | 作用 |
|---|---:|---:|---|
| 论文主线终点 | 7 | 116.193 | 主结果、双序列、计算/终点巩固对照 |
| 历史对照终点 | 7 | 116.193 | 保留旧方法、负结果与两次 full 训练，方便统一协议补测 |
| 最后一次 SFT 前的模型 | 2 | 33.198 | 改做或补做最终巩固，不重跑前面 RL |
| FSDP 续训保险 | 2 | 99.536 | 保留已有 Adam/调度器/已保存 RNG 与数据迭代状态 |
| **合计** | **18 个目录** | **365.120 GB** | 367 个目录内文件；伴随日志/跟踪文件另计入小型结果 |

所有路径相对 MCVLA/，都保留完整目录。

| 模型 | 路径 |
|---|---|
| ec0 | outputs/sft/ec0_s6/ |
| ec1 | outputs/sft/ec1_s6/ |
| e4 | outputs/rl_runs/e4/hf/step_150/ |
| e4b | outputs/rl_runs/e4b/hf/step_150/ |
| e4bF | outputs/sft/e4bF/ |
| e4c | outputs/rl_runs/e4L/hf/step_172/ |
| e4L | outputs/rl_runs/e4L/hf/step_250/ |
| c0g | outputs/rl_runs/c0g/hf/step_150/ |
| c2g | outputs/rl_runs/c2g/hf/step_150/ |
| c2gb（评测别名 c2b） | outputs/rl_runs/c2gb/hf/step_150/ |
| ma | outputs/sft/memprobe_a/ |
| mb | outputs/sft/memprobe_b/ |
| v1c | outputs/sft/v1c/ |
| rftc | outputs/sft/rftc/ |
| ec0 最终 SFT 前 | outputs/rl_runs/ec0s6/hf/step_25/ |
| ec1 最终 SFT 前 | outputs/rl_runs/ec1s6/hf/step_25/ |
| e4 续训状态 | outputs/rl_runs/e4/ckpt/global_step_150/ |
| e4L 续训状态 | outputs/rl_runs/e4L/ckpt/global_step_250/ |

这次重新读取了 rft_args.json，确认 ec0_s6、ec1_s6 分别从表中的 ec0s6、ec1s6 HF 模型开始 SFT。因此这两份不再仅作为随意可删的中间产物。

FSDP 两份均包含 8 个 rank 的 model、optim、extra_state 文件，以及 data.pt 和模型配置；e4L 还保留 continuation_driver_rng.pt、continuation_checkpoint.json。仅验证文件存在且非空，没有反序列化几十 GB 的训练状态。既有实现未保存全部 rollout 随机流，保留状态也不等于保证逐位复现。

另外保留两个 ckpt/latest_checkpointed_iteration.txt，以及 e4L/ckpt/global_step_150 → e4/ckpt/global_step_150 的软链接映射；软链接不重复计算 49.77 GB。

## 2. 其他研究 CKP：先保护，按容量安排扩展批

为避免今后需要阶段结果时重训，以下模型目前全部保护，不再列为“确认无用”：

| 内容 | 数量 | 大小 | 日后可能用途 |
|---|---:|---:|---|
| ec0/ec1 其他阶段模型 | 20 | 331.981 GB | 完整阶段曲线、各次巩固前后比较、中间模型新基准 |
| 旧 v1/r50/r5 | 3 | 49.797 GB | 旧提示路线、50/150 步比较、泄漏审计与历史复测 |
| **扩展批合计** | **23 个 HF 模型** | **381.778 GB** | 上传顺序待容量确认，当前不删除 |

20 个阶段模型的精确范围：
- outputs/rl_runs/ec0s1 至 ec0s5/hf/step_25/
- outputs/rl_runs/ec1s1 至 ec1s5/hf/step_25/
- outputs/sft/ec0_s1 至 ec0_s5/
- outputs/sft/ec1_s1 至 ec1_s5/

旧终点：
- outputs/sft/rft1_v1/
- outputs/rl_runs/rl5_v1/hf/step_50/
- outputs/rl_runs/rl5_v1/hf/step_150/

**首批加扩展批为 39 个旧 HF 模型 + 2 份续训状态，共 746.899 GB。** 此处不包含下面的 ecL/eor 新产物、CrossAgent 或帧/环境。

CrossAgent 没有可信的本地 revision 记录，其实际权重目录另行保护：
- 逻辑路径：assets/models/CrossAgent-qwen2vl-7b
- 实体位置：../V2A/.storage/models/CrossAgent-qwen2vl-7b
- 实测约 16.599 GB，四分片齐全。
- 若要迁移该精确基线，打包实体文件并保留映射，不能只复制软链接，也不能用现在的 upstream HEAD 代替本地来源。

## 3. 当前队列：保护，但新 CKP 暂不传

复核时间：2026-12-11 19:20 PST（2026-12-12 03:20 UTC）。

- ecL 训练、开发集及正常 All 已完成。
- eor 正在运行，核对时已完成 55/150 次更新；当前训练控制器存活。
- 当前 ecL 的 8 个 HF 模型（4 个 RL 段末 + 4 个 SFT）共 132.794 GB，全部保护，按用户要求后补。
- eor 最终 HF 模型尚未生成，按相同结构暂估约 16.6 GB；完成时再实测、加入清单。
- 当前 ecL/eor 的 11 个训练状态目录共 547.447 GB，全部在源服务器保护。这个数字会变化，**不计入首批迁移容量，也不默认全部上传**；队列完成后再整理恢复点。
- 保护 ecL_frames、ec0_frames、ecL SFT 数据、队列 _launch/ 和错误/重置/健康检查凭据。
- 1,628 个冻结输入重新计算 SHA256，全部匹配；没有修改冻结实现或活动产物。

## 4. 模型要和这些资产配套

沿用 [完整迁移审查](hf_backup_review_20261211.md) 中的代码、结果和环境方案，并固定保留：

- 全部代码、configs、docs、实际 third_party 工作树及补丁。
- 所有训练/评测 episodes、配置、原始结果、分析、错误排除、重试、健康检查和 GPU h 记录；包含失败尝试的记录。
- 全部 SFT JSONL、summary、rft_args、sft_report，不能因某个模型后传就把对应的小型元数据漏掉。
- ec0_frames、ec1_frames、e4b_frames、memprobe_frames、rft1_frames、rftpx_frames；ecL_frames 随后补。图像与逐局元数据/动作一起打包。
- 两个主依赖环境、.venv-rl、静态 MineStudio 引擎、渲染库、CUDA 版本桩、源码和绘图解释器依赖；恢复软链接和旧路径。
- 公开基座的精确版本锁；CrossAgent 采用上一节的本地资产保护方式。

重新读取了各正式 SFT 的输入模型/数据路径，当前路径均存在；也确认 rftc 使用的 rft_clean_plain4_data.jsonl 需要 rftpx_frames。没有逐张扫描百万级图像，因此图像逐项存在性、完整 tar 成员清单和数据哈希留到正式打包验收。

## 5. 给存储空间检查用的容量预算

CKP 字节数是实测；代码/结果采用上一轮约 17.1 GB，帧/环境仍沿用估算。以下是容量规划，不是已打包体积。

| 方案 | CKP 部分 | 建议准备的可用空间 |
|---|---:|---|
| 首批：16 HF + 2 FSDP，带齐历史 SFT 数据/代码/环境 | 365.1 GB | **至少约 600 GB**，含非 CKP 与一定余量 |
| 再带 23 个旧阶段/旧终点 HF 模型 | 746.9 GB（累计） | 加帧/环境后接近 0.9 TB；还没包括 ecL/eor 后补 |
| 完整研究 HF 模型 + 两份既定续训保险 + ecL/eor 最终产物及 CrossAgent | ecL 8 份、eor HF 补入后，模型/选定状态约 912.9 GB | 总体约 1.05–1.2 TB，**建议预留 1.5 TB**；不含所有历史优化器状态 |
| 原封不动搬全部现存模型和训练状态 | 当前仅 CKP 约 4.98 TB，仍会增长 | 另外加数据/环境；通常应按 6 TB 量级考虑 |

对于新服务器，本表是资产本身的容量；如果先下载完整包再解压，峰值会额外占用包文件大小。可按包校验、逐批解包释放下载包。继续训练还要另留新增 CKP、临时文件和帧的空间。

1 TB 对完整研究模型方案偏紧；首批方案仍有分批迁移空间。这里不作 HF 账号额度、远端可用空间或上传速度的承诺，等待用户查看后再确定目的地与批次。

## 6. 暂不进入迁移包的资产，不等于允许删除

- 3 个 HF 自检模型：outputs/sft/ec_smoke、outputs/sft/ec_smoke2、outputs/rl_runs/esmk1/hf/step_1，共 49.797 GB。没有正常研究对照用途；保留其小型记录。本轮仍不删除。
- 其余 71 个旧 FSDP 目录约 3.50 TB 暂不纳入建议迁移包。它们与选定最终模型的用途不同，其中也有未导出 HF 的半程模型；须等容量、上传/恢复验收和“不再从该状态续训”的决定落实，才能另行确认清理。
- 当前队列的 FSDP 单列保护，不混入上述 71 个。
- 所有新清单行均为 delete_allowed=false，没有附带删除命令。

## 7. 再次核验结果与清单入口

- 重新检查 50 个 HF 模型目录：索引、四分片、配置/tokenizer/processor、safetensors 文件头及长度均通过。
- 文件列表、大小、mtime 与上一轮模型盘点一致；这不是全量 payload 哈希证明。
- 两份续训保险的必需文件齐全，正式 SFT 的模型/数据路径存在。
- 在 SFT 目录和 RL hf 子目录内，没有发现遗漏的无索引权重目录。
- 全量 SHA256、远端上传和新服务器恢复验收尚未执行，避免现在争用训练 I/O。

清单：
- [逐目录保留 TSV](../outputs/analysis/checkpoint_retention_20261211/checkpoint_retention.tsv)
- [首批 18 个目录](../outputs/analysis/checkpoint_retention_20261211/first_batch_checkpoint_roots.txt)
- [首批 367 个文件](../outputs/analysis/checkpoint_retention_20261211/first_batch_checkpoint_files.tsv)
- [容量汇总 JSON](../outputs/analysis/checkpoint_retention_20261211/summary.json)
- [机器可读保留政策](../outputs/analysis/checkpoint_retention_20261211/retention_policy.json)
- [复核结果](../outputs/analysis/checkpoint_retention_20261211/validation.json)
- [续训状态组成检查](../outputs/analysis/checkpoint_retention_20261211/resume_state_checks.json)

待用户确认服务器/HF 空间后，按本清单建立独立 staging，再做完整哈希、分包、上传和恢复验收；当前不触发任何传输或清理任务。

