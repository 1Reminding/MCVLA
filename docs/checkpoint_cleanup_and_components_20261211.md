# 检查点分层清理：已执行范围与下一轮候选

> 执行状态更新：本轮交接的第一档 664 个文件已删除，合计 2.454332 TB；第二档未动。65 个受影响目录已标注不可直接续训，三个指定旧续训点及 ecL/eor 保留。见 [执行回执与审查修正](checkpoint_cleanup_tier1_receipt_20261211.md)。下文保留执行前的方案记录。

更新时间：2026-12-11 19:46 PST（2026-12-12 03:46 UTC）。容量统一按十进制 GB/TB，避免与 GiB/TiB 混用。

用户本轮授权：“先删掉这些别的先不删，然后再看一下还能删什么……明确一下 CKP 的构成和每一部分可能的作用。”

**已执行的删除仅为上一轮确认的 76 个失效/自检大文件，合计 248,755,810,152 字节，即 248.756 GB。下文新增的 A/B/C 候选均未删除，也没有自动执行授权。推荐下一轮优先考虑 A：约 1.592 TB。**

## 已执行的第一批

- 两次作废 e4 尝试、esmk1/esmk2 自检中的 64 个 FSDP 模型/优化器分片。
- esmk1、ec_smoke、ec_smoke2 自检 HF 导出的 12 个 safetensors 分片。
- 逐文件删除，没有删除任何整个目录。保留的 122 个配置、索引、日志相关元数据文件内容和属性核验均未变化。
- 删除前核验原清单的路径、大小、mtime、inode、硬链接；检查可见进程命名空间的 4,450 个进程和 10,971 个文件描述符，无占用引用、无权限拒绝。
- 删除后 76 个目标均已不存在，1,628 个冻结输入 SHA256 全部匹配；队列控制器仍为同一进程，phase 为 train_eor。
- 47 个研究 HF 模型的已盘点文件全部仍在，大小/mtime 未变化，合计 780.157 GB。没有加载模型或使用 GPU。
- 这七个已清理模型目录现在只有元数据，不能直接加载；保留下来的索引文件不能当成“模型完整”的证明。

[逐文件删除日志](../outputs/analysis/disposable_payload_cleanup_20261211/deletion_journal.jsonl) · [执行回执](../outputs/analysis/disposable_payload_cleanup_20261211/receipt.json) · [研究模型保留核验](../outputs/analysis/checkpoint_components_20261211/research_HF_preservation_check.json)

上述 248.756 GB 是被删除文件的精确逻辑大小。共享文件系统的空闲量同时受其他任务写入及底层存储机制影响，不能把一次 df 前后差值当成这批删除的独占物理释放量。

## 一份 CKP 实际由什么组成

以下按本项目实物和正在使用的本地 MTRL/verl 代码核验，不套用其他训练框架的默认格式。典型正式 RL 保存点是 outputs/rl_runs/<实验>/ckpt/global_step_<步数>/。

| 部分 | 典型大小 | 实际内容及用途 | 删除的代价 |
|---|---:|---|---|
| actor/model_world_size_8_rank_0..7.pt | 合计 16.586 GB；每片约 2.073 GB | 8 卡分片的模型参数；可合并成 HF，用于评测、SFT、以新优化器开始 RL | 没有同一步有效 HF 副本时，会失去该步模型，不能靠日志恢复 |
| actor/optim_world_size_8_rank_0..7.pt | 合计 33.166 GB；每片约 4.146 GB | AdamW 的 exp_avg、exp_avg_sq、step 和参数组设置 | 模型仍在，但失去从该保存点沿用原 Adam 状态的续训能力；从 HF 开新训练不需要它 |
| actor/extra_state_world_size_8_rank_*.pt | 8 份共约 0.117 MB | 学习率调度器，以及训练 worker 的 Python/NumPy/Torch CPU/CUDA 随机数状态 | 原续训流程缺少调度与随机状态，体积很小，建议留存 |
| data.pt | 约 1.5 KB | 训练 dataloader 的状态 | 不能恢复原数据迭代位置；它不是 rollout 图片、SFT 数据或 episodes 日志 |
| continuation_driver_rng.pt、continuation_checkpoint.json（e4L 等） | 约十几 KB | 驱动端随机状态、累计更新数、下一轮位置和来源等 | 影响这一项目专用续训流程，建议留存 |
| config/tokenizer/processor/chat template 等 | 约 16 MB | 模型结构、分词器、图像处理、对话模板 | 影响正确加载和输入构造，节省空间有限，全部留存 |
| ckpt/latest_checkpointed_iteration.txt | 几字节 | 自动恢复时选择哪个保存点 | 删除 payload 后它仍可能指向不可恢复目录，不能只检查这个文件或目录存在 |
| hf/step_N/ 下 safetensors + 配套配置 | 一份约 16.599 GB | 从某个 RL 保存点导出的完整推理模型，通常 4 个存储分片；SFT 输出也用此格式 | 这是后续评测/迁移/重做 SFT 的核心资产，继续保留全部研究模型 |

**8 个 rank 文件是同一模型或优化器的不同分片，不是八份可随意删掉七份的完整副本。** HF 下的 4 个 safetensors 文件也都是必要分片。

一个典型 FSDP 保存点总计约 **49.768 GB**：模型约三分之一、优化器约三分之二。若另外导出了同一步 HF 模型，两种表示一起约 **66.367 GB**；不是产生了两个不同训练结果。

本次以 zip/pickle 指令解析方式读取小型序列化头，未执行 pickle、未加载 tensor。已核实代表性模型为 BF16；Adam 文件存在 exp_avg、exp_avg_sq、step，主要张量存储为 BF16，并有 FloatStorage。不能笼统把所有 optim 文件解释成 FP32 主权重。18 组“同一步 HF ↔ FSDP”对应关系的全部 8 个模型分片头部也检查了参数名及 BF16 类型。

### 删除优化器后的能力边界

- 保留模型参数，就能在兼容环境中重新导出 HF，评测旧模型、重做 SFT，或以新的优化器开始训练；不需要重新跑前面的 RL 来得到这个模型。
- 想继续原优化过程，尤其比较“重置优化器”与“不重置优化器”，必须保留对应保存点的优化器状态；HF 权重不能逆推出 Adam 的动量和步数。
- **本项目当前 FSDP load_checkpoint 会直接读取 model、optim、extra 三类文件。** 所以删去 optim 后，原来的 resume_path 和直接加载 FSDP 的 eval_ckpt.sh 会报缺文件，不能继续把该目录当成完整续训检查点。
- 后续评测这种保存点，应先用 merge_ckpt.sh 将保留的 model 分片导出 HF，再用 HF 评测路径。合并器只读模型分片，不需要 optimizer；这是一次格式转换，不是重跑训练。当前任务运行中没有执行这些转换或修改 loader。
- 完整 FSDP 状态仍不代表整个 Minecraft/rollout 世界能逐比特重放；历史保存对驱动端和采样器随机状态有已知限制。这里的“完整”指项目现有文件格式的齐全程度。

## A：优先推荐，只清更早保存点的优化器，1.592 TB

保留所有研究模型权重，保留每个旧训练实验最后一个保存点的完整状态，总计 **20 个旧实验末次保存点**，并继续保护全部 ecL/eor 当前队列产物。仅清以下 48 个更早保存点的 optim 分片：384 个文件，**1,591,965,024,000 字节**。

| 旧实验 | 可列入 A 的保存步数；只删 optim | 保存点数 | GB | 仍保留的完整末次保存点 |
|---|---|---:|---:|---|
| c0g、c2g、c2gb | 每个的 1、25、50、75、100、125 | 18 | 596.987 | 各自 150 |
| e4、e4b | 每个的 1、25、50、75、100、125 | 12 | 397.991 | 各自 150 |
| e4L | 172、175、200、225 | 4 | 132.664 | 250；原 e4/150 也继续完整保留 |
| ec0s1..6、ec1s1..6 | 每段的 1 | 12 | 397.991 | 每段 25 |
| c0gb | 1、25 | 2 | 66.332 | 50，停训后最后落盘的续训点 |
| **合计** | | **48** | **1,591.965** | **20 个旧实验末次保存点全留** |

rl5_v1/100 的优化器已经不存在，本轮没有删除它；其 model 分片是未导出为同一步 HF 的历史模型，要继续留。rl5_v1/150 也完整保留。

A 的取舍很明确：放弃从上述旧中间点沿用原动量分叉训练，换取约 1.59 TB。以后从这些中间模型做评测、SFT或开启新的 RL 仍然可行。A 保留的末次点包括 e4b/150，给第二序列延长训练留余地；也包括中途停止的 c0gb/50。

这比此前只选 e4/150、e4L/250 两份续训保险更保守，是本次腾空间阶段的本地保留建议，**不会自动扩大已经确认的 HF 首批上传清单**。c0gb 的停止记录也明确要求保留已有产物，本次仅把其更早优化器作为待用户决定的候选，未改动。

[384 个候选文件](../outputs/analysis/checkpoint_components_20261211/A_older_optimizer_paths.txt) · [大小/mtime/inode 表](../outputs/analysis/checkpoint_components_20261211/A_older_optimizer_files.tsv) · [20 个完整保留点](../outputs/analysis/checkpoint_components_20261211/tier_A_keep_complete_latest_roots.txt)

## B：若 A 仍不够，再放弃更多旧终点的原优化器续训能力

在 A 之外，再清 18 个旧实验末次保存点的 optim：144 个文件，额外 **596.987 GB**；A+B 合计 **2.189 TB**。所有 HF 和 FSDP model 参数仍留存。

| 额外终点 | 保存点数 | 额外 GB | 放弃的能力 |
|---|---:|---:|---|
| ec0s1..6、ec1s1..6 的 25 | 12 | 397.991 | 从巩固前继续原 RL 动量；按原 EC 方案进入下一段本来就会重新建优化器，HF 足够完成标准 EC 下游 |
| c0g/150、c2g/150、c2gb/150、rl5_v1/150 | 4 | 132.664 | 原训练路线末端继续原优化器；模型评测/新训练仍可行 |
| e4b/150 | 1 | 33.166 | 第二序列做连续延长训练的便利性，优先保留 |
| c0gb/50 | 1 | 33.166 | 恢复被中途停止的训练；没有同一步 HF，优先保留完整状态 |

B 仍保留 e4/150、e4L/250 两份先前指定的续训保险，以及 ecL/eor 全部当前状态。**B 是有明确研究能力损失的备选方案，不能称为“完全没用”。优先做 A，暂不建议为了最后约 66 GB 动 e4b/150、c0gb/50 的优化器。**

[144 个 B 候选文件](../outputs/analysis/checkpoint_components_20261211/B_additional_last_optimizer_paths.txt)

## C：已有同一步 HF 的 FSDP 模型表示，另约 298.546 GB

18 个旧保存点有同一步 HF 导出；除去明确保留的 e4/150、e4L/250 和全部当前队列，它们的 FSDP model 分片共 144 个文件，约 **298.546 GB**：

- c0g/150、c2g/150、c2gb/150、e4b/150、rl5_v1/150；
- e4L/172（e4c 对照）；
- ec0s1..6、ec1s1..6 各自的 25。

HF 索引、分片存在性、形状/偏移/文件长度、参数名与源 FSDP 的类型检查都通过，但本次没有读取约 600 GB 的两边 tensor payload 比较每个参数，也没有做模型加载验证。**因此 C 是导出完整性进一步核实后才考虑的候选，不能仅凭目录名宣称已证明逐参数相同。**

若最终接受 A+B 的续训取舍并完成 C 的对应模型核验，A+B+C 总共可再减 **2.487 TB**，不包括已经执行的 248.756 GB。

不要把 A+C 当作仍保留全部 20 个完整终点的方案：C 会删除其中 17 个终点的 FSDP model，虽然 HF 参数仍在，但原 FSDP 恢复入口已经不完整；只留下 optim 也不能直接恢复。上述容量数字是分层方案，不是三个可随意混加而不改变能力的选项。

[18 组对应关系与核验限制](../outputs/analysis/checkpoint_components_20261211/same_step_HF_correspondence.json) · [144 个 C 候选文件](../outputs/analysis/checkpoint_components_20261211/C_same_step_exported_FSDP_model_paths.txt)

## 当前保留范围与容量截面

本次删除之后，盘点到 69 个旧研究 FSDP 模型保存点、11 个当前队列 FSDP 保存点，以及 47 个研究 HF 模型；e4L/150 是指向 e4/150 的软链接，不重复计费。当前队列后续保存会继续增加。

| 大类 | 现有逻辑大小 |
|---|---:|
| 47 个研究 HF 模型（包含本地保留、暂缓上传的 ecL） | 780.157 GB |
| FSDP 模型参数（80 个保存点） | 1,326.871 GB |
| FSDP 优化器状态（79 个保存点） | 2,620.109 GB |
| FSDP 小型配置/状态 | 约 1.290 GB |
| **以上合计** | **约 4.73 TB** |

未纳入新删除范围：所有 HF 研究模型、所有尚无同一步 HF 的 FSDP model、全部帧/SFT 输入、episodes/日志/评测/分析、环境、代码和基座、当前 ecL/eor 任何状态，以及已明确保留的续训保险。

A/B/C 都只是新的逐文件候选，delete_authorized=false；没有后台清理任务，也没有改动正在运行任务的保存频率或载入逻辑。真正执行下一轮时应再核验文件身份、当前任务依赖和打开句柄。若删除了某些 optim，需要留下“仅有模型参数，不能直接 resume”的清理回执，避免只看目录和 tracker 误判。

## 核验来源

- [当前 FSDP 保存/加载实现](../third_party/GROW/third_party/OpenHA/CrossAgent/MTRL/verl/utils/checkpoint/fsdp_checkpoint_manager.py)：load_checkpoint 无条件读取三类分片；extra 包含 scheduler/RNG。
- [训练器的 dataloader/tracker 保存](../third_party/GROW/third_party/OpenHA/CrossAgent/MTRL/verl/trainer/ppo/ray_trainer.py)。
- [FSDP→HF 合并器](../third_party/GROW/third_party/OpenHA/CrossAgent/MTRL/scripts/model_merger.py)：只依赖 model 分片，转换为 BF16。
- [e4 连续训练扩展](../src/mcvla/rl/e4_continuation.py)、[EC/eor 优化器逻辑](../src/mcvla/rl/ec_remaining.py)。
- [SFT 实现](../scripts/sft/train_rft.py)：当前正式输出保存模型；如 ec0_s6 的 save_steps=0，不另存常规训练中途 checkpoint。
- [完整结构化汇总](../outputs/analysis/checkpoint_components_20261211/summary.json)、[逐实验构成](../outputs/analysis/checkpoint_components_20261211/per_experiment.json)、[序列化头样本](../outputs/analysis/checkpoint_components_20261211/serialization_metadata_samples.json)。
