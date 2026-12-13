# 可先清理的失效/自检大文件（2026-12-11，洛杉矶时间）

> 执行状态更新：用户后续已授权删除此处列出的 76 个大文件，现已于 2026-12-11 19:41 PST 完成，共 248.756 GB；其他资产未删。见 [执行回执](../outputs/analysis/disposable_payload_cleanup_20261211/receipt.json) 和 [后续 CKP 分层审查](checkpoint_cleanup_and_components_20261211.md)。以下保留的是删除前的审查记录。

按用户要求“先确定之前完全没用的内容；刚刚觉得可能有用的先不要删”，本次仅审查已作废训练尝试和工程自检的权重/优化器大文件。

**明确列出的第一批为 76 个大文件，逻辑总量 248.756 GB（约 249 GB）。没有执行删除。**
本清单不包括正式研究 CKP、中间阶段模型、任何帧目录、当前队列产物或保留的两份续训状态。此前约 3.5 TB 的旧训练状态候选不整体升级为“确认无用”。

## 1. 精确范围

路径均相对 MCVLA/outputs/。表中的大小只计算拟清理的模型/优化器分片，保留目录和小型元数据。

| 类别 | 目录 | 只清理哪些文件 | 文件数 | GB |
|---|---|---|---:|---:|
| 已作废 e4 尝试 1 | rl_runs/_attempts/ec_phase1/20261202T113445Z/e4/ckpt/global_step_1/actor/ | 8 份 model 分片 + 8 份 optim 分片 | 16 | 49.752 |
| 已作废 e4 尝试 2 | rl_runs/_attempts/ec_phase1/20261202T130742Z/e4/ckpt/global_step_1/actor/ | 8 份 model 分片 + 8 份 optim 分片 | 16 | 49.752 |
| RL 自检 esmk1 | rl_runs/esmk1/ckpt/global_step_1/actor/ | 8 份 model 分片 + 8 份 optim 分片 | 16 | 49.752 |
| RL 自检 esmk2 | rl_runs/esmk2/ckpt/global_step_1/actor/ | 8 份 model 分片 + 8 份 optim 分片 | 16 | 49.752 |
| esmk1 的自检 HF 导出 | rl_runs/esmk1/hf/step_1/ | 索引列出的 4 个 safetensors 分片 | 4 | 16.583 |
| 64 样本 SFT 自检 | sft/ec_smoke/ | 索引列出的 4 个 safetensors 分片 | 4 | 16.583 |
| 128 样本 SFT 自检 | sft/ec_smoke2/ | 索引列出的 4 个 safetensors 分片 | 4 | 16.583 |
| **合计** | | | **76** | **248.756** |

FSDP 文件名为 model_world_size_8_rank_0.pt 至 rank_7.pt，以及 optim_world_size_8_rank_0.pt 至 rank_7.pt。执行时应使用逐文件清单，不用覆盖整个 ckpt/ 或整个实验目录的删除命令。

依据：
- 尝试 1 的归档 README 和正式 runbook 明确：该运行已停止，包含不可靠的终止/环境错误处理，不作为有效正式对照；正式训练从 GROW 重新开始。
- 尝试 2 的 README 明确标注 “not reused”，后续是 fresh step0 official GROW。
- 两次旧尝试虽分别执行过 9/7 次更新，盘点到的可清理检查点均是 global_step_1，不是已保留的正式 e4/150。
- esmk1 只有 16 个训练局、1 次更新；esmk2 只有 32 个训练局、1 次更新，是接口/段间载入自检。
- ec_smoke 和 ec_smoke2 的 SFT 报告分别只有 64/128 个样本，均从 esmk1 自检导出开始，不是 ec0/ec1 正式巩固。
- 当前正式 SFT 的模型来源没有引用上述候选。esmk1 的下游引用仅落在两个一起列入本清单的 SFT 自检。

代码中的 esmk1 诊断示例使用其日志；configs/ec_stage1_plan.json 也保留 previous_attempt 历史指针。这些不等于当前加载旧权重，相关目录、日志和 README 会保留。

## 2. 清理后仍须保留的记录

这些实验本身无须保留大权重，但它们的记录仍是故障/工程验收的追溯依据，因此不删：

- README.json、train.log、episodes.jsonl、patch.log、render.log；
- 归档的冻结代码、配置、环境错误证据和 GPU h 账本；
- 自检输入 JSONL、rft_args.json、sft_report.json；
- config/tokenizer/processor、权重索引和其他小型元数据；
- data.pt、extra_state 小文件、跟踪文件和目录结构。

实际删除之后应额外留下“哪些分片已清理”的回执，避免把只剩元数据的目录误认为可加载模型。当前尚未删除，因此没有写入已清理标记。

## 3. 已做的依赖与占用检查

核验截面：2026-12-11 19:29 PST / 2026-12-12 03:29 UTC。

- 76 个候选均为普通文件，无软链接、硬链接数均为 1，候选内没有重复 inode。
- 与最新保留目录清单无路径重叠。
- 不包含当前队列的冻结输入文件；1,628 个冻结输入 SHA256 仍全部匹配。
- 没有正式 SFT 输入模型依赖上述权重。
- 只读检查可见 PID 命名空间中的 4,322 个进程、9,867 个文件描述符，未发现候选的打开句柄、映射文件、命令参数或工作目录引用；该次检查没有权限拒绝。
- 当前队列仍处于 train_eor，核验时完成 56/150 次更新。

进程检查是时点快照，真正执行删除前必须复核文件路径、大小/mtime、保留范围与活动占用。没有读取全部 249 GB 权重计算内容哈希，也没有使用 GPU。

stat 可见已分配字节为 248.756 GB。共享/快照/reflink 文件系统的最终物理释放量可能与文件统计不同；清理后的空间应另行核实。

## 4. 本轮不认定为“完全无用”的内容

- 所有主线、历史终点、EC 阶段 HF 模型，包括旧 v1/r50/r5；
- e4/150、e4L/250 两份续训保险；
- 其余约 3.5 TB 旧 FSDP 总表：本次仅从中选出上述 4 个失效/自检检查点的大分片，剩余项不能一并删除；
- ecL/eor 的全部模型、训练状态、数据、帧、当前启动/错误/健康记录；
- ec0/ec1/e4b、memprobe、rft1、rftpx 等帧以及旧探针/可视化原始材料；
- results_20261124.tgz、Git 历史、聊天备份、环境、公开基座与未锁定版本的 CrossAgent；
- logs/xvfb_server.log：当前仍在写入，也不纳入本轮清理。

本清单没有“顺带清空 /tmp、runtime、缓存或整个 _attempts”之类的扩大范围操作。

## 5. 清单和凭据

- [76 个文件的精确路径](../outputs/analysis/disposable_payload_audit_20261211/candidate_payload_paths.txt)
- [逐文件大小、mtime、硬链接表](../outputs/analysis/disposable_payload_audit_20261211/candidate_payload_files.tsv)
- [汇总与保护冲突检查](../outputs/analysis/disposable_payload_audit_20261211/summary.json)
- [进程引用快照](../outputs/analysis/disposable_payload_audit_20261211/process_reference_snapshot.json)
- [继续有效的研究 CKP 保留方案](checkpoint_retention_20261211.md)

本次仅完成“先确定”的审查，未删除、上传、停止或重启任何任务。

