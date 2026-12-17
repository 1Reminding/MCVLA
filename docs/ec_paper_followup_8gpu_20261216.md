# MCU 补测八卡重启记录

> 2026-12-16 洛杉矶时间 22:01 全部补测完成。[最终分析与论文定位](../outputs/analysis/ec_evidence_20261217/final/README.md) · [完整主表](../outputs/analysis/ec_evidence_20261217/README.md) · [完成回执](../outputs/eval/ec_paper_resume_20261217/complete.json)。Mini 六模型 1,800 局均有效。All 序列 0 的 250 次更新对照为 EC 70.10%、RL 65.19%，三类宏平均相差 +4.91 个百分点，95% 任务区间 [1.75, 8.06]。没有新的训练队列。

## 同日恢复和正式验收

10:14:07 和 10:38:32，e4 和 e4b 各完成 300 局。10:39:35 切换到 ec0 时，GPU 空闲检查服务已经重新启动并占卡，子任务在发出首个 ec0 试次前退出。原控制器随之停止，e4L 还没有启动。保留[原错误](../outputs/eval/ec_mcu_mini_extra_20261215/failure.json)、原进程和所有已有结果。后续看[恢复总控](../outputs/eval/ec_paper_resume_20261217/status.json)。

19:07:29 恢复控制器登记，PID 3510071。复核 e4、e4b、ec0、e4L 完整分片摘要及两套冻结输入。先逐局验收旧的 600 局和原三模型 900 局，在原目录只补 ec0。19:08:14 开始加载，前 64 局有效、零重试、零无效动作，检查 2,854 次请求及 192 对旧模型输入。19:30:18 六模型终局汇总通过。新增三模型纯评测累计约 70.4 分钟、9.38 GPU 小时，不含中断等待。1,800 局全部有效，独立复核 97,118 次请求。

| Mini 结果 | 普通 RL | EC | 差值和配对任务 95% 区间（百分点） |
|---|---:|---:|---:|
| 序列 0 | 81.00% | 86.33% | +5.33 [0.33, 10.33] |
| 序列 1 | 79.67% | 91.33% | +11.67 [5.67, 17.67] |
| 平均 | 80.33% | 88.83% | +8.50 [3.83, 13.17] |

两阶段分别重新确认 GPU 服务所有者及暂停状态。Mini 结束时恢复占卡服务，重新等待三次检查后于 19:30:59 确认让卡。19:31:11 启动 e4L All 控制器 PID 3537844，19:31:28 启动 8 个工作进程。未改评测代码、模型、任务清单、种子、采样和终局判定逻辑。[单次 CPU 分析](../outputs/analysis/ec_evidence_20261217/extension_process.json)在正式完成回执可用后核对四模型掩码和逐步曲线，写入[延长训练结果](../outputs/analysis/ec_evidence_20261217/extension.md)。无新增训练。

[预检](../outputs/eval/ec_paper_resume_20261217/preflight.json) · [交接日志](../outputs/eval/ec_paper_resume_20261217/queue.log) · [ec0 首批](../outputs/eval/ec_paper_followup_8gpu_20261216/ec0_first64.json) · [Mini 完成回执](../outputs/eval/ec_mcu_mini_extra_20261215/complete.json) · [Mini 汇总](../outputs/eval/ec_mcu_mini_extra_20261215/mini/table.md) · [e4L 进度](../outputs/eval/ec_phase2_all/extensions/e4L/status.json) · [论文证据复核](../outputs/analysis/ec_evidence_20261217/README.md)

2026 年 12 月 16 日，正文时间用洛杉矶时间，机器凭据为 UTC。用户本轮确认使用全部 8 张卡。沿用[论文补测计划](ec_paper_followup_20261215.md)中的两项正式评测。没有新增训练、额外探测局或六卡分片。

19:38:57，e4L All 首批 64 个终局均有效，0 重试、0 无效动作。独立核对 4,624 次请求及与 e4、ec0、ecL 的 192 对首请求，提示、输入 token、种子和图像尺寸一致。146 对初态摘要完全匹配，其余 46 对仅位置不同。首批计入正式计划，不用其类别偏置的成功率推断全套成绩。[正式首批](../outputs/eval/ec_phase2_all/extensions/e4L/first_batch_acceptance.json) · [独立复核](../outputs/analysis/ec_evidence_20261217/all_first64.json)

## 首次启动的调度时间与验收

- 原来等待八卡的进程已在 05:29:21 按用户此前的六卡要求退出，停在第一局前。旧进程的 failure.json 记录了等待被取消。[交接记录](../outputs/eval/ec_paper_followup_6gpu_20261216/handover.json)确认没有执行试次。随后暂停启动，六卡目录只产生 CPU 预检结果。
- 本轮先查验 GPU 0–5 仅有本机空闲检查进程，6、7 空闲。确认前序没有正式结果或活动进程，原互斥锁可用。相同的四个模型重新按完整权重分片计算 SHA-256，与前次凭据一致。Mini 重建 300 项任务与重复编号组合并对照历史 900 局。All 校验 2,394 个固定位置及六模型历史结果。两份计划逐局复核世界与初始化配置、重置及推理种子、每局最多 600 次请求的种子规则。详见[启动前核验](../outputs/eval/ec_paper_followup_8gpu_20261216/preflight_inputs.json)。
- 09:49:29 登记新总控 PID 3437428。通过连续三次预检后，09:50:01 由空闲检测程序通过其 pause 接口释放全部自有进程，再次确认 8 卡空闲后执行。09:50:13 Mini 总控 PID 3437499 启动，09:50:14 e4 开始加载。GPU 0 到 7 各对应一个原始 worker，保留 rank::8 的任务顺序和每进程 8 个环境。每项结束时若仍是同一检测进程且本队列取得了暂停状态，则按原接口恢复，不改它的配置。
- [新总控入口](../outputs/eval/ec_paper_followup_8gpu_20261216/run.py)只指定独立的调度记录目录并校验冻结输入，使用原 [ec_paper_followup.py](../scripts/eval/ec_paper_followup.py)。两项结果仍写到原约定输出目录。[实时状态](../outputs/eval/ec_paper_followup_8gpu_20261216/status.json)和[进程签名](../outputs/eval/ec_paper_followup_8gpu_20261216/process.json)为首次启动记录，恢复后以页首链接为准。

## 评测范围

| 次序 | 协议和模型 | 新增局数 | 计分 |
|---|---|---:|---|
| 1 | [Mini zero](../outputs/eval/ec_mcu_mini_extra_20261215/preparation/plan.json)，e4、e4b、ec0，均为第 150 次更新 | 900 | 30 项 × 10 局 × 3 个新增模型。复用原 GROW、ec1、ecL 各 300 局，六模型共同有效掩码，30 任务等权 |
| 2 | [All zero](../outputs/eval/ec_phase2_all/preparation/plan.json)，普通 RL 序列 0 的 e4L 第 250 次更新 | 2,394 | 798 条配置 × 3 局。e4、ec0、e4L、ecL 四模型共同有效掩码，三类宏平均及两种方法延长增益差。另存七模型同掩码补充结果 |

客户端使用原始 GROW 提示、单张 640×360 图片、无历史、最多 4 个动作。温度 1.0，top_p 0.99，top_k −1，输出上限 1,024 token，上下文 32,768，TP 1，每局最多 600 个环境步。整局环境故障原种子重试一次，二次故障按共同掩码剔除。零起点试次 i、请求 k 的重置与推理种子如下。

| 套件 | 重置种子 | 推理种子 |
|---|---|---|
| Mini | 1220000019 + i | 2020000019 + i + 2394 × k |
| All | 1200000019 + i | 2000000019 + i + 2394 × k |

Mini 全部完成、六模型 1,800 个计划结果通过完整性核验并核对汇总哈希后才会接续 All。总新增计划 3,294 局。历史耗时约 70 分钟和 144 分钟，含启动及调度余量预估共 4–5 小时，无计时终止。每个模型单独验收实际首批 64 局。独立[首批复核脚本](../outputs/eval/ec_paper_followup_8gpu_20261216/check_mini_first.py)仅读取已落盘结果，不参与采样或计分。


## 首批真实试次验收

09:55:04 观察到首批 64 个环境均已发出模型请求。09:57:15 八个工作进程各完成前 8 局。09:57:23 独立复核 3,258 次实际请求和全部 64 个终局，64 局有效，环境重试 0，无效动作 0，其中 56 局成功。首批计入正式计划，试次顺序和类别占比尚不代表整套成绩。

逐分片对照原 GROW、ec1、ecL，24 组引擎参数除权重路径外相同，192 组首请求的提示、输入 token、图像尺寸和推理种子均一致。初始任务配置及重置种子全部匹配。192 个跨模型配对中，156 个初态摘要完全一致，36 个仅位置坐标不同，最大距离约 0.878 格。原三个模型间也有同量级位置波动。物品、装备、视角、生命值、界面及目标记录字段没有差异。保留全部正式试次，每个模型仍按同一环境异常规则计分。

[首批终局](../outputs/eval/ec_mcu_mini_extra_20261215/mini/e4/first_batch.json) · [首批输入](../outputs/eval/ec_mcu_mini_extra_20261215/mini/e4/matched_inputs.json) · [独立复核](../outputs/eval/ec_paper_followup_8gpu_20261216/e4_first64.json) · [初态分项](../outputs/eval/ec_paper_followup_8gpu_20261216/initial_state_e4.json)
