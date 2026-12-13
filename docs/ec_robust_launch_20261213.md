# EC 扩展评测启动与协议核对

2026 年 12 月 12 日 22:24:17（洛杉矶时间）启动。目录日期按 UTC 编号。依据 [12 月 10 日审核第 5 节](ec_remaining_plan_review_20261210.md) 和 [执行说明第 3 节](claude_notes_20261210.md)。此次只加载已有模型评测。前序 ecL 已到 250 次更新，eor 已到 150 次更新。

## 三个评测的取舍

| 项目 | 处理 | 依据 |
|---|---|---|
| OpenHA Mini | 按手册跳过，0 局 | [预印本第 4.2 节](https://arxiv.org/html/2509.13347v1#S4.SS2) 写了三组各 10 项、每项超过 10 次。执行说明计划每项 10 局。[ICML 终版](https://proceedings.mlr.press/v306/wang26do.html) 表 3 改列 Bo10，附录 G 表 16 仅有 6 项示例。未核实逐项 30 任务清单，不能把示例或自抽子集作为 Mini。 |
| MineStudio Bench | 保留待补配置，0 局 | [HiSTEVE 附录 E.1](https://arxiv.org/html/2610.31162v1#A5.SS1) 规定 Mine、Kill、Craft、Smelt 各 5 项，每任务 3 局，严格 pass@1。[HiSTEVE 开源实验](https://github.com/Andytonglove/HiSTEVE-1.0/tree/13bb5f1605ece78f23f34be0b86173f831993a3a/experiments) 只找到 LongBench。[MineStudio](https://github.com/CraftJarvis/MineStudio/tree/278aa8553668d591339dbf30d281594ed06ee882/minestudio/benchmark/task_configs) 有 simple 76 份和 hard 77 份 YAML。抽查 simple 下的 mine_dirt 与 smelt_food，有初始化命令和任务文本，无法对应目标 20 项的具体名单、步数和判定。尚不能执行两任务官方一致性自检。取得对应发布配置后先做自检，再排正式任务。没有用 sp_bench 凑数。 |
| OpenHA All 难度扰动 | 先 hard 试跑，按门槛选一个难度正式评测 | 独立入口和清单，沿用 zero 的任务分派和评分。测量同一任务体系下的初始条件稳健性。 |

核对了 OpenHA 主分支 606efc6 和 conference、csy-lora 两分支的目录，以及 MineStudio、HiSTEVE 主分支和发布附件。开源仓库与服务器本地副本的三个主分支版本一致。ICML PDF 的 SHA-256 为 f0467ab2c8dfa5226ab75aca601ce986b63c1984efa716bb5d220a9c5d575746。

## 固定模型和数据

- GROW 用 assets/models/GROW-b7d0a0b886b8。e4、e4b 分别用各自的 hf/step_150。ec0、ec1 用 outputs/sft 下各自的 s6 最终巩固模型。完成后的 ecL 用 ecL_s10，单列 250 步，不计入 150 步均值。未加入 eor 或 e4L。已把各模型的权重分片、配置、处理器和分词器按文件与 zero 评测时的 SHA-256 凭据核对。六套权重彼此不同，分词器一致。
- 正式每模型 798 条记录、788 个不同任务名、每条 3 局。采集 153、GUI 596、战斗 49。保留 craft/smelt 同名记录和原始分派，按既定口径排除 13 个 interact_block。训练池内 509 条，池外 289 条。每任务三次 reset 和推理随机流不同。公开配置每条记录固定世界种子和出生点，不能写成三个独立世界。与项目内 zero 逐局配对。
- 试跑选 50 个不同任务名，按三类等权指标尽量平均分配，采集 17、GUI 17、战斗 16。按 SHA-256 对固定种子 20261213、类别和名字排序，每个任务名取原清单首条，按独立排序固定执行顺序。训练池内 28、池外 22。仅 GROW 和 e4 各 150 局。先对共同有效局做记录内均值，再做组内记录等权均值、三组宏平均。精确分数判断，两者均严格低于 1/5 才切 middle，否则用 hard。两侧恰好 20% 的边界都已测试。判定前无 EC 评测。若试跑丢失整个任务，停下核对。
- 试跑的 reset 和推理基数分别从 1210000019 和 2010000019 开始。正式两种候选难度沿用 zero 的 1200000019 和 2000000019。以上均加从 0 开始的局序号。每轮推理种子另加 2394 乘从 0 开始的调用序号。试跑与正式不共用随机流，不拼接计分。试跑 300 局，正式 6 × 2,394 局，共 14,664 个预定局次。无计时终止，环境故障额外尝试单列。

## 运行协议和汇总

- 新子进程只在内部把难度传入 [OpenHA 官方生成器](https://github.com/CraftJarvis/OpenHA/blob/606efc69e945bd02c700e584136bcc105d22f122/openagents/envs/tasks/task_manager.py)。冻结训练代码和 zero 评测文件均保持原样。预先生成试跑 150 局和两个正式候选各 2,394 局，并在另一进程逐一复算。正式两档的世界种子、命令、GUI 初始动作、实体配置、成功事件和 600 步预算与 zero 核对一致。
- [实际调用的 InitInventoryCallback](https://github.com/CraftJarvis/OpenHA/blob/606efc69e945bd02c700e584136bcc105d22f122/openagents/envs/callbacks/init_inventory.py) 中 hard 为 16–35 个干扰物品，middle 为 7–15，按可用槽位截断。较早说明中的 16–34 来自另一实现。采集和战斗在非 zero 难度还可能抽到无工具。正式 606 个采集和战斗局次中，hard 有 141 局未指定工具、418 局指定非零快捷栏，middle 同有 141 局未指定工具，已指定工具均在第 0 格。报告结果时同时说明起始资源和布局变化，不能把差值全部解释为位置记忆。
- 八卡串行切换模型，每卡一个推理引擎、八个 Minecraft 环境。每轮单张 640×360 图，无提示、无历史，4 步动作块，temperature 1.0，top_p 0.99，top_k -1，输出上限 1024 token，模型上下文 32768。推理、动作解码、终止均复用原 All 逻辑。死亡后照常重生。环境故障换进程、同种子重试整局一次，仍无效则跨比较模型共同剔除。运行中校验实际配置摘要和观测摘要，单独记录物品栏与工具。
- 试跑和正式各有独立 analysis.json 与 table.md。组内记录等权，三组等权。保留分组标准差、成功步数、100/200/300/400/600 步预算和两训练序列均值。正式相比 zero 的下降按两难度、六模型的共同有效局单独计算。EC150 与 RL150 的差异按任务名分层整群重采样 10,000 次，保留同名条目，区间不代表再训练的不确定性。用原 zero 数据复算剔除 1 个共同无效局，RL150 65.1481%，EC150 70.3765%，与原表一致。

## 运行凭据

[控制器](../scripts/eval/ec_robust.py) 独占原 All 队列互斥锁。运行目录为 [outputs/eval/ec_robust_20261213](../outputs/eval/ec_robust_20261213/)，主进程 PID 389630。实时查 [status.json](../outputs/eval/ec_robust_20261213/status.json)，试跑结束后在根目录 decision.json 记录正式难度和试跑报告哈希。异常在 failure.json 留痕并停止，完成后生成 complete.json。不要重复启动。

- [模型核验](../outputs/eval/ec_robust_20261213/preparation/models.json) · [计划与清单摘要](../outputs/eval/ec_robust_20261213/preparation/plans.json) · [CPU 验收](../outputs/eval/ec_robust_20261213/preparation/acceptance.json)
- [试跑](../outputs/eval/ec_robust_20261213/preparation/pilot.json) · [hard 候选](../outputs/eval/ec_robust_20261213/preparation/hard.json) · [middle 候选](../outputs/eval/ec_robust_20261213/preparation/middle.json)
- [真实启动验收](../outputs/eval/ec_robust_20261213/pilot/GROW/startup.json) 显示八卡在首批完成了 64 个有效重置，背包占用 17–36 格，指定工具的 32 局全部符合预定槽位，其中 30 局为非零槽。

## 首批整局验收

洛杉矶时间 22:36 完成 GROW 首批 64 局验收。八个工作进程各交付 8 个终局。共核验 7,845 次推理请求，17 局成功、46 局到达 600 步、1 局无效，最终尝试无解析失败的动作。前 64 个任务输入与 zero 对应局的首轮提示词哈希、token 序列和图像尺寸逐一匹配。首批数据用于验证协议，难度门槛等待两个试跑模型全量结果。

- [启动及终止验收](../outputs/eval/ec_robust_20261213/pilot/GROW/first_batch.json) · [逐请求和重试复核](../outputs/eval/ec_robust_20261213/pilot/GROW/first_batch_audit.json) · [对照 zero 的输入核对](../outputs/eval/ec_robust_20261213/pilot/GROW/zero_prompt_crosscheck.json)
- 试跑记录 pilot_openha606efc6_0189_r1 在首轮已观测 50 步和重试已观测 118 步后分别发生一次模拟器通信超时。重建进程沿用同一个 reset 种子 1210000065。两次重置的实际状态摘要一致，推理均从 2010000065 开始。没有第三次尝试，该局从 GROW 和 e4 共同统计中剔除。正式条件使用独立种子。
- 冻结环境管理器在首个动作返回后才写入 eval_retry_count，重试重置及首个请求的 attempt 字段可仍为 0。独立校验按局内重置顺序和 turn 归零辨认两次过程，再对照故障日志与终局 attempt_count。两次请求数分别为 13 和 30。保留全部原始日志。详见 [复核工具](../scripts/audit/check_ec_robust_batch.py)。
- 另用隔离目录测试了 hard、middle 两种决策分支，以及共同无效掩码和跨难度配对计算。相同基线作比较时六个模型和两个均值的降幅均为 0。
