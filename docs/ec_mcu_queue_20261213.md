# 12 月 13 日 MCU Mini 与 MineDojo-300 接续记录

所有时刻按洛杉矶时间。目录日期按 UTC。执行依据为[二阶段手册第 8 节](codex_runbook_ec_phase2.md)和用户最后指定的三个检查点。旧 [hard 启动说明](ec_robust_launch_20261213.md)保留当时的决策。旧控制器完成文件中的 Mini skipped 仅描述本轮 hard 进程自身的范围。

## 当前自动队列

| 顺序 | 进程 | 正式预算 | 启动依据 |
|---|---:|---:|---|
| [OpenHA All hard](../outputs/eval/ec_robust_20261213/status.json) | 389630 | 六模型各 798 × 3 | 原队列保持运行，另有 300 局试跑 |
| [MCU Mini](../outputs/eval/ec_mcu_mini_20261213/status.json) | 2830481 | 三模型各 30 × 10 | 11:11:55 登记，等待 hard 六个模型、分析文件和完成标记 |
| [MineDojo-300](../outputs/eval/ec_minedojo300_20261213/status.json) | 2863776 | 三模型各 300 × 3 | 11:21:24 登记，等待 Mini 三个模型、分析文件和完成标记 |

两个新队列已分别启动等待进程，均不在等待期间加载模型。无须重复提交。每 15 秒核对前序进程启动标识、失败标记和完成标记。共用原 All 的八卡互斥锁。拿锁后检查前序模型逐个完成、汇总结果、输入文件哈希与显卡占用。每个模型启动后检查首批 64 局的模型、配置、请求与终局。每个模型单独保存状态、异常和结果完整性记录。失败时停止并写 failure.json，后序不会在前序失败后抢卡。

[调度代码](../scripts/eval/ec_benchmark_queue.py) · [Mini](../scripts/eval/ec_mini.py) · [MineDojo](../scripts/eval/ec_minedojo.py) · [模拟器子进程](../scripts/eval/ec_dojo_sim.py)

## 论文中如何使用这些模型

| 模型 | 既有权重 | 用途 | 新两项 |
|---|---|---|---|
| GROW | assets/models/GROW-b7d0a0b886b8 | 共同起点，实测基线 | 评测 |
| ec1 | outputs/sft/ec1_s6 | 序列 1，第 150 次更新后第 6 次巩固 | 评测 |
| ecL | outputs/sft/ecL_s10 | 序列 0，从 ec0 延长至第 250 次更新后第 10 次巩固 | 评测 |
| ec0 | outputs/sft/ec0_s6 | 序列 0 的 150 步 EC，配对 e4，也是 ecL 的起点 | 暂缓 |
| e4、e4b | 各自 hf/step_150 | 序列 0、1 的 150 步纯 RL，同交互预算对照 | 暂缓 |

六套权重、配置和分词器的全文件 SHA-256 已与 zero All 凭据重新核对。[核验文件](../outputs/eval/ec_mcu_mini_20261213/preparation/models.json)列出六个候选，仅两份正式 plan.json 中的三个模型进入新评测。并未执行旧六模型草案。两份新增表都列出全部三个检查点，模型间使用相同的试次和剔除掩码。ec1 和 ecL 的总体差距同时包含序列和训练时长差异。主结果中 EC 相对纯 RL 的方法增益来自已有两次 150 步训练均值。只重置优化器的 eor、末次巩固的 e4bF、算力匹配的 e4c 和延长纯 RL 的 e4L 均不在本轮新增队列。

## 协议与验收

- 复用项目的 OpenHA MCU All 兼容口径，798 条、788 个名称、明确排除 13 个 interact_block。zero 已完成。完整 MCU 原始任务库、MCU-turbo 和 HiSTEVE 的 MineStudio Bench 都未另行启动。HiSTEVE 的精确配置仍待取得，已保留[来源核验和询问草稿](../outputs/analysis/ec_benchmark_audit_20261213/README.md)，未对外发送。
- 统一采用 GROW 单帧 640×360 输入、原始任务文本、无额外指导和历史，每次最多 4 个动作，温度 1.0、top_p 0.99、top_k -1、最多输出 1,024 token、上下文 32,768。每卡一个推理引擎、8 个游戏子进程，TP 1。整局环境故障同种子重做一次，二次故障在共同有效集剔除。用全局试次序号 i 和局内从零起计的请求序号 k。推理种子基数按套件区分，加 i + 2394 × k。仅用于评测。
- [Mini 计划](../outputs/eval/ec_mcu_mini_20261213/preparation/plan.json)和[验收](../outputs/eval/ec_mcu_mini_20261213/preparation/acceptance.json)。按 [GameWAM 表 1](https://arxiv.org/html/2608.26200v1)及[发布名单](https://github.com/yunncheng/GameWAM/blob/e3a3d29a1eef4bc1f51ec161652bcc158f908321/experiments/minecraft/utils/task_sets.py)，用本项目的 GROW 评测设置。每轮依清单顺序运行 30 项，共 10 轮。zero，任务世界和出生点固定，每局 600 个实际动作。重置基数 1220000019，推理基数 2020000019。新试次独立于之前的三局回看。确认三个熔炼前缀、30 个分派、初始配置、奖励与独立进程复算一致。用原 All 三模型共 270 条历史记录验证汇总，未计入正式新评测。
- [MineDojo 计划](../outputs/eval/ec_minedojo300_20261213/preparation/plan.json)和[验收](../outputs/eval/ec_minedojo300_20261213/preparation/acceptance.json)。采用 [Player-1 发布版本](https://github.com/TencentARC/Player-1/tree/be3ee399bb351d5a1b05ed8ad6af1dd727f57ff9/player1/evaluation/minestudio/minedojo_ported)的任务和初始化，局数按 [PRISM 附录 B](https://arxiv.org/html/2612.01586) 设 3，没有宣称逐项复刻 PRISM。使用各自公开试次 0、1、2 的世界和任务种子，推理基数 2030000019。按 [Player-1 附录 E](https://arxiv.org/html/2610.20584)原生画面 864×480，输入缩放至 640×360，保留 GROW 相机角度和原生按键。每局 1,000 个 50 毫秒原生步，四步动作块内逐步判定成功。正确计算初始化后的目标增量，以任务等权。总分战斗、采集权重分别为 2/3 和 1/3。清单标有参考模型表现选题的限制。
- Player-1 的发布代码和独立引擎在 runtime/ec_minedojo300。源文件经 Git blob 校验，见[哈希清单](../outputs/eval/ec_minedojo300_20261213/preparation/source_hashes.json)。沿用已安装的 MineStudio 1.1.5、Java 8、Python 3.10 和软件渲染。上游示例采用 Python 3.11，本地子进程使用 typing_extensions.Self 兼容。通过上游构建器在独立副本应用所需的 Java 输入和世界重置适配，原运行目录未变。为兼容 GROW，仅在原生动作接口适配，不给模型额外观察或规划信息。
- [真实环境验收](../outputs/eval/ec_minedojo300_20261213/preparation/probe.json)使用两个 trial-007，与正式试次互斥。每项先回放三段既有模型解码动作，之后用空动作补满预算。两项均 250 个动作块、1,000 原生步，无重试。另一次早期连通测试各执行 4 步。无联调结果计分。真实回放实际到达超时边界。成功阈值、失败重试、两次失败剔除另用[合成事件](../outputs/eval/ec_minedojo300_20261213/preparation/protocol_checks.json)验证。Java 输出的无声卡与 OptiFine 缺少可选纹理等日志未中断两局，两项初始 RGB 均有像素变化。真实 GPU 模型闭环以各自启动时的 first_batch.json 为准。

新增正式总预算 3,600 局，不含联调和故障重试。按完成局数推进，无墙钟时间上限。后续查看各自的 status.json、queue.log、handoff.json 及套件目录中的 table.md 和 analysis.json。

