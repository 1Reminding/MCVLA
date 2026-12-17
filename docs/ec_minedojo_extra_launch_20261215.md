# MineDojo-300 补测与验收

2026 年 12 月 14 日，洛杉矶时间。输出目录按 UTC 日期命名。此次按用户要求补测普通 RL 两次训练和 EC 序列 0 的 150 步检查点。[首轮三模型](../outputs/eval/ec_minedojo300_20261214r1/minedojo300/table.md)已完成。实验登记见[二阶段手册第 8 节](codex_runbook_ec_phase2.md)。

## 目标与规模

| 顺序 | 权重 | 用途 | 局数 |
|---|---|---|---:|
| 1 | outputs/rl_runs/e4/hf/step_150 | 序列 0，普通 RL | 900 |
| 2 | outputs/rl_runs/e4b/hf/step_150 | 序列 1，普通 RL | 900 |
| 3 | outputs/sft/ec0_s6 | 序列 0，第 150 步后完成六次巩固 | 900 |

补测 2,700 局，不新增训练。每模型按 200 项战斗、100 项采集、每项 3 局运行。上轮 GROW、ec1、ecL 的 2,700 局已逐条核对并复算，六模型合计 5,400 局。旧目录只读，未重跑已完成的三个模型。MCU Mini 范围不变。

## 已锁定的评测条件

- 复用 [Player-1 的公开任务与计分器](https://github.com/TencentARC/Player-1/tree/be3ee399bb351d5a1b05ed8ad6af1dd727f57ff9/player1/evaluation/minestudio/minedojo_ported)。与上轮一样固定为试次 0、1、2。原始世界和任务随机种子沿用上轮公开生成器的输出。900 对组合互异，模型间逐局相同。
- 重新编译清单，除 models 外所有字段与上轮一致。试次摘要为 `3046cfc9cb5c87699673df5e4f2c23fd60340cc2686f9c898497c59a50b77564`。顺序、分卡、初始状态配置、计分条件、提示文本、每次请求种子均沿用原设定。局序号 i 和调用序号 k 从 0 计，推理种子为 2030000019 + i + 2394 × k。
- 每卡一个 vLLM 引擎、8 个游戏环境，TP 1。单图 864 × 480 渲染，模型输入 640 × 360。使用原始任务指令，无额外指导或历史。temperature 1.0、top_p 0.99、top_k −1、输出上限 1,024 token、上下文 32,768、显存比例 0.8。每次推理最多解出 4 个动作，每个动作 50 毫秒，每局最多 1,000 原生步，逐步判定。初始化后目标击杀计数或目标物品库存增量判定成功。
- 三个新增检查点均重新按整文件 SHA-256 核验权重分片。六模型的分词器、图像处理器和提示模板核对一致。当前冻结的执行入口、引擎、计分器和公开清单均已与上轮验收哈希比对。复用原环境错误规则，同种子重试一次，仍无效则六模型共同排除该试次。首次检查包含阈值、重试与失效掩码的 CPU 测试和六模型合成汇总导出。未增加模拟器试跑。

## 执行记录

- 19:35:50 首次开始加载 e4。GPU 1、2、5 在 vLLM 初始化期间可用显存增加，触发显存探测断言。该时段本机空闲管理器在同三卡上检查并让卡。保留[首次尝试记录](../outputs/eval/ec_minedojo300_extra_20261215/failure.json)。无完整初始化、模型请求或终局记录，未计入正式结果。仅向本次已确认父进程退出的五个推理子进程发送正常终止信号。
- 按本机空闲管理器说明调用暂停接口，确认让卡后两次检查显卡状态。[重启入口](../scripts/eval/ec_dojo_extra_retry.py)使用[相同的工作进程与汇总入口](../scripts/eval/ec_dojo_extra.py)。19:39:32 e4 开始加载，后台控制器 PID 3215733。队列正常结束或异常退出时，若仍是原守护进程且仍请求暂停，调用恢复接口。未改守护程序源文件、配置或评测参数。
- 输出根目录为 [ec_minedojo300_extra_20261215r1](../outputs/eval/ec_minedojo300_extra_20261215r1)。查看 [status.json](../outputs/eval/ec_minedojo300_extra_20261215r1/status.json) 和 [queue.log](../outputs/eval/ec_minedojo300_extra_20261215r1/queue.log)。首次尝试的 stopped 仅反映旧目录。保留对共享盘 ESTALE 的重开重试。所有模型串行运行，同一时刻只使用一套权重。无总时长限制。
- 按上一轮 ec1、ecL 整体用时和 GROW 实际评测时长推算，每模型约 85–95 分钟，含冷启动。合计约 4–5 小时，约 32–40 累计 GPU 小时。时间用于预测，无计时终止。

## 输出及研究口径

完成后在新目录的 minedojo300 下写入 table.md 和 analysis.json。每个任务按有效局求平均，再对 300 项等权平均，战斗与采集权重为 2 比 1。报告两类和总成功率、FT、成功步数及 100、200、300、400、600、800、1,000 步的预算成功率。

主比较在任务内先平均两条训练序列，再配对比较 EC150 与 RL150。两组各 150 次更新、9,600 局训练交互。分别报告 ec0 − e4、ec1 − e4b，以及同序列延长训练的 ecL − ec0。每个区间以任务名为单位配对重采样 10,000 次，保留局内配对。区间不涵盖重新训练的波动，不能把同交互预算当作同计算量。这组补测在看到首轮结果后安排，发布结果时保留这一说明。

[模型 SHA-256](../outputs/eval/ec_minedojo300_extra_20261215r1/preparation/models.json) · [任务计划](../outputs/eval/ec_minedojo300_extra_20261215r1/preparation/plan.json) · [补测验收](../outputs/eval/ec_minedojo300_extra_20261215r1/preparation/acceptance.json) · [独立复核](../outputs/analysis/ec_minedojo_extra_20261215T0339Z/cpu_validation.json)


## 首批真实结果验收

截至洛杉矶时间 2026-12-14 19:49:58，e4 的 8 个工作进程全部正常，首批 64 局已写入并完成终局核验。与 GROW、ec1、ecL 的对应试次共比对 192 组。提示 token、图像尺寸、配置、世界和任务种子、推理种子匹配，实际出生位置最大差为 0.0000 格。有效 64 局，重试 0 局，推理调用 9852 次，无法解码的动作请求 0 次。首批只用于确认执行，纳入正式结果。完整成绩待所有检查点完成后按共同有效集统计。复查时共享盘可用 36,452 GiB。

[首批验收](../outputs/eval/ec_minedojo300_extra_20261215r1/minedojo300/e4/first_batch.json) · [首轮对照](../outputs/eval/ec_minedojo300_extra_20261215r1/minedojo300/e4/matched_inputs.json) · [真实请求与终局复核](../outputs/analysis/ec_minedojo_extra_20261215T0339Z/e4_first64.json) · [复核脚本](../outputs/analysis/ec_minedojo_extra_20261215T0339Z/audit_starts.py)
