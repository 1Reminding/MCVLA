# MineStudio 与 OpenHA 评测复核

2026 年 12 月 13 日，洛杉矶时间。范围包括公开版本、原有 All 正常难度日志和 CPU 计分测试。此次没有启动模型或游戏，没有改动现有评测协议、结果或队列。

## 1. MineStudio 可以运行，HiSTEVE 的 20 项还缺什么

我们的 OpenHA 已使用 MineStudio。通用模拟器、可配置的任务库和一篇论文选定的任务集合属于不同层次。[MineStudio 使用说明](https://craftjarvis.github.io/MineStudio/benchmark/quick-benchmark.html)介绍了 YAML 任务和批量运行。[MCU 原论文](https://arxiv.org/html/2310.08367)给出 3,452 个原子任务和 11 类。HiSTEVE 的引用能定位到框架，无法唯一确定所抽取的任务。

| 已复核来源 | 公开信息 | 对复现的影响 |
|---|---|---|
| [HiSTEVE 表 1、附录 E.1](https://arxiv.org/html/2610.31162v1#A5.SS1) | Mine、Kill、Craft、Smelt 各 5 项。每项 3 次，严格 pass@1，四类宏平均。表中并列多个模型 | 每个模型共 60 局，每局独立计分。多行基线不足以证明原论文都发布了相同协议 |
| [HiSTEVE 代码](https://github.com/Andytonglove/HiSTEVE-1.0/tree/13bb5f1605ece78f23f34be0b86173f831993a3a/experiments) | 在该提交的实验目录中只找到 LongBench | 尚未找到可确认属于表 1 的 20 项运行配置 |
| [MineStudio 任务库](https://github.com/CraftJarvis/MineStudio/tree/278aa8553668d591339dbf30d281594ed06ee882/minestudio/benchmark/task_configs) | simple 76 份、hard 77 份 YAML，每个目录中以 smelt_ 开头的文件均只有 smelt_food | 目录结构无法唯一推出四组各五项 |
| [JARVIS-VLA 论文](https://arxiv.org/html/2503.16365)和[公开配置](https://github.com/CraftJarvis/JarvisVLA/tree/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/jarvisvla/evaluate/config) | 同样四类，每类至少 5 项，每项至少 30 次。在该版本的 evaluate/config 找到 4 个基础模板和 4 个具体样例 | 可以做技术验证，难以据此还原 HiSTEVE 的 20 项 |
| [MCU-turbo](https://github.com/CraftJarvis/MCU/tree/9321ac9e4d1f4b23e1f444b65567ababcf79985c) | README 介绍 80 项原子任务和 20 项组合任务、Simple/Hard 两档难度、视频模型评分 | 其中的 20 项是组合任务。采用该方案要额外控制评分模型和版本 |

具体例子是 `craft_item:iron_ingot`。[JARVIS 的 YAML](https://github.com/CraftJarvis/JarvisVLA/blob/0aafd2ed0ba9270f40d710440ca70cdc3fa48a11/jarvisvla/evaluate/config/smelt/iron_ingot.yaml)给出熔炉、铁矿和煤。[OpenHA 的配置](https://github.com/CraftJarvis/OpenHA/blob/606efc69e945bd02c700e584136bcc105d22f122/openagents/assets/spawns/craft_item.json)要求工作台，初始有至少 9 个铁粒。本地两个同名记录实际均分派到合成。这个例子说明同名任务可能测量不同操作，不能据此推断 HiSTEVE 选了哪一种。

推荐向 HiSTEVE 作者索取表 1 对应的配置。拿到后先按[原定手册](../../../docs/codex_runbook_ec_phase2.md)在一项世界交互与一项 GUI 上核对初始化、成功和失败轨迹、超时与首试计分。通过后 6 模型合计 360 局。每局对单模型总分影响约 1.67 个百分点，对单类影响约 6.67 个百分点。未拿到前保留待核验状态。若另立可公开复现的四类子集，应单独命名并在看结果前固定，不与 HiSTEVE 的 85.0% 直接排名。

### 给作者的询问草稿，尚未发送

> Could you share the 20 task IDs and evaluation configs used for MineStudio Bench in HiSTEVE Table 1 and Appendix E.1, or point us to the exact release? We would like to reproduce your four groups of five tasks with three independent pass@1 trials per task. The simulator version, world and spawn setup, inventory and GUI initialization, prompts, seed policy, episode limits, success predicates and handling of environment failures would help us match your protocol. Thank you!

## 2. 找到有明确出处的 MCU Mini

[GameWAM 的 MINI_TASKS](https://github.com/yunncheng/GameWAM/blob/e3a3d29a1eef4bc1f51ec161652bcc158f908321/experiments/minecraft/utils/task_sets.py)给出有序清单。与 [GameScaling 的任务文件](https://github.com/THUSI-Lab/GameScaling/blob/e2a5c9ef4d0dbdecba58642662083adc0db18b51/evaluation/openha_minecraft/CrossAgent/STRL/data_processor/utils/task_list.json)比较，只有三个目标在映射时需要处理前缀，分别是 netherite_scrap、cooked_salmon、cooked_cod。GameWAM 使用 `smelt_item`，本地 OpenHA 使用 `craft_item`，核对实际分派后这三项确实执行熔炼。30 项各自只有一个本地记录，对应的 spawn JSON 条目内容逐项相等，包含 10 项采集、10 项战斗、7 项合成和 3 项熔炼。GameScaling 的文件与本地 OpenHA 的 CrossAgent/STRL 清单字节相同。详见[逐项映射](mini_mapping.csv)。

[OpenHA 预印本第 4.2 节](https://arxiv.org/html/2509.13347v1#S4.SS2)写明各类 10 项、每项超过 10 次，未由此确认逐项 ID。本地 CrossAgent 文件位于训练数据处理目录。[GameWAM 表 1](https://arxiv.org/html/2608.26200v1)写明 Mini 每任务 10 局、All 每任务 5 局，[GameScaling](https://github.com/THUSI-Lab/GameScaling/blob/e2a5c9ef4d0dbdecba58642662083adc0db18b51/evaluation/README.md)提供 30 项各 5 局、每局 600 步。相同任务清单不保证提示词、随机化和评分实现完全相同。

如果采用这个版本，建议写作 **MCU Mini（GameWAM 发布的任务集，沿用本项目 GROW 评测设置）**。正式评测前固定 30 × 10 个配对试次、独立的 reset 与推理种子、zero 难度和 600 步。显式指定 10 局，避免依赖作者启动脚本的默认值。保留本项目各任务固定世界和出生位置的约定，并说明与随机世界协议的差别。六模型共 1,800 局，不需要重新训练。此建议尚未改写原定的 OpenHA 官方清单要求。

### 回看现有 All 的三局数据

取上述 30 项在 zero All 中的每项 3 局。六个模型合计 540 局，全部通过 trial_id、任务、实际分派、重置及推理种子检查，无缺失。以下为描述性成功率，尚未执行正式 Mini 十局评测。RL 和 EC 分别等权平均两次 150 步训练结果，ecL 单列。

| 模型 | 采集 | 战斗 | GUI | 总体 |
|---|---:|---:|---:|---:|
| GROW | 93.3% | 80.0% | 63.3% | 78.9% |
| e4 | 93.3% | 70.0% | 53.3% | 72.2% |
| e4b | 90.0% | 83.3% | 76.7% | 83.3% |
| ec0 | 93.3% | 70.0% | 90.0% | 84.4% |
| ec1 | 96.7% | 90.0% | 83.3% | 90.0% |
| RL 150 平均 | 91.7% | 76.7% | 65.0% | 77.8% |
| EC 150 平均 | 95.0% | 80.0% | 86.7% | 87.2% |
| ecL 250 | 90.0% | 66.7% | 83.3% | 80.0% |

总体相差 17/180（+9.4 个百分点），其中 GUI 多成功 13 局，采集与战斗各多 2 局。每个训练种子对应的局数有限。这是同一份 All 的子集，不能当作独立重复实验。30 项中有 15 项在 506 项 RL 训练候选池内，池外也无法保证在全部预训练数据中未出现。[配对记录](mini_existing_all_3trials.csv) · [分项汇总](mini_existing_all_summary.csv)

## 3. 相关论文的评测和优先级

| 评测 | 论文和规模 | 适合回答的问题 |
|---|---|---|
| MCU All 与 Mini | [OpenHA](https://arxiv.org/html/2509.13347v1)、[3A-VLA](https://arxiv.org/html/2602.02212)、[GameWAM](https://arxiv.org/html/2608.26200v1)、[AcePlayer](https://arxiv.org/html/2612.11122)、[PRISM](https://arxiv.org/html/2612.01586)均报告 Mini 与 All。[GROW](https://arxiv.org/html/2605.20246v1)使用 800 余项，每项至少 3 局 | 优先保留 All 主表并补充有出处的 Mini。可借鉴 [CrossHA 的 FT](https://arxiv.org/html/2512.09706)，在相同试次数下报告至少一次成功的任务占比，与平均成功率和成功步数互补 |
| MineDojo-300 | [Player-1 附录 E](https://arxiv.org/html/2610.20584)用 200 战斗、100 采集，每项 8 局。[PRISM 附录 B](https://arxiv.org/html/2612.01586)使用同名、同规模评测，每项 3 局 | 优先做独立来源的 Minecraft 评测。没有 GUI，可检验增益能否扩展到战斗和采集。两篇的逐项配置、种子是否一致还未证实 |
| 其他 OpenHA 子集和版本 | [KPHarness](https://arxiv.org/html/2610.27417v1)的 MineExplorer 用 149 项。[Script2Play 的 all801](https://github.com/AssetTool-Labs/script2play-inference/blob/36b740d36e68b27670f31285fd699f354dedcac5/benchmarks/openha/suites/all801.json)列出 801 个不同名称，文件默认 2 局 | 当前 798 条记录对应 788 个名称，全部在该 801 清单内。差集精确等于本项目排除的 13 个 interact_block。保留本项目现有范围和重复项权重，在论文中披露 |
| HiSTEVE LongBench | [公开套件](https://github.com/Andytonglove/HiSTEVE-1.0/tree/13bb5f1605ece78f23f34be0b86173f831993a3a/experiments/longbench)包含 14 个终局目标、49 个隐藏诊断节点 | 适合长程规划实验。比较完整系统时要控制规划器和状态检测模块，当前低层策略研究优先级较低 |
| 跨游戏 | [GameScaling](https://github.com/THUSI-Lab/GameScaling/tree/e2a5c9ef4d0dbdecba58642662083adc0db18b51/evaluation)提供 ViZDoom、OmniGameArena、GameWorld。[Player-1](https://arxiv.org/html/2610.20584)也测 ViZDoom-10 和 GameWorld | 涉及新动作接口与迁移设定。若要主张跨游戏泛化再纳入 |

### MineDojo-300 已做的离线验证

对 [Player-1 固定任务集](https://github.com/TencentARC/Player-1/blob/be3ee399bb351d5a1b05ed8ad6af1dd727f57ff9/player1/evaluation/minestudio/minedojo_ported/data/minedojo_300.json)使用发布的加载器、试次生成器和计分器。从 1,581 项源目录解析到全部 300 个不同 ID。显式设置每项 8 局，每模型生成 2,400 组不重复的世界和任务种子对。针对每个任务的首个有效目标构造模拟事件，检查初始化前已有计数、计数不变、比目标少一次、刚好达标，300 项都通过。这些数据只检验了配置和计分。清单的 `paper_relationship.model_conditioned_selection` 为真，部分选题参考过模型结果，论文应披露，避免声称它是无偏留出集。

联调时要隔离 [Player-1 的 MineStudio 引擎适配](https://github.com/TencentARC/Player-1/tree/be3ee399bb351d5a1b05ed8ad6af1dd727f57ff9/player1/environments/minestudio)，先各跑一项战斗和采集。复核初始化后的目标击杀增量与库存增量、种子和超时。按原协议每局最多 1,000 个 50 毫秒游戏步。本项目一次推理最多输出 4 步，逐步计时和判终。正式报告应对任务等权，战斗和采集在总体中的权重为 2 比 1。六模型采用 8 局需 14,400 局，采用 3 局需 5,400 局。应在联调后根据实测吞吐估时。

[试次表（未执行）](minedojo300_trial_plan.csv) · [模拟计分检查](minedojo300_mock_checks.csv) · [公开版本及文件哈希](sources.json) · [仓库目录与配置证据](repo_evidence.json)

### 复核方法

在项目根目录运行[离线脚本](verify.py)。第一个参数指向按 owner/repo 结构放置的公开仓库缓存，版本及所需文件见 sources.json，第二个参数指定独立输出目录。需要安装 NumPy 的 Python 环境。脚本会先验证公开输入文件的哈希，再读取本地正式 All 的结果文件和 Player-1 的轻量计分模块。命令中的临时缓存可能随主机清理失效。

```bash
.venv-rl/bin/python -I -B outputs/analysis/ec_benchmark_audit_20261213/verify.py /tmp/mcvla/ec_public_protocols_20261213 /tmp/mcvla/ec_benchmark_recheck_20261213
```

