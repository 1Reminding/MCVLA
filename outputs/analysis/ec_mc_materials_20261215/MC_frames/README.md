# Minecraft 对照图与原始观测

建议从[中文选片页](index.html)开始。可按编号、任务、来源和结局筛选。点卡片后用左右键切换三个配对时点和各自终局。点大图可查看完整画面，展开“更多原始尺寸关键帧”可取备选时点。图册与 PPT 的时间列用实际环境步数。最后一列用各自的终局步数，读图时请与前三列分开。

[论文拼图](pdf/Paper.pdf) · [可编辑拼图](Paper.pptx) · [LaTeX 图注](figure.tex) · [31 页图册](MC_comparisons.pdf) · [可编辑图册](MC_comparisons.pptx) · [选片索引](cases.csv) · [逐帧出处](frames.csv)

## 优先用哪张

| 位置 | 建议图 | 画面能说明什么 |
|---|---|---|
| 正文跨栏 | [Paper](pdf/Paper.pdf) | 并排看收取产物、装入燃料、选择配方三种不同的操作。图中三个任务均来自 MCU All zero 已记录动作的回放。 |
| 引言或定性分析 | [R02 烤马铃薯](pdf/R02.pdf) | 同一试次第 280 步，普通 RL 只放了煤，EC 已有成品。普通 RL 到第 600 步也烤好了，但产物留在输出格。EC 第 286 步已经放入快捷栏。要区分可见的中间进度与任务成功。 |
| 多次成功 | [E01 三局结果](pdf/E01.pdf) · [E02 重复成功](pdf/E02.pdf) | E01 在同任务同模型下补回其他两局。E02 上部另取开发集，包含 RL 赢而 EC 输的试次。下部用三局都有效的 797 条 MCU 配置，三类宏平均后再平均两次训练，3/3 从 45.93% 到 53.65%，至少 1/3 从 81.70% 到 83.06%。 |
| 熔炼与合成 | [R03 白色带釉陶瓦](pdf/R03.pdf) · [R01 附魔台](pdf/R01.pdf) · [R04 工作台](pdf/R04.pdf) | 分别看燃料格、胸甲和附魔台的材料排列、四块木板及输出格。R03 在两条训练序列中都是 RL 0/3、EC 3/3，见[完整试次表](MCU_all_repeats.csv)。 |
| 训练行为 | [S01 浅蓝色带釉陶瓦](pdf/S01.pdf) · [S07 熟鸡肉](pdf/S07.pdf) | S01 普通 RL 转到合成界面，EC 烧出陶瓦。S07 方向相反，EC 也会离开熔炉。能描述行为，不能仅凭截图解释机制。 |
| 同开局多次尝试 | [G01 熟鲑鱼](pdf/G01.pdf) · [S03](pdf/S03.pdf) · [S04](pdf/S04.pdf) | 同一训练组完整 8 对末帧，普通 RL 5/8，EC 8/8。S03 为第 53 号环境，S04 为第 52 号环境。8 次采样共用重置种子，不能当作 8 个独立世界。 |
| 效率 | [S02 下界石英](pdf/S02.pdf) · [C04 玻璃板](pdf/C04.pdf) | 两侧都成功。石英 568 步与 239 步，玻璃板 588 步与 42 步。刻意挑选了差异较大的个例，平均效果另查正式统计。 |
| 醒目的室外场景 | [B01 哞菇](pdf/B01.pdf) · [B02 尸壳](pdf/B02.pdf) · [M04 滨菊](pdf/M04.pdf) | 红色蘑菇与哞菇、落日与夜色、花丛与海岸。B01 只能说两侧视野不同，无法从画面断言模型把哞菇误认成了蘑菇。 |
| 局限 | [M01](pdf/M01.pdf) · [M02](pdf/M02.pdf) · [M03](pdf/M03.pdf) · [M05](pdf/M05.pdf) | M01、M02 都找青色床，开局与装备不同，一组 EC 更快，一组只有普通 RL 成功。M03、M05 双方都超时。 |

## 画面与评测怎么对应

- **R 组**使用 MCU / OpenHA All zero，第 150 次更新后固定检查点的正式动作记录。R02 对应序列 1 的 e4b 与 ec1，其余对应序列 0 的 e4 与 ec0。均为 CPU 重渲染，以原请求顺序输入存档动作。没有调用策略生成新动作，也没有增加正式试次。每对共享配置、重置种子和初态摘要，正式推理请求按原始种子核对。原评测没有存屏幕像素，不能声称像素级复现。R02 目标在本轮追加训练池外，不代表基座从未见过。
- **回放筛选**从 11 对训练序列与试次组合中选出 4 对。每组两侧都要求动作、初态、步数、终止原因、成功判定、阶段序列、里程碑、界面诊断和进度序列与记录相符。被排除的包括同一烤马铃薯试次的另一对模型。其中 ec0 未复现成功，未出图。各次回放的检查字段见 [replay_checks.csv](replay_checks.csv) 与 [checks](checks/)。4/11 是素材筛选结果，不能用作模型成功率或环境复现率估计。配图只展示状态，与相同题目的开发集试次可能使用不同种子。
- **S、C、M、B 和 G 组**取自训练序列 1。普通 RL 为 e4b，EC 为 ec1 的对应阶段。训练中策略随轮次改变。用任务、轮次、环境号、配置哈希、重置种子和初态摘要配对，排除基础设施异常、未纳入更新以及尚未做过首次巩固的组。9,600 对计划位置中有 7,349 对通过这项预筛。入选帧再次核对元数据与文件字节。初态摘要相同仍可能有粒子、光照、地形加载或其他视觉差异。
- **取样**共 27 对案例，含熔炼 10、合成 7、采集 5、战斗 5。仅 EC 成功 16 对，双方成功 7 对，仅普通 RL 成功 2 对，双方失败 2 对。按视觉差异和解释价值事后选例，不能据此推断比例。全部战斗与采集截图都来自训练，不能用于标称 MineDojo-300 成绩。G01 另列整组，和 S03、S04 有两对重叠。
- **文件**在 [frames](frames/) 内，保留 640 × 360 JPEG 全帧。主索引有 451 张，G01 单列 16 张，4 张与 S03、S04 完全相同，合计 463 张不同 JPEG。图册中 GUI 使用可撤销的视口放大，在 PPT 中可以恢复原图范围。图片未生成补帧，未改动游戏内物品、界面和状态。PNG 是文档页面预览，投稿建议优先取 PDF。
- **完整观测序列**另包为 MC_sequences.zip，共 6,711 帧，含 27 组成对案例及 G01 余下 6 对。按推理观测边界存帧，每轮最多四个环境步。t 为观测序号，s 取自 turn_ends 的实际步数。序列并非每个游戏步都有截图。序列包内的 sequence_index.csv 和本包 frames.csv 均提供相对于项目根目录的来源路径与 SHA-256。

## 可直接调整的英文图注

**Paper**  Matched action replays from MCU All. At step 280, EC has produced a baked potato while the RL furnace contains only fuel. By the end of the episode, the RL output remains in the furnace, whereas EC has collected the item. The other panels show differences in fuel loading and recipe selection. We re-rendered recorded actions in MineStudio and verified each replay against the evaluation logs. The end views show each policy's own stopping step.

**G01**  Terminal observations from all eight paired samples of a single cooked-salmon training group. The RL and EC runs complete five and eight attempts, respectively. Each column uses the same environment index across runs. All columns share one reset seed.

**M02**  A counterexample from training. RL completes the cyan-bed task in 51 environment steps. EC leaves the room and reaches the 600-step limit. The pair illustrates a failure mode in collection tasks.

## 论文呈现参考

- [GROW，附录 F，图 6–7](https://arxiv.org/html/2605.20246v1)把任务分成若干可见的决策阶段。图 7 的石铲案例从工作台进入配方选择再到合成。这里把同一步两行对齐，并把判定结果单列。
- [MineDreamer，图 7，PDF 第 12 页](https://arxiv.org/pdf/2403.12037#page=12)以每行一个指令、列间对照不同视觉结果。本文借用并排对照形式。该文展示想象画面，本素材包用游戏观测和已核验的动作回放。
- [MineDreamer 项目演示](https://sites.google.com/view/minedreamer/main)把分步任务的切换时点与总步数一起给出。这里保留原始步数、相同时点及终局。
- [When Action History Overrides Vision，图 1，PDF 第 2 页](https://arxiv.org/pdf/2612.05412#page=2)将转折前后画面与量化结果配合。这里把案例与 E01 和 E02 放在一起，方便读者对照样例和全量结果。

以上链接用于核对论文图注、比较方式和展示结构。本地素材均来自本项目，无外部论文截图。

