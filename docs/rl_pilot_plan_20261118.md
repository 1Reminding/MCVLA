# RL 试点方案（2026-11-18）

## 0. 为什么现在开始训练

片段级标签评估已经做到在当前条件下合理的程度（见 `phi_v2_20261118.md`、`human_audit_v1_results_20261118.md`）。Φ 以势函数塑形的方式使用，理论上不改变最优策略；它到底有没有用，最终要看训练效果。

## 1. 框架：基于 CrossAgent 的 MTRL（verl-agent）

位置（V2A 中的副本，只读参考）：`/mnt/liyang/xingqinghua/V2A/repos/OpenHA/CrossAgent/MTRL`。启动时会从官方仓库重新拉取一份干净的放进 `MCVLA/third_party`。

已有的部分：
- `agent_system/environments/env_package/minecraft/envs.py`：MineStudio 环境，每个环境是一个 Ray worker，支持按组并行（group_n）；
- `agent_system/environments/env_manager.py` 中的 `MinecraftEnvironmentManager`：多轮交互、历史管理；
- 训练器：GRPO、**GiGPO**、PPO、RLOO、DAPO；
- Minecraft 训练脚本：`examples/grpo_trainer/run_minecraft*.sh`。

需要改的部分：
1. **GROW 的输入输出**：按 GROW 的格式构造提示词（`jarvisvla/evaluate/agent_wrapper.py` 中的 `_build_llm_input`），并把模型输出的原始键鼠 token 解码成 4 步动作块（`_decode_output_ids`），替换 MTRL 中面向 OpenHA 文本动作的 projection。
2. **环境端在线计算 Φ**：worker 在每一步打开 voxels 和 mobs 查询，把 Φ 需要的状态和画面随 info 一起返回；一局结束后用 `mcvla.credit.phi` 计算 Φ 和阶段。实测开销小于环境步时间的 5%。
3. **我们的优势估计**：在 verl 的 advantage 计算处新增一个选项：
   - 结果优势：沿用 GROW 式（逐步折扣回报，全组归一化）；
   - 片段优势：ΔΦ 减去时间成本，在同一任务、同一阶段的片段之间归一化；
   - 合成：A = A_out + λ·A_seg，λ 先取较小值（例如 0.3），再做扫描。

## 2. 相关工作提醒：GiGPO

verl-agent 自带的 **GiGPO**（Group-in-Group Policy Optimization，arXiv 2505.10978）也是步级信用分配：它把不同轨迹中「完全相同的环境状态」上的动作放在一组比较。在文本环境（ALFWorld、WebShop）里状态会重复，所以可行；在 MC 的连续视觉状态里，完全相同的状态几乎不会出现。

我们的区别：
- 用基于游戏机制的**进度阶段**来对齐状态，而不是要求状态完全相同；
- 用**势函数差**作为步级信号，环路净奖励为 0，不改变最优策略。

**GiGPO 必须作为对照组。** 它在我们的设定下组会很小，预计接近普通 GRPO，这本身也是一个有说服力的实验点。

## 3. 试点实验设计

- 初始化：GROW 官方权重（与论文主表对齐）。
- 训练任务：16 个，覆盖四个任务族，从 audit 和探测中选「成功率在 20%–80% 之间」的任务，这样组内才有方差。另选 16 个未参与训练的任务做泛化测试。
- 对照组（同样的步数、组大小和交互预算）：
  1. GROW 式结果优势（逐步折扣，全组归一化）—— 主要基线；
  2. GiGPO；
  3. 结果优势 + Φ 片段优势（ours）。
- 指标：训练任务和测试任务的成功率、完成步数、学习曲线（成功率随交互步数的变化）。
- 规模：G=8，每轮 16 个任务 × 8 = 128 局。先跑 20–30 轮，观察趋势。

## 4. 执行步骤

1. 环境：先检查 MTRL 的依赖（verl、vllm、ray 的版本）能否复用 v2a-openha 环境；不行就新建一个干净的 conda 环境。
2. 跑通 MTRL 自带的 Minecraft 示例（OpenHA 权重，toy 配置），确认 rollout 和训练循环能正常工作。
3. 接入 GROW 的输入输出，用一个任务跑 1–2 轮做冒烟测试。
4. 接入 Φ 和新的优势估计。
5. 正式跑三组对照。

## 5. 并行进行（不阻塞训练）

- 全量基准评测：GROW 和 OpenHA 各跑 811 个任务 × 3 次，使用官方协议。这些结果用于论文的动机表格（按任务族给出置信区间）和我们自己协议下的基线。可以在训练间隙用空闲 GPU 跑。
