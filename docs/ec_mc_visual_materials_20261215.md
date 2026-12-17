# Minecraft 论文画面与评测动作回放

GitHub 收录[精选案例、生成脚本与核验记录](../outputs/analysis/ec_mc_materials_20261215/)。下载仓库后可在本地浏览选片页。

- [中文选片页](../outputs/analysis/ec_mc_materials_20261215/MC_frames/index.html)支持按任务、种子、结局和素材来源筛选。用浏览器打开，无需服务器。
- [论文跨栏图](../outputs/analysis/ec_mc_materials_20261215/MC_frames/pdf/Paper.pdf) · [可编辑版本](../outputs/analysis/ec_mc_materials_20261215/MC_frames/Paper.pptx) · [英文图注](../outputs/analysis/ec_mc_materials_20261215/MC_frames/figure.tex)
- [31 页图册](../outputs/analysis/ec_mc_materials_20261215/MC_frames/MC_comparisons.pdf) · [可编辑图册](../outputs/analysis/ec_mc_materials_20261215/MC_frames/MC_comparisons.pptx) · [选图说明与论文链接](../outputs/analysis/ec_mc_materials_20261215/MC_frames/README.md)
- [精选素材目录](../outputs/analysis/ec_mc_materials_20261215/MC_frames/)含 463 张不同的 JPEG、图册、单页预览、索引和核验记录。原始 MC_frames.zip 和 MC_sequences.zip 仅留在服务器。后者含 6,711 张观测、步数与哈希，重新选帧或执行完整序列校验时需另取。

## 对照口径

从 [论文主线](paper_story_20261215.md)、[补测与证据复核](ec_paper_followup_20261215.md)和[双序列分析](../outputs/analysis/ec_transfer_audit_20261215/README.md)确定选片问题。素材均按差异有意挑选，不能用来估计总体增益。

**MCU All zero 评测动作回放**。原始记录为 outputs/eval/ec_phase2_all 下的 results.jsonl 与 requests.jsonl。在项目原有 MineStudio 中，用 CPU 按原始顺序回放模型输出。对 11 对试次与训练序列组合进行核对，其中 4 对双方均通过，保留 R01 附魔台、R02 烤马铃薯、R03 白色带釉陶瓦、R04 工作台。其他组合的偏差列在[核验表](../outputs/analysis/ec_mc_materials_20261215/MC_frames/replay_checks.csv)。回放记录匹配不等于像素匹配。R02 使用 e4b 与 ec1 的 MCU 试次 0223_r1，不能标成开发集同名任务的原帧。E01 补齐这四个任务的其他试次，E02 给出开发集烤马铃薯和 MCU 的重复成功统计。

**训练原帧**。S、C、M、B 分别为熔炼、合成、采集和战斗。23 对都来自序列 1 的 e4b 与 ec1 训练阶段。G01 单列熟鲑鱼训练组全部八次尝试，包含 S03 和 S04。具体轮次、环境号、种子、判定、初态和文件哈希见[逐帧索引](../outputs/analysis/ec_mc_materials_20261215/MC_frames/frames.csv)。

## 离线复核

[配对](../outputs/analysis/ec_mc_materials_20261215/inventory.py)、[回放](../outputs/analysis/ec_mc_materials_20261215/replay.py)、[筛选](../outputs/analysis/ec_mc_materials_20261215/collect.py)、[排版](../outputs/analysis/ec_mc_materials_20261215/figures.py)与[一致性检查](../outputs/analysis/ec_mc_materials_20261215/validate.py)均位于单独的素材目录中。没有修改训练、评测、已有汇总文件或模型权重。

在 MC_frames 目录可执行 `sha256sum -c SHA256SUMS`。两个归档的独立摘要见 [archives.sha256](../outputs/analysis/ec_mc_materials_20261215/archives.sha256)。
