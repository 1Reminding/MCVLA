# MCVLA：Minecraft 开放世界 VLA Agent 算法研究

目标：一个月内做出一个可训练的算法创新（不做 training-free），并在 OpenHA / MineStudio 等常用 benchmark 上取得提升。投稿目标是 ACL 或 ICML。

## 同步方式

- 本地：`C:\Xing\USTC\MC`（git 仓库，分支 `main`）
- 远端：`huawei2:/mnt/liyang/xingqinghua/MCVLA`（git 工作区，允许直接接收 push）
- 本地改完代码后运行 `bash tools/sync.sh "提交说明"`，脚本会先提交，再推送到远端，远端工作区随之更新。
- 只有代码、配置和文档进 git。权重、数据和实验输出放在远端的 `assets/`、`outputs/`、`runs/` 下，这些目录已写进 `.gitignore`。

## 目录

| 目录 | 内容 |
|---|---|
| `docs/` | 调研、实验计划和结论 |
| `src/` | 算法实现 |
| `scripts/` | 训练和评测入口 |
| `configs/` | 实验配置 |
| `tools/` | 同步等工具脚本 |
| `paper/` | 本地论文 PDF，不进 git |
| `assets/`（仅远端） | 指向已下载权重的软链接，不复制大文件 |

## 与旧 V2A 目录的关系

`/mnt/liyang/xingqinghua/V2A` 里有大量失败或中途停掉的实验，结论一律不沿用。新项目只复用其中已下载的模型权重（通过软链接，只读使用）。基线代码（OpenHA、MineStudio、MCU 等）之后从官方仓库重新拉取干净版本，不使用 V2A 中改过的副本。

## 入口

- [领域调研（2026-11-17）](docs/survey_20261117.md)
- [信用分配设计 v1（当前方案）](docs/credit_design_v1_20261117.md)
- [数据设计草案 v0（已被 v1 部分取代）](docs/credit_data_design_20261117.md)
- [info 探测结果](docs/probe_findings_20261117.md)
- [Φ 标注与动机统计 v2（399 条，当前版本）](docs/phi_motivation_v2_20261117.md)
- [Φ 三项小修与标签抽查](docs/phi_fixes_audit_20261117.md)
- [强模型评审执行规范（给 Codex）](docs/audit_runbook_codex.md)
- [强模型评审结果 audit_v3（Φ v1 未达标，问题清单）](docs/audit_v3_results_20261118.md)
- [Φ v2：修复与留出测试集评估](docs/phi_v2_20261118.md)
- [人工标注说明（60 条）](docs/human_labeling_guide.md)
- [人工标注结果与决定：转向 RL 训练](docs/human_audit_v1_results_20261118.md)
- [RL 试点方案（基于 CrossAgent MTRL / verl-agent）](docs/rl_pilot_plan_20261118.md)
- [Φ 标注与动机统计 v1](docs/phi_motivation_v1_20261117.md)
