# Φ 标签强模型评审：执行规范（交给 Codex 在服务器上执行）

> 本文是给执行者（Codex）的完整说明。按顺序执行，**不要修改**评审提示词、抽查数据和判定阈值。遇到本文没有覆盖的情况，停下来记录，不要自行改方案。

## 0. 背景（一句话）

我们给 Minecraft 智能体轨迹的每个片段打了自动进度标签 Φ（推进 / 停滞 / 倒退）。现在请两个强模型在**看不到 Φ 标签**的情况下独立判断同一批片段，用它们的一致结果作为金标准，检验 Φ 的准确度。

## 1. 位置

| 内容 | 服务器路径 |
|---|---|
| 项目根目录（git 工作区，已是最新代码） | `/mnt/liyang/xingqinghua/MCVLA` |
| 抽查数据 | `outputs/audit_v3/`：`items.jsonl`（给评审的条目，不含标签）、`img/*.png`（每条一张「起点 \| 中点 \| 终点」三帧拼图）、`key.jsonl`（我们的 Φ 标签，**评审过程中不得读取或发给模型**） |
| 评审提示词 | `scripts/audit/prompt.py`（不得修改） |
| 评审脚本 | `scripts/audit/judge_api.py`（只用 Python 标准库，任何 python3 都能跑） |
| 汇总与判定脚本 | `scripts/audit/report.py`（金标准规则和合格线已写在文件开头，不得修改） |

先确认代码版本：`cd /mnt/liyang/xingqinghua/MCVLA && git log -1 --oneline`，把输出记进运行日志。

## 2. 凭据与网关

- API key **只能通过环境变量传入**，不要写进任何文件、命令历史以外的地方，也不要打印：
  ```bash
  read -rsp 'API Key: ' CIYUAN_API_KEY; printf '\n'; export CIYUAN_API_KEY
  ```
- 网关地址用 `CIYUAN_BASE_URL` 指定。服务器能直连就用默认值 `http://10.40.1.215:4407/v1`；需要 SSH 转发时，例如：
  ```bash
  export CIYUAN_BASE_URL=http://127.0.0.1:14407/v1
  ```
- 连通性检查（应返回 200）：
  ```bash
  curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $CIYUAN_API_KEY" "${CIYUAN_BASE_URL:-http://10.40.1.215:4407/v1}/models"
  ```

## 3. 模型

| 角色 | 模型 ID | 用途 |
|---|---|---|
| 主评审 1 | `ciyuan/gpt-6.1-sol` | 全部条目 |
| 主评审 2 | `ciyuan/claude-opus-5-5` | 全部条目 |
| 第三方裁决 | `ciyuan/claude-opus-5` | 只评两个主评审不一致的条目 |

不要换成其他模型（尤其不要用 qwen 系列）。如果某个模型不可用，停下来记录，不要替换。

## 4. 执行步骤

所有命令都在项目根目录下执行：`cd /mnt/liyang/xingqinghua/MCVLA`。

**4.1 冒烟测试（各 3 条）**
```bash
python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/gpt-6.1-sol --limit 3 --workers 1
python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/claude-opus-5-5 --limit 3 --workers 1
```
检查 `outputs/audit_v3/judge_gpt-6_1-sol.jsonl` 和 `judge_claude-opus-5-5.jsonl`：每行的 `label` 应为 `PROGRESS` / `NO_CHANGE` / `REGRESS` 之一，`raw` 里是模型原始回复。如果 `label` 是 null，看 `reason` 和 `raw` 排查。常见原因：网关地址、key、模型名、图片过大。如果某个模型一直返回 `http 400`，先加 `--no-max-tokens` 再试一次（个别模型不接受 `max_completion_tokens`），并在运行日志里注明。冒烟测试的结果会保留，正式运行会自动跳过它们。

**4.2 正式运行（两个主评审，全部条目）**
```bash
python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/gpt-6.1-sol --workers 6
python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/claude-opus-5-5 --workers 6
```
- 两条命令可以在两个终端里同时跑。如果网关限流（日志里大量 `http 429`），把 `--workers` 降到 2–3。
- **重复执行同一条命令，直到没有失败条目**。脚本只会重试没有拿到有效标签的条目。检查方法：
  ```bash
  python3 - <<'EOF'
  import json
  for f in ["judge_gpt-6_1-sol.jsonl", "judge_claude-opus-5-5.jsonl"]:
      last = {j["id"]: j for j in map(json.loads, open("outputs/audit_v3/" + f))}
      bad = [i for i, j in last.items() if j.get("label") not in ("PROGRESS", "NO_CHANGE", "REGRESS")]
      print(f, "answered", len(last), "invalid", len(bad))
  EOF
  ```
  目标：两个文件都覆盖 `items.jsonl` 里的全部条目，无效数为 0。如果有条目反复失败（例如模型拒答），重试 3 轮后保留现状，在运行日志里列出这些条目的 id 和原因。

**4.3 第三方裁决（只评不一致的条目）**
```bash
python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/claude-opus-5 --workers 6 \
    --only-disagree judge_gpt-6_1-sol.jsonl judge_claude-opus-5-5.jsonl
```
同样重复执行直到无效数为 0。

**4.4 汇总与判定**
```bash
python3 scripts/audit/report.py outputs/audit_v3 \
    --judges judge_gpt-6_1-sol.jsonl judge_claude-opus-5-5.jsonl \
    --tiebreak judge_claude-opus-5.jsonl
```
会生成 `outputs/audit_v3/report.json`、`report.md`、`disagreements.jsonl`。

**4.5 运行日志**

在 `outputs/audit_v3/RUN_LOG.md` 里写明：
- 代码版本（`git log -1 --oneline`）；
- 使用的网关地址（不要写 key）；
- 每个模型的开始和结束时间、条目数、失败和重试情况、拒答条目；
- 4.4 的终端输出（结论部分）；
- 任何偏离本文的操作及原因。

**可选：离线自检**（不花钱、不需要 key，用来确认脚本本身没问题）：
```bash
T=/tmp/mcvla_audit_test; rm -rf $T; mkdir -p $T; cp outputs/audit_v3/items.jsonl outputs/audit_v3/key.jsonl $T/; ln -s $PWD/outputs/audit_v3/img $T/img
python3 scripts/audit/mock_gateway.py --port 18999 --fail-rate 0.1 &
CIYUAN_BASE_URL=http://127.0.0.1:18999/v1 CIYUAN_API_KEY=dummy python3 scripts/audit/judge_api.py --audit $T --model ciyuan/gpt-6.1-sol --limit 20
kill %1
```
假网关返回的标签是随机的，只用于检验流程，结果不能用于分析，不要写进正式目录。

## 5. 不要做的事

- 不要读取 `key.jsonl`，也不要把其中任何内容放进提示词。
- 不要修改 `prompt.py`、`items.jsonl`、`img/`、`key.jsonl`、`report.py` 中的阈值和金标准规则。
- 不要在仓库里提交或保存 API key。完成后可以 `unset CIYUAN_API_KEY`。
- 不要删除评审结果文件（重跑依赖它们续跑）。

## 6. 完成标准

`outputs/audit_v3/` 下有：`judge_gpt-6_1-sol.jsonl`、`judge_claude-opus-5-5.jsonl`、`judge_claude-opus-5.jsonl`、`report.json`、`report.md`、`disagreements.jsonl`、`RUN_LOG.md`。完成后告诉用户即可，后续由 Claude 读取这些文件做分析。

---

## 附：判定方式（供结果解读，执行者无需操作）

抽查集分两部分（`key.jsonl` 的 `part` 字段）：
- **A 部分（分层）**：按「任务族 × Φ 标签」各抽 25 个（战斗「倒退」类总共只有 4 个），用来估计 **Φ 每种标签的精确率**：Φ 说是推进时，有多大比例真的是推进。
- **B 部分（自然分布）**：每个任务族在族内按自然分布随机抽 60 个，用来估计 **整体一致率** 和 **召回率**：真实发生的推进里，Φ 识别出了多少。

两部分互不重复，每条轨迹最多贡献 2 个片段（共约 500 条，来自约 280 条轨迹、80 多个任务）。

**金标准**：两个主评审一致 → 采用；不一致 → 三方多数票；仍无多数 → 记为模糊，不计入。

**判定标准**（都在金标准上计算，事先定好）：

| 项目 | 合格线 |
|---|---|
| 两主评审之间「推进 vs 非推进」κ | ≥ 0.60 可信；0.40–0.60 需人工裁决一部分；< 0.40 说明任务本身太模糊 |
| B：推进 vs 非推进 准确率 / κ | ≥ 0.80 / ≥ 0.60 |
| B：真实推进的召回率 | ≥ 0.70 |
| A：Φ=推进 的精确率 | ≥ 0.80 |
| A：Φ=停滞 的精确率 | ≥ 0.80 |
| A：Φ=倒退 的精确率 | ≥ 0.60 |

`disagreements.jsonl` 列出两个主评审一致、但和 Φ 不同的条目，用来人工复查 Φ 的系统性错误。
