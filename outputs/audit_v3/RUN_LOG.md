# Audit v3 运行日志

## 当前状态

已完成全部执行步骤。两个主评审各 518/518 有效，第三方裁决仅覆盖全部 139 条分歧且 139/139 有效；最终无失败、缺失或拒答条目。七个要求的交付文件均已生成。报告判定 Φ 未达标；两主评审二分类 κ=0.56，处于需部分人工裁决的区间。

- 日志记录时间：2026-11-17T23:36:44-08:00（America/Los_Angeles）。
- 项目：`/mnt/liyang/xingqinghua/MCVLA`。
- 执行规范：`docs/audit_runbook_codex.md`。
- 完整提交：`2e776126389ea76973c192bb9f23dab0e6630e51`。
- `git log -1 --oneline`：

```text
2e77612 judge_api: --no-max-tokens; runbook troubleshooting and offline self-check
```

## 前置检查（第一次）

- `items.jsonl`：518 条，518 个唯一 ID。
- 条目字段：`actions`, `gui`, `id`, `image`, `n_steps`, `seconds`, `task`。
- 全部 518 张引用图片存在，共 150347305 字节。
- 初始目录仅有 `img/`、`items.jsonl`、`key.jsonl`，没有既有评审结果。
- `git diff --name-only HEAD` 为空；初始 `git status --short` 仅有预先存在的未跟踪目录 `logs/`。
- 未读取 `key.jsonl`；未修改评审提示词、抽查数据、图片、脚本、判定阈值或金标准规则。

## 凭据与网关检查（第一次）

- 当前执行环境未设置非空 `CIYUAN_API_KEY`；未使用文件凭据，未打印或保存密钥。
- `CIYUAN_BASE_URL` 未配置，采用规范默认网关：`http://[internal-host]:4407/v1`。
- 环境无已配置的代理协议。
- 2026-11-17 23:35:12 -08:00（2026-11-18 07:35:12 UTC）：向上述网关的 `/models` 发出无认证 GET 探测。因密钥缺失，该探测仅用于检查网络可达性，不属于认证成功验证。
- GET 结果：20.02 秒后超时，`<urlopen error timed out>`；未收到 HTTP 状态码。
- 后续对同一地址 `[internal-host]:4407` 做一次直接 TCP 连接检查：5.00 秒后超时，`timed out`。
- 未调用 `/chat/completions`，未向网关发送评审条目或图片，未验证任何模型的可用性。

## 模型执行记录（第一次前置检查时，最终记录见文末）

| 模型 | 角色 | 开始时间 | 结束时间 | 已评条目 | 失败条目 | 重试 | 拒答 |
|---|---|---|---|---|---:|---|---|
| `ciyuan/gpt-6.1-sol` | 主评审 1，目标 518 条 | 未启动 | 未启动 | 0 | 不适用（尚未请求） | 0 轮 | 未测试 |
| `ciyuan/claude-opus-5-5` | 主评审 2，目标 518 条 | 未启动 | 未启动 | 0 | 不适用（尚未请求） | 0 轮 | 未测试 |
| `ciyuan/claude-opus-5` | 仅裁决主评审分歧 | 未启动 | 未启动 | 0 | 不适用（尚未请求） | 0 轮 | 未测试 |

尚未启动第 4.1 步冒烟测试、第 4.2 步全量评审和第 4.3 步第三方裁决。未生成或删除任何评审结果文件。

## 汇总与判定

第 4.4 步未执行，无终端结论输出。`report.json`、`report.md`、`disagreements.jsonl` 尚未生成。

## 执行差异与原因

1. 当前默认隔离执行环境无法启动，报错 `bwrap: Creating new namespace failed: nesting depth or /proc/sys/user/max_*_namespaces exceeded (ENOSPC)`。后续检查通过执行工具的审批模式完成。
2. 由于缺少环境变量凭据，无法运行规范中的带认证 `curl` 检查。仅使用 Python 标准库对相同 `/models` 地址做带 20 秒超时的无认证可达性探测，并做一次 5 秒 TCP 检查，未更换网关或模型。
3. 按规范保留当前状态并记录阻塞，等待凭据和网络恢复。未创建虚假评审结果或空报告。

## 恢复后的下一步

先重新检查环境变量和 `/models` 认证响应（期望 HTTP 200），再按规范依次执行两个主评审各 3 条冒烟测试、全量评审、必要重试、仅分歧条目的第三方裁决和报告生成，并继续补充本日志。


## 第二次检查：用户提供 API 文件夹

记录时间：2026-11-17T23:40:13-08:00（America/Los_Angeles）。

- 用户说明已放入 `API/`，并授权查看其中的密钥和使用方案。
- 确认 `API/APIKEY.md` 与 `API/api-usage.md` 均被 Git 忽略。未创建、复制或修改凭据文件；未输出密钥。
- 在测试进程内将文件凭据载入 `CIYUAN_API_KEY` 环境变量，再用于认证请求；后续评审程序也将只通过环境变量接收凭据。
- `API/api-usage.md` 记载此前通过 `http://127.0.0.1:14407/v1` 的 SSH 转发成功调用，但未提供建立转发的跳板机地址或 SSH 命令。
- 认证探测开始时间：2026-11-17 23:38:45 -08:00（2026-11-18 07:38:45 UTC）。

| 目标 | 请求 | 结果 | 耗时 |
|---|---|---|---|
| `http://[internal-host]:4407/v1` | 带认证的 `GET /models` | 超时，未收到 HTTP 状态码 | 15.08 秒 |
| `http://127.0.0.1:14407/v1` | 带认证的 `GET /models` | `[Errno 111] Connection refused`，未收到 HTTP 状态码 | 0.06 秒 |

- 执行主机：`[compute-node]`。
- 当前用户没有 `~/.ssh/config`；项目现有连接说明未提供可用于恢复转发的跳板机配置。
- 已请求用户提供之前成功使用的 SSH 转发命令、跳板机地址或当前可访问的 `CIYUAN_BASE_URL`，明确无需提供密码或密钥。
- 没有调用任何评审模型，未发送样本或图片，未生成评审结果或报告，三个模型的已评条目仍为 0。
- 代码仍为 `2e77612`。没有修改评审代码、提示词、数据、阈值或金标准规则，没有读取 `key.jsonl`。


## 第三次检查：确认转发目标与执行主机不一致

记录时间：2026-11-17T23:43:21-08:00（America/Los_Angeles）。

- 用户表示已运行截图中的命令：`ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:14407:[internal-host]:4407 huawei3`。
- 2026-11-17 23:41:52 -08:00，重新使用进程环境变量中的凭据请求 `http://127.0.0.1:14407/v1/models`：0.02 秒后返回连接错误 `[Errno 111] Connection refused`，未收到 HTTP 状态码。
- 检查 `/proc/net/tcp` 和 `/proc/net/tcp6`：当前执行环境没有监听 14407 端口。
- 通过应用项目配置确认当前工作区 `/mnt/liyang/xingqinghua/V2A` 关联主机为 `huawei2`。当前执行主机地址为 `[internal-host]`，主机名为 `[compute-node]`。
- 原因：用户建立的反向转发落在 huawei3，当前评审进程运行在 huawei2，因此当前主机的回环地址没有对应转发。
- 已请用户在能访问内网网关的电脑上另开终端，运行以下命令并保持连接；无需停止到 huawei3 的原有转发：

```bash
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:14407:[internal-host]:4407 huawei2
```

- 后续评审仍使用规范中的 `CIYUAN_BASE_URL=http://127.0.0.1:14407/v1`，不修改评审代码或方案。
- 所有模型调用仍未开始，未读取 `key.jsonl`，未生成或删除评审结果。


## 第四次检查：用户已启动到 huawei2 的反向转发

```json
{
  "base_url": "http://127.0.0.1:14407/v1",
  "started_at": "2026-11-17T23:44:49-08:00",
  "authenticated": true,
  "http_status": 200,
  "requested_models_found": [
    "ciyuan/claude-opus-5",
    "ciyuan/claude-opus-5-5",
    "ciyuan/gpt-6.1-sol"
  ],
  "requested_models_missing_from_listing": [],
  "elapsed_seconds": 0.36
}
```


## 4.1 冒烟测试：主评审 1（首次）

- 开始时间：2026-11-17T23:45:43-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据传递：仅子进程环境变量。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/gpt-6.1-sol --limit 3 --workers 1`

- 结束时间：2026-11-17T23:47:29-08:00
- 退出码：1

```json
{
  "model": "ciyuan/gpt-6.1-sol",
  "phase": "4.1 冒烟测试：主评审 1（首次）",
  "started_at": "2026-11-17T23:45:43-08:00",
  "ended_at": "2026-11-17T23:47:29-08:00",
  "exit_code": 1,
  "records": 2,
  "answered": 2,
  "valid": 2,
  "invalid": [],
  "response_checks": [
    {
      "id": "a000",
      "label": "NO_CHANGE",
      "raw_chars": 129
    },
    {
      "id": "a001",
      "label": "PROGRESS",
      "raw_chars": 135
    }
  ]
}
```

终端输出：
```text
3 items to judge with ciyuan/gpt-6.1-sol via http://127.0.0.1:14407/v1
a000 NO_CHANGE
a001 PROGRESS
Traceback (most recent call last):
  File "/mnt/liyang/xingqinghua/MCVLA/scripts/audit/judge_api.py", line 119, in <module>
    main()
  File "/mnt/liyang/xingqinghua/MCVLA/scripts/audit/judge_api.py", line 115, in main
    list(ex.map(work, todo))
  File "/usr/lib/python3.12/concurrent/futures/_base.py", line 619, in result_iterator
    yield _result_or_cancel(fs.pop())
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/concurrent/futures/_base.py", line 317, in _result_or_cancel
    return fut.result(timeout)
           ^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/concurrent/futures/_base.py", line 456, in result
    return self.__get_result()
           ^^^^^^^^^^^^^^^^^^^
  File "/usr/lib/python3.12/concurrent/futures/_base.py", line 401, in __get_result
    raise self._exception
  File "/usr/lib/python3.12/concurrent/futures/thread.py", line 58, in run
    result = self.fn(*self.args, **self.kwargs)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/mnt/liyang/xingqinghua/MCVLA/scripts/audit/judge_api.py", line 107, in work
    if ans is None:
       ^^^
UnboundLocalError: cannot access local variable 'ans' where it is not associated with a value

```


## 冒烟测试中断：未初始化的错误处理变量

- 记录时间：2026-11-17T23:49:02-08:00。
- GPT 有效结果已保留：`a000`、`a001`；对应 raw 非空。
- 原始脚本在 HTTP 400/401/403/404 分支会提前跳出重试循环，此时 `ans` 可能尚未赋值；后面的 `if ans is None` 触发 UnboundLocalError。
- 本次原始 HTTP 状态没有被保存，不能据此断定具体状态或模型不可用。
- 原错误已在完全离线的临时目录中复现；拟议的一行修复通过 8 个离线分支检查（400/401/403/404、429 耗尽、连接超时耗尽、429 后成功、首次成功）。没有模型调用，不涉及正式样本答案。
- 拟议补丁仅在循环前增加 `raw, ans = None, None`，位于 `/tmp/mcvla_audit_unboundlocal.patch`；尚未应用到项目。
- 此补丁不改变请求内容、模型、重试次数、提示词、抽查数据、阈值或金标准。
- 等待用户决定是否应用补丁并继续；原始评审结果未删除，`key.jsonl` 未读取。

```diff
--- a/scripts/audit/judge_api.py
+++ b/scripts/audit/judge_api.py
@@ -90,6 +90,7 @@
         b64 = base64.b64encode(open(root / it["image"], "rb").read()).decode("ascii")
         text = build_prompt(it)
         last = None
+        raw, ans = None, None
         for attempt in range(4):
             try:
                 raw = call(base, key, a.model, b64, text, max_tokens=not a.no_max_tokens)
```


## 用户授权的最小错误处理修复

- 应用时间：2026-11-18T00:02:03-08:00。
- 用户明确授权：允许修复并继续评审。
- 修改：仅在 `scripts/audit/judge_api.py` 重试循环前增加 `raw, ans = None, None`。
- 基础代码版本仍为 `2e77612`，本次有上述一行未提交修复。离线 8 项分支检查已在应用前通过。
- 未修改提示词、请求参数、重试次数、抽查数据、图片、判定阈值或金标准规则。
- GPT 冒烟测试按原命令再次执行；脚本的 `--limit 3` 取接下来 3 条未完成项，已有 2 条会自动跳过，因此此轮成功后将累计最多 5 条有效结果，并纳入正式评审。
- 仅为凭据注入和时间/输出记录使用 `/tmp/mcvla_audit_phase_20261118.py` 包装调用，实际评审命令和逻辑仍由项目原脚本执行。


## 4.1 GPT 冒烟测试：修复后续跑

- 模型：`ciyuan/gpt-6.1-sol`
- 开始时间：2026-11-18T00:02:03-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据：仅通过子进程环境变量传入。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/gpt-6.1-sol --limit 3 --workers 1`
- 执行前已有记录数：2

### 阶段结束：4.1 GPT 冒烟测试：修复后续跑 / ciyuan/gpt-6.1-sol

```json
{
  "stage": "4.1 GPT 冒烟测试：修复后续跑",
  "model": "ciyuan/gpt-6.1-sol",
  "started_at": "2026-11-18T00:02:03-08:00",
  "ended_at": "2026-11-18T00:02:34-08:00",
  "exit_code": 0,
  "target_scope": 518,
  "records_total": 5,
  "records_added": 3,
  "answered_total": 5,
  "valid_in_scope": 5,
  "missing_ids": [
    "a005",
    "a006",
    "a007",
    "a008",
    "a009",
    "a010",
    "a011",
    "a012",
    "a013",
    "a014",
    "a015",
    "a016",
    "a017",
    "a018",
    "a019",
    "a020",
    "a021",
    "a022",
    "a023",
    "a024",
    "a025",
    "a026",
    "a027",
    "a028",
    "a029",
    "a030",
    "a031",
    "a032",
    "a033",
    "a034",
    "a035",
    "a036",
    "a037",
    "a038",
    "a039",
    "a040",
    "a041",
    "a042",
    "a043",
    "a044",
    "a045",
    "a046",
    "a047",
    "a048",
    "a049",
    "a050",
    "a051",
    "a052",
    "a053",
    "a054",
    "a055",
    "a056",
    "a057",
    "a058",
    "a059",
    "a060",
    "a061",
    "a062",
    "a063",
    "a064",
    "a065",
    "a066",
    "a067",
    "a068",
    "a069",
    "a070",
    "a071",
    "a072",
    "a073",
    "a074",
    "a075",
    "a076",
    "a077",
    "a078",
    "a079",
    "a080",
    "a081",
    "a082",
    "a083",
    "a084",
    "a085",
    "a086",
    "a087",
    "a088",
    "a089",
    "a090",
    "a091",
    "a092",
    "a093",
    "a094",
    "a095",
    "a096",
    "a097",
    "a098",
    "a099",
    "a100",
    "a101",
    "a102",
    "a103",
    "a104",
    "a105",
    "a106",
    "a107",
    "a108",
    "a109",
    "a110",
    "a111",
    "a112",
    "a113",
    "a114",
    "a115",
    "a116",
    "a117",
    "a118",
    "a119",
    "a120",
    "a121",
    "a122",
    "a123",
    "a124",
    "a125",
    "a126",
    "a127",
    "a128",
    "a129",
    "a130",
    "a131",
    "a132",
    "a133",
    "a134",
    "a135",
    "a136",
    "a137",
    "a138",
    "a139",
    "a140",
    "a141",
    "a142",
    "a143",
    "a144",
    "a145",
    "a146",
    "a147",
    "a148",
    "a149",
    "a150",
    "a151",
    "a152",
    "a153",
    "a154",
    "a155",
    "a156",
    "a157",
    "a158",
    "a159",
    "a160",
    "a161",
    "a162",
    "a163",
    "a164",
    "a165",
    "a166",
    "a167",
    "a168",
    "a169",
    "a170",
    "a171",
    "a172",
    "a173",
    "a174",
    "a175",
    "a176",
    "a177",
    "a178",
    "a179",
    "a180",
    "a181",
    "a182",
    "a183",
    "a184",
    "a185",
    "a186",
    "a187",
    "a188",
    "a189",
    "a190",
    "a191",
    "a192",
    "a193",
    "a194",
    "a195",
    "a196",
    "a197",
    "a198",
    "a199",
    "a200",
    "a201",
    "a202",
    "a203",
    "a204",
    "a205",
    "a206",
    "a207",
    "a208",
    "a209",
    "a210",
    "a211",
    "a212",
    "a213",
    "a214",
    "a215",
    "a216",
    "a217",
    "a218",
    "a219",
    "a220",
    "a221",
    "a222",
    "a223",
    "a224",
    "a225",
    "a226",
    "a227",
    "a228",
    "a229",
    "a230",
    "a231",
    "a232",
    "a233",
    "a234",
    "a235",
    "a236",
    "a237",
    "a238",
    "a239",
    "a240",
    "a241",
    "a242",
    "a243",
    "a244",
    "a245",
    "a246",
    "a247",
    "a248",
    "a249",
    "a250",
    "a251",
    "a252",
    "a253",
    "a254",
    "a255",
    "a256",
    "a257",
    "a258",
    "a259",
    "a260",
    "a261",
    "a262",
    "a263",
    "a264",
    "a265",
    "a266",
    "a267",
    "a268",
    "a269",
    "a270",
    "a271",
    "a272",
    "a273",
    "a274",
    "a275",
    "a276",
    "a277",
    "a278",
    "a279",
    "a280",
    "a281",
    "a282",
    "a283",
    "a284",
    "a285",
    "a286",
    "a287",
    "a288",
    "a289",
    "a290",
    "a291",
    "a292",
    "a293",
    "a294",
    "a295",
    "a296",
    "a297",
    "a298",
    "a299",
    "a300",
    "a301",
    "a302",
    "a303",
    "a304",
    "a305",
    "a306",
    "a307",
    "a308",
    "a309",
    "a310",
    "a311",
    "a312",
    "a313",
    "a314",
    "a315",
    "a316",
    "a317",
    "a318",
    "a319",
    "a320",
    "a321",
    "a322",
    "a323",
    "a324",
    "a325",
    "a326",
    "a327",
    "a328",
    "a329",
    "a330",
    "a331",
    "a332",
    "a333",
    "a334",
    "a335",
    "a336",
    "a337",
    "a338",
    "a339",
    "a340",
    "a341",
    "a342",
    "a343",
    "a344",
    "a345",
    "a346",
    "a347",
    "a348",
    "a349",
    "a350",
    "a351",
    "a352",
    "a353",
    "a354",
    "a355",
    "a356",
    "a357",
    "a358",
    "a359",
    "a360",
    "a361",
    "a362",
    "a363",
    "a364",
    "a365",
    "a366",
    "a367",
    "a368",
    "a369",
    "a370",
    "a371",
    "a372",
    "a373",
    "a374",
    "a375",
    "a376",
    "a377",
    "a378",
    "a379",
    "a380",
    "a381",
    "a382",
    "a383",
    "a384",
    "a385",
    "a386",
    "a387",
    "a388",
    "a389",
    "a390",
    "a391",
    "a392",
    "a393",
    "a394",
    "a395",
    "a396",
    "a397",
    "a398",
    "a399",
    "a400",
    "a401",
    "a402",
    "a403",
    "a404",
    "a405",
    "a406",
    "a407",
    "a408",
    "a409",
    "a410",
    "a411",
    "a412",
    "a413",
    "a414",
    "a415",
    "a416",
    "a417",
    "a418",
    "a419",
    "a420",
    "a421",
    "a422",
    "a423",
    "a424",
    "a425",
    "a426",
    "a427",
    "a428",
    "a429",
    "a430",
    "a431",
    "a432",
    "a433",
    "a434",
    "a435",
    "a436",
    "a437",
    "a438",
    "a439",
    "a440",
    "a441",
    "a442",
    "a443",
    "a444",
    "a445",
    "a446",
    "a447",
    "a448",
    "a449",
    "a450",
    "a451",
    "a452",
    "a453",
    "a454",
    "a455",
    "a456",
    "a457",
    "a458",
    "a459",
    "a460",
    "a461",
    "a462",
    "a463",
    "a464",
    "a465",
    "a466",
    "a467",
    "a468",
    "a469",
    "a470",
    "a471",
    "a472",
    "a473",
    "a474",
    "a475",
    "a476",
    "a477",
    "a478",
    "a479",
    "a480",
    "a481",
    "a482",
    "a483",
    "a484",
    "a485",
    "a486",
    "a487",
    "a488",
    "a489",
    "a490",
    "a491",
    "a492",
    "a493",
    "a494",
    "a495",
    "a496",
    "a497",
    "a498",
    "a499",
    "a500",
    "a501",
    "a502",
    "a503",
    "a504",
    "a505",
    "a506",
    "a507",
    "a508",
    "a509",
    "a510",
    "a511",
    "a512",
    "a513",
    "a514",
    "a515",
    "a516",
    "a517"
  ],
  "invalid": [],
  "unexpected_ids": [],
  "valid_but_missing_raw": [],
  "new_failure_reasons": {}
}
```

终端输出：
```text
3 items to judge with ciyuan/gpt-6.1-sol via http://127.0.0.1:14407/v1
a002 PROGRESS
a003 NO_CHANGE
a004 NO_CHANGE

```


## 4.1 Claude Opus 5.5 冒烟测试：首次

- 模型：`ciyuan/claude-opus-5-5`
- 开始时间：2026-11-18T00:02:44-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据：仅通过子进程环境变量传入。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/claude-opus-5-5 --limit 3 --workers 1`
- 执行前已有记录数：0

### 阶段结束：4.1 Claude Opus 5.5 冒烟测试：首次 / ciyuan/claude-opus-5-5

```json
{
  "stage": "4.1 Claude Opus 5.5 冒烟测试：首次",
  "model": "ciyuan/claude-opus-5-5",
  "started_at": "2026-11-18T00:02:44-08:00",
  "ended_at": "2026-11-18T00:03:16-08:00",
  "exit_code": 0,
  "target_scope": 518,
  "records_total": 3,
  "records_added": 3,
  "answered_total": 3,
  "valid_in_scope": 3,
  "missing_ids": [
    "a003",
    "a004",
    "a005",
    "a006",
    "a007",
    "a008",
    "a009",
    "a010",
    "a011",
    "a012",
    "a013",
    "a014",
    "a015",
    "a016",
    "a017",
    "a018",
    "a019",
    "a020",
    "a021",
    "a022",
    "a023",
    "a024",
    "a025",
    "a026",
    "a027",
    "a028",
    "a029",
    "a030",
    "a031",
    "a032",
    "a033",
    "a034",
    "a035",
    "a036",
    "a037",
    "a038",
    "a039",
    "a040",
    "a041",
    "a042",
    "a043",
    "a044",
    "a045",
    "a046",
    "a047",
    "a048",
    "a049",
    "a050",
    "a051",
    "a052",
    "a053",
    "a054",
    "a055",
    "a056",
    "a057",
    "a058",
    "a059",
    "a060",
    "a061",
    "a062",
    "a063",
    "a064",
    "a065",
    "a066",
    "a067",
    "a068",
    "a069",
    "a070",
    "a071",
    "a072",
    "a073",
    "a074",
    "a075",
    "a076",
    "a077",
    "a078",
    "a079",
    "a080",
    "a081",
    "a082",
    "a083",
    "a084",
    "a085",
    "a086",
    "a087",
    "a088",
    "a089",
    "a090",
    "a091",
    "a092",
    "a093",
    "a094",
    "a095",
    "a096",
    "a097",
    "a098",
    "a099",
    "a100",
    "a101",
    "a102",
    "a103",
    "a104",
    "a105",
    "a106",
    "a107",
    "a108",
    "a109",
    "a110",
    "a111",
    "a112",
    "a113",
    "a114",
    "a115",
    "a116",
    "a117",
    "a118",
    "a119",
    "a120",
    "a121",
    "a122",
    "a123",
    "a124",
    "a125",
    "a126",
    "a127",
    "a128",
    "a129",
    "a130",
    "a131",
    "a132",
    "a133",
    "a134",
    "a135",
    "a136",
    "a137",
    "a138",
    "a139",
    "a140",
    "a141",
    "a142",
    "a143",
    "a144",
    "a145",
    "a146",
    "a147",
    "a148",
    "a149",
    "a150",
    "a151",
    "a152",
    "a153",
    "a154",
    "a155",
    "a156",
    "a157",
    "a158",
    "a159",
    "a160",
    "a161",
    "a162",
    "a163",
    "a164",
    "a165",
    "a166",
    "a167",
    "a168",
    "a169",
    "a170",
    "a171",
    "a172",
    "a173",
    "a174",
    "a175",
    "a176",
    "a177",
    "a178",
    "a179",
    "a180",
    "a181",
    "a182",
    "a183",
    "a184",
    "a185",
    "a186",
    "a187",
    "a188",
    "a189",
    "a190",
    "a191",
    "a192",
    "a193",
    "a194",
    "a195",
    "a196",
    "a197",
    "a198",
    "a199",
    "a200",
    "a201",
    "a202",
    "a203",
    "a204",
    "a205",
    "a206",
    "a207",
    "a208",
    "a209",
    "a210",
    "a211",
    "a212",
    "a213",
    "a214",
    "a215",
    "a216",
    "a217",
    "a218",
    "a219",
    "a220",
    "a221",
    "a222",
    "a223",
    "a224",
    "a225",
    "a226",
    "a227",
    "a228",
    "a229",
    "a230",
    "a231",
    "a232",
    "a233",
    "a234",
    "a235",
    "a236",
    "a237",
    "a238",
    "a239",
    "a240",
    "a241",
    "a242",
    "a243",
    "a244",
    "a245",
    "a246",
    "a247",
    "a248",
    "a249",
    "a250",
    "a251",
    "a252",
    "a253",
    "a254",
    "a255",
    "a256",
    "a257",
    "a258",
    "a259",
    "a260",
    "a261",
    "a262",
    "a263",
    "a264",
    "a265",
    "a266",
    "a267",
    "a268",
    "a269",
    "a270",
    "a271",
    "a272",
    "a273",
    "a274",
    "a275",
    "a276",
    "a277",
    "a278",
    "a279",
    "a280",
    "a281",
    "a282",
    "a283",
    "a284",
    "a285",
    "a286",
    "a287",
    "a288",
    "a289",
    "a290",
    "a291",
    "a292",
    "a293",
    "a294",
    "a295",
    "a296",
    "a297",
    "a298",
    "a299",
    "a300",
    "a301",
    "a302",
    "a303",
    "a304",
    "a305",
    "a306",
    "a307",
    "a308",
    "a309",
    "a310",
    "a311",
    "a312",
    "a313",
    "a314",
    "a315",
    "a316",
    "a317",
    "a318",
    "a319",
    "a320",
    "a321",
    "a322",
    "a323",
    "a324",
    "a325",
    "a326",
    "a327",
    "a328",
    "a329",
    "a330",
    "a331",
    "a332",
    "a333",
    "a334",
    "a335",
    "a336",
    "a337",
    "a338",
    "a339",
    "a340",
    "a341",
    "a342",
    "a343",
    "a344",
    "a345",
    "a346",
    "a347",
    "a348",
    "a349",
    "a350",
    "a351",
    "a352",
    "a353",
    "a354",
    "a355",
    "a356",
    "a357",
    "a358",
    "a359",
    "a360",
    "a361",
    "a362",
    "a363",
    "a364",
    "a365",
    "a366",
    "a367",
    "a368",
    "a369",
    "a370",
    "a371",
    "a372",
    "a373",
    "a374",
    "a375",
    "a376",
    "a377",
    "a378",
    "a379",
    "a380",
    "a381",
    "a382",
    "a383",
    "a384",
    "a385",
    "a386",
    "a387",
    "a388",
    "a389",
    "a390",
    "a391",
    "a392",
    "a393",
    "a394",
    "a395",
    "a396",
    "a397",
    "a398",
    "a399",
    "a400",
    "a401",
    "a402",
    "a403",
    "a404",
    "a405",
    "a406",
    "a407",
    "a408",
    "a409",
    "a410",
    "a411",
    "a412",
    "a413",
    "a414",
    "a415",
    "a416",
    "a417",
    "a418",
    "a419",
    "a420",
    "a421",
    "a422",
    "a423",
    "a424",
    "a425",
    "a426",
    "a427",
    "a428",
    "a429",
    "a430",
    "a431",
    "a432",
    "a433",
    "a434",
    "a435",
    "a436",
    "a437",
    "a438",
    "a439",
    "a440",
    "a441",
    "a442",
    "a443",
    "a444",
    "a445",
    "a446",
    "a447",
    "a448",
    "a449",
    "a450",
    "a451",
    "a452",
    "a453",
    "a454",
    "a455",
    "a456",
    "a457",
    "a458",
    "a459",
    "a460",
    "a461",
    "a462",
    "a463",
    "a464",
    "a465",
    "a466",
    "a467",
    "a468",
    "a469",
    "a470",
    "a471",
    "a472",
    "a473",
    "a474",
    "a475",
    "a476",
    "a477",
    "a478",
    "a479",
    "a480",
    "a481",
    "a482",
    "a483",
    "a484",
    "a485",
    "a486",
    "a487",
    "a488",
    "a489",
    "a490",
    "a491",
    "a492",
    "a493",
    "a494",
    "a495",
    "a496",
    "a497",
    "a498",
    "a499",
    "a500",
    "a501",
    "a502",
    "a503",
    "a504",
    "a505",
    "a506",
    "a507",
    "a508",
    "a509",
    "a510",
    "a511",
    "a512",
    "a513",
    "a514",
    "a515",
    "a516",
    "a517"
  ],
  "invalid": [],
  "unexpected_ids": [],
  "valid_but_missing_raw": [],
  "new_failure_reasons": {}
}
```

终端输出：
```text
3 items to judge with ciyuan/claude-opus-5-5 via http://127.0.0.1:14407/v1
a000 NO_CHANGE
a001 NO_CHANGE
a002 PROGRESS

```


## 冒烟测试检查通过，进入全量评审

- 时间：2026-11-18T00:03:50-08:00。
- 两模型最新记录均有合法 label 和非空 raw；无无效记录、无额外 ID。
- GPT 原先失败的 `a002` 已在相同参数下成功，不需要 `--no-max-tokens`。原崩溃所对应的 HTTP 状态无法追溯，保留此前日志说明。
- 按规范允许的方式并行执行两个主评审，每个模型 6 个 workers。


## 4.2 GPT 全量评审：首次

- 模型：`ciyuan/gpt-6.1-sol`
- 开始时间：2026-11-18T00:03:54-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据：仅通过子进程环境变量传入。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/gpt-6.1-sol --workers 6`
- 执行前已有记录数：5


## 4.2 Claude Opus 5.5 全量评审：首次

- 模型：`ciyuan/claude-opus-5-5`
- 开始时间：2026-11-18T00:03:56-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据：仅通过子进程环境变量传入。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/claude-opus-5-5 --workers 6`
- 执行前已有记录数：3

### 阶段结束：4.2 Claude Opus 5.5 全量评审：首次 / ciyuan/claude-opus-5-5

```json
{
  "stage": "4.2 Claude Opus 5.5 全量评审：首次",
  "model": "ciyuan/claude-opus-5-5",
  "started_at": "2026-11-18T00:03:56-08:00",
  "ended_at": "2026-11-18T00:24:50-08:00",
  "exit_code": 0,
  "target_scope": 518,
  "records_total": 518,
  "records_added": 515,
  "answered_total": 518,
  "valid_in_scope": 518,
  "missing_ids": [],
  "invalid": [],
  "unexpected_ids": [],
  "valid_but_missing_raw": [],
  "new_failure_reasons": {}
}
```

终端输出：
```text
515 items to judge with ciyuan/claude-opus-5-5 via http://127.0.0.1:14407/v1
a008 PROGRESS
a007 NO_CHANGE
a004 NO_CHANGE
a006 REGRESS
a003 PROGRESS
a005 REGRESS
a010 PROGRESS
a009 REGRESS
a012 PROGRESS
a013 NO_CHANGE
a014 NO_CHANGE
a017 NO_CHANGE
a011 NO_CHANGE
a018 NO_CHANGE
a019 REGRESS
a015 PROGRESS
a016 PROGRESS
a022 PROGRESS
a023 PROGRESS
a020 NO_CHANGE
a024 PROGRESS
a027 NO_CHANGE
a028 NO_CHANGE
a021 NO_CHANGE
a029 NO_CHANGE
a030 NO_CHANGE
a026 NO_CHANGE
a025 NO_CHANGE
a031 NO_CHANGE
a033 PROGRESS
a034 PROGRESS
a036 PROGRESS
a032 PROGRESS
a037 NO_CHANGE
a038 NO_CHANGE
a040 NO_CHANGE
a039 NO_CHANGE
a042 NO_CHANGE
a043 REGRESS
a035 NO_CHANGE
a045 PROGRESS
a048 PROGRESS
a047 NO_CHANGE
a049 NO_CHANGE
a050 NO_CHANGE
a046 PROGRESS
a041 PROGRESS
a044 NO_CHANGE
a051 PROGRESS
a052 NO_CHANGE
a056 NO_CHANGE
a054 REGRESS
a053 NO_CHANGE
a055 NO_CHANGE
a058 PROGRESS
a059 NO_CHANGE
a057 PROGRESS
a061 NO_CHANGE
a062 NO_CHANGE
a064 NO_CHANGE
a060 NO_CHANGE
a063 NO_CHANGE
a065 NO_CHANGE
a067 PROGRESS
a066 PROGRESS
a068 PROGRESS
a071 NO_CHANGE
a072 NO_CHANGE
a073 NO_CHANGE
a070 NO_CHANGE
a069 NO_CHANGE
a075 PROGRESS
a076 NO_CHANGE
a077 PROGRESS
a078 NO_CHANGE
a074 NO_CHANGE
a079 PROGRESS
a081 REGRESS
a083 PROGRESS
a082 NO_CHANGE
a084 PROGRESS
a085 PROGRESS
a086 PROGRESS
a080 NO_CHANGE
a087 NO_CHANGE
a088 REGRESS
a089 NO_CHANGE
a091 NO_CHANGE
a090 NO_CHANGE
a092 NO_CHANGE
a095 NO_CHANGE
a093 PROGRESS
a094 PROGRESS
a097 NO_CHANGE
a096 REGRESS
a099 NO_CHANGE
a098 REGRESS
a100 NO_CHANGE
a101 PROGRESS
a102 NO_CHANGE
a104 NO_CHANGE
a106 NO_CHANGE
a105 PROGRESS
a103 REGRESS
a107 NO_CHANGE
a109 PROGRESS
a108 NO_CHANGE
a111 REGRESS
a110 PROGRESS
a113 NO_CHANGE
a114 REGRESS
a112 PROGRESS
a119 NO_CHANGE
a116 REGRESS
a118 NO_CHANGE
a117 NO_CHANGE
a120 NO_CHANGE
a115 NO_CHANGE
a121 PROGRESS
a122 PROGRESS
a126 PROGRESS
a125 NO_CHANGE
a124 PROGRESS
a128 NO_CHANGE
a129 NO_CHANGE
a130 NO_CHANGE
a133 NO_CHANGE
a131 NO_CHANGE
a134 NO_CHANGE
a132 NO_CHANGE
a123 NO_CHANGE
a136 NO_CHANGE
a127 NO_CHANGE
a138 PROGRESS
a137 NO_CHANGE
a140 PROGRESS
a142 PROGRESS
a141 PROGRESS
a146 NO_CHANGE
a143 PROGRESS
a144 NO_CHANGE
a139 PROGRESS
a145 PROGRESS
a135 NO_CHANGE
a149 NO_CHANGE
a148 NO_CHANGE
a150 NO_CHANGE
a151 NO_CHANGE
a154 NO_CHANGE
a153 NO_CHANGE
a152 NO_CHANGE
a155 REGRESS
a159 NO_CHANGE
a157 NO_CHANGE
a158 PROGRESS
a147 NO_CHANGE
a156 PROGRESS
a160 PROGRESS
a165 NO_CHANGE
a163 PROGRESS
a162 NO_CHANGE
a164 PROGRESS
a161 NO_CHANGE
a169 NO_CHANGE
a168 NO_CHANGE
a167 NO_CHANGE
a166 NO_CHANGE
a170 NO_CHANGE
a171 PROGRESS
a173 PROGRESS
a174 NO_CHANGE
a172 NO_CHANGE
a177 PROGRESS
a176 REGRESS
a175 NO_CHANGE
a179 NO_CHANGE
a181 REGRESS
a183 PROGRESS
a180 NO_CHANGE
a184 NO_CHANGE
a185 NO_CHANGE
a186 NO_CHANGE
a187 NO_CHANGE
a188 NO_CHANGE
a189 NO_CHANGE
a190 NO_CHANGE
a191 NO_CHANGE
a192 NO_CHANGE
a194 REGRESS
a193 NO_CHANGE
a178 REGRESS
a195 NO_CHANGE
a197 NO_CHANGE
a196 NO_CHANGE
a198 PROGRESS
a199 NO_CHANGE
a182 PROGRESS
a200 NO_CHANGE
a201 PROGRESS
a202 REGRESS
a203 NO_CHANGE
a204 REGRESS
a205 PROGRESS
a210 PROGRESS
a206 NO_CHANGE
a208 NO_CHANGE
a211 NO_CHANGE
a207 NO_CHANGE
a209 PROGRESS
a214 NO_CHANGE
a212 NO_CHANGE
a217 NO_CHANGE
a215 PROGRESS
a213 PROGRESS
a216 REGRESS
a218 NO_CHANGE
a220 NO_CHANGE
a221 NO_CHANGE
a222 NO_CHANGE
a219 PROGRESS
a224 NO_CHANGE
a223 PROGRESS
a225 PROGRESS
a226 NO_CHANGE
a228 NO_CHANGE
a230 PROGRESS
a231 PROGRESS
a229 NO_CHANGE
a233 NO_CHANGE
a235 NO_CHANGE
a227 PROGRESS
a234 NO_CHANGE
a236 NO_CHANGE
a239 NO_CHANGE
a240 NO_CHANGE
a237 NO_CHANGE
a241 REGRESS
a243 NO_CHANGE
a244 REGRESS
a245 NO_CHANGE
a242 NO_CHANGE
a232 NO_CHANGE
a246 PROGRESS
a247 NO_CHANGE
a250 NO_CHANGE
a249 REGRESS
a238 NO_CHANGE
a252 PROGRESS
a251 NO_CHANGE
a253 PROGRESS
a254 PROGRESS
a255 PROGRESS
a256 REGRESS
a258 REGRESS
a259 NO_CHANGE
a262 NO_CHANGE
a260 PROGRESS
a248 PROGRESS
a265 NO_CHANGE
a267 NO_CHANGE
a266 REGRESS
a257 REGRESS
a269 NO_CHANGE
a261 PROGRESS
a264 PROGRESS
a272 NO_CHANGE
a268 REGRESS
a263 NO_CHANGE
a274 PROGRESS
a276 PROGRESS
a270 NO_CHANGE
a275 NO_CHANGE
a273 NO_CHANGE
a277 NO_CHANGE
a271 NO_CHANGE
a278 PROGRESS
a280 NO_CHANGE
a281 NO_CHANGE
a279 PROGRESS
a282 REGRESS
a286 NO_CHANGE
a284 REGRESS
a285 PROGRESS
a287 REGRESS
a288 NO_CHANGE
a290 PROGRESS
a291 NO_CHANGE
a292 REGRESS
a283 REGRESS
a293 NO_CHANGE
a294 PROGRESS
a295 NO_CHANGE
a300 NO_CHANGE
a298 NO_CHANGE
a299 PROGRESS
a301 PROGRESS
a296 NO_CHANGE
a289 NO_CHANGE
a302 NO_CHANGE
a303 PROGRESS
a306 NO_CHANGE
a307 NO_CHANGE
a305 NO_CHANGE
a297 PROGRESS
a304 REGRESS
a310 NO_CHANGE
a309 NO_CHANGE
a311 NO_CHANGE
a312 NO_CHANGE
a315 NO_CHANGE
a314 NO_CHANGE
a308 PROGRESS
a316 NO_CHANGE
a318 REGRESS
a319 NO_CHANGE
a320 NO_CHANGE
a313 NO_CHANGE
a321 NO_CHANGE
a323 NO_CHANGE
a324 NO_CHANGE
a325 NO_CHANGE
a322 PROGRESS
a326 PROGRESS
a328 NO_CHANGE
a317 PROGRESS
a330 REGRESS
a331 NO_CHANGE
a332 NO_CHANGE
a333 NO_CHANGE
a334 NO_CHANGE
a335 PROGRESS
a337 REGRESS
a329 PROGRESS
a339 PROGRESS
a336 PROGRESS
a327 NO_CHANGE
a338 NO_CHANGE
a340 NO_CHANGE
a342 REGRESS
a344 PROGRESS
a341 PROGRESS
a343 REGRESS
a345 REGRESS
a347 NO_CHANGE
a351 NO_CHANGE
a349 NO_CHANGE
a346 NO_CHANGE
a348 NO_CHANGE
a350 PROGRESS
a354 REGRESS
a353 PROGRESS
a356 PROGRESS
a355 PROGRESS
a358 REGRESS
a359 PROGRESS
a361 NO_CHANGE
a362 PROGRESS
a363 PROGRESS
a364 NO_CHANGE
a352 PROGRESS
a365 REGRESS
a366 NO_CHANGE
a367 REGRESS
a368 NO_CHANGE
a369 NO_CHANGE
a371 NO_CHANGE
a372 NO_CHANGE
a374 NO_CHANGE
a373 NO_CHANGE
a357 REGRESS
a360 REGRESS
a377 PROGRESS
a376 NO_CHANGE
a378 NO_CHANGE
a379 NO_CHANGE
a380 NO_CHANGE
a384 PROGRESS
a383 NO_CHANGE
a370 PROGRESS
a387 NO_CHANGE
a375 NO_CHANGE
a385 NO_CHANGE
a388 PROGRESS
a381 PROGRESS
a389 PROGRESS
a390 PROGRESS
a391 REGRESS
a392 NO_CHANGE
a382 NO_CHANGE
a386 NO_CHANGE
a393 PROGRESS
a397 NO_CHANGE
a394 PROGRESS
a395 PROGRESS
a396 NO_CHANGE
a398 PROGRESS
a399 PROGRESS
a400 NO_CHANGE
a404 PROGRESS
a402 NO_CHANGE
a403 REGRESS
a407 NO_CHANGE
a405 NO_CHANGE
a409 NO_CHANGE
a410 NO_CHANGE
a408 NO_CHANGE
a406 PROGRESS
a412 NO_CHANGE
a411 NO_CHANGE
a416 PROGRESS
a415 NO_CHANGE
a413 NO_CHANGE
a417 NO_CHANGE
a414 NO_CHANGE
a401 NO_CHANGE
a419 PROGRESS
a420 NO_CHANGE
a421 NO_CHANGE
a422 NO_CHANGE
a424 NO_CHANGE
a423 NO_CHANGE
a418 REGRESS
a427 REGRESS
a430 NO_CHANGE
a429 PROGRESS
a426 NO_CHANGE
a428 NO_CHANGE
a431 NO_CHANGE
a433 REGRESS
a434 NO_CHANGE
a432 NO_CHANGE
a435 NO_CHANGE
a437 NO_CHANGE
a439 PROGRESS
a438 NO_CHANGE
a425 REGRESS
a440 NO_CHANGE
a436 PROGRESS
a442 NO_CHANGE
a441 NO_CHANGE
a443 NO_CHANGE
a445 NO_CHANGE
a444 PROGRESS
a447 NO_CHANGE
a448 NO_CHANGE
a450 NO_CHANGE
a449 PROGRESS
a453 NO_CHANGE
a452 NO_CHANGE
a454 PROGRESS
a455 PROGRESS
a457 NO_CHANGE
a456 NO_CHANGE
a459 PROGRESS
a458 PROGRESS
a446 REGRESS
a460 NO_CHANGE
a462 NO_CHANGE
a461 NO_CHANGE
a451 PROGRESS
a464 PROGRESS
a466 REGRESS
a463 NO_CHANGE
a465 PROGRESS
a468 NO_CHANGE
a470 PROGRESS
a472 PROGRESS
a469 NO_CHANGE
a473 REGRESS
a467 NO_CHANGE
a474 NO_CHANGE
a476 NO_CHANGE
a471 PROGRESS
a475 NO_CHANGE
a478 PROGRESS
a481 NO_CHANGE
a482 PROGRESS
a480 NO_CHANGE
a485 PROGRESS
a484 NO_CHANGE
a486 NO_CHANGE
a487 NO_CHANGE
a488 NO_CHANGE
a477 NO_CHANGE
a483 NO_CHANGE
a490 NO_CHANGE
a489 NO_CHANGE
a479 NO_CHANGE
a494 NO_CHANGE
a495 NO_CHANGE
a492 NO_CHANGE
a496 NO_CHANGE
a497 PROGRESS
a493 PROGRESS
a499 PROGRESS
a491 NO_CHANGE
a500 PROGRESS
a503 NO_CHANGE
a498 REGRESS
a506 NO_CHANGE
a505 REGRESS
a501 NO_CHANGE
a509 NO_CHANGE
a510 NO_CHANGE
a507 NO_CHANGE
a511 PROGRESS
a502 NO_CHANGE
a512 PROGRESS
a508 NO_CHANGE
a504 PROGRESS
a514 NO_CHANGE
a513 NO_CHANGE
a515 NO_CHANGE
a517 NO_CHANGE
a516 NO_CHANGE

```

### 阶段结束：4.2 GPT 全量评审：首次 / ciyuan/gpt-6.1-sol

```json
{
  "stage": "4.2 GPT 全量评审：首次",
  "model": "ciyuan/gpt-6.1-sol",
  "started_at": "2026-11-18T00:03:54-08:00",
  "ended_at": "2026-11-18T00:31:53-08:00",
  "exit_code": 0,
  "target_scope": 518,
  "records_total": 518,
  "records_added": 513,
  "answered_total": 518,
  "valid_in_scope": 516,
  "missing_ids": [],
  "invalid": [
    {
      "id": "a010",
      "reason": "failed: http 400"
    },
    {
      "id": "a051",
      "reason": "failed: http 400"
    }
  ],
  "unexpected_ids": [],
  "valid_but_missing_raw": [],
  "new_failure_reasons": {
    "failed: http 400": 2
  }
}
```

终端输出：
```text
513 items to judge with ciyuan/gpt-6.1-sol via http://127.0.0.1:14407/v1
a007 NO_CHANGE
a008 NO_CHANGE
a010 None
a009 REGRESS
a011 NO_CHANGE
a005 REGRESS
a006 REGRESS
a013 REGRESS
a015 PROGRESS
a016 PROGRESS
a014 NO_CHANGE
a012 NO_CHANGE
a017 NO_CHANGE
a018 PROGRESS
a020 NO_CHANGE
a021 NO_CHANGE
a019 REGRESS
a023 PROGRESS
a022 PROGRESS
a025 NO_CHANGE
a026 NO_CHANGE
a027 NO_CHANGE
a030 NO_CHANGE
a024 NO_CHANGE
a031 PROGRESS
a029 NO_CHANGE
a028 PROGRESS
a034 PROGRESS
a032 PROGRESS
a035 NO_CHANGE
a036 PROGRESS
a033 PROGRESS
a037 NO_CHANGE
a038 NO_CHANGE
a040 NO_CHANGE
a039 REGRESS
a045 PROGRESS
a044 NO_CHANGE
a042 PROGRESS
a043 REGRESS
a041 PROGRESS
a046 REGRESS
a048 PROGRESS
a050 NO_CHANGE
a049 NO_CHANGE
a047 NO_CHANGE
a051 None
a052 NO_CHANGE
a053 NO_CHANGE
a054 REGRESS
a055 PROGRESS
a056 NO_CHANGE
a060 REGRESS
a058 NO_CHANGE
a061 PROGRESS
a062 REGRESS
a063 REGRESS
a065 NO_CHANGE
a067 PROGRESS
a064 REGRESS
a066 PROGRESS
a070 NO_CHANGE
a069 NO_CHANGE
a071 NO_CHANGE
a057 REGRESS
a059 NO_CHANGE
a073 NO_CHANGE
a072 NO_CHANGE
a074 NO_CHANGE
a075 PROGRESS
a077 PROGRESS
a068 NO_CHANGE
a078 PROGRESS
a076 PROGRESS
a080 NO_CHANGE
a079 PROGRESS
a083 PROGRESS
a082 REGRESS
a084 PROGRESS
a085 PROGRESS
a086 PROGRESS
a087 PROGRESS
a088 NO_CHANGE
a089 NO_CHANGE
a091 NO_CHANGE
a090 REGRESS
a093 PROGRESS
a081 PROGRESS
a092 PROGRESS
a095 NO_CHANGE
a094 PROGRESS
a100 NO_CHANGE
a097 REGRESS
a096 NO_CHANGE
a099 NO_CHANGE
a101 PROGRESS
a104 NO_CHANGE
a098 NO_CHANGE
a106 NO_CHANGE
a103 REGRESS
a102 NO_CHANGE
a107 REGRESS
a108 NO_CHANGE
a109 PROGRESS
a110 PROGRESS
a111 REGRESS
a105 NO_CHANGE
a113 NO_CHANGE
a114 REGRESS
a116 PROGRESS
a115 NO_CHANGE
a112 REGRESS
a117 REGRESS
a119 NO_CHANGE
a120 PROGRESS
a118 PROGRESS
a121 REGRESS
a123 NO_CHANGE
a124 NO_CHANGE
a127 NO_CHANGE
a125 NO_CHANGE
a130 NO_CHANGE
a122 PROGRESS
a126 NO_CHANGE
a129 REGRESS
a128 REGRESS
a133 NO_CHANGE
a131 NO_CHANGE
a132 PROGRESS
a134 NO_CHANGE
a137 NO_CHANGE
a136 NO_CHANGE
a139 PROGRESS
a138 PROGRESS
a141 NO_CHANGE
a135 NO_CHANGE
a142 PROGRESS
a140 PROGRESS
a144 NO_CHANGE
a143 PROGRESS
a146 NO_CHANGE
a147 NO_CHANGE
a148 PROGRESS
a150 REGRESS
a145 PROGRESS
a149 NO_CHANGE
a151 REGRESS
a154 NO_CHANGE
a156 PROGRESS
a155 PROGRESS
a157 NO_CHANGE
a153 NO_CHANGE
a152 REGRESS
a159 NO_CHANGE
a161 NO_CHANGE
a164 NO_CHANGE
a162 NO_CHANGE
a163 PROGRESS
a165 NO_CHANGE
a158 PROGRESS
a160 PROGRESS
a166 NO_CHANGE
a167 NO_CHANGE
a170 NO_CHANGE
a171 PROGRESS
a168 PROGRESS
a169 PROGRESS
a172 NO_CHANGE
a174 NO_CHANGE
a173 PROGRESS
a175 NO_CHANGE
a178 REGRESS
a177 REGRESS
a181 REGRESS
a180 PROGRESS
a176 REGRESS
a179 NO_CHANGE
a182 PROGRESS
a183 PROGRESS
a184 NO_CHANGE
a185 NO_CHANGE
a186 REGRESS
a189 NO_CHANGE
a188 NO_CHANGE
a191 NO_CHANGE
a187 REGRESS
a192 NO_CHANGE
a190 NO_CHANGE
a194 REGRESS
a193 NO_CHANGE
a196 NO_CHANGE
a195 NO_CHANGE
a197 PROGRESS
a200 NO_CHANGE
a202 REGRESS
a199 PROGRESS
a198 PROGRESS
a204 REGRESS
a206 NO_CHANGE
a203 PROGRESS
a201 PROGRESS
a207 NO_CHANGE
a205 REGRESS
a208 NO_CHANGE
a210 PROGRESS
a211 NO_CHANGE
a214 NO_CHANGE
a212 NO_CHANGE
a209 REGRESS
a213 NO_CHANGE
a216 NO_CHANGE
a217 NO_CHANGE
a218 PROGRESS
a220 NO_CHANGE
a221 PROGRESS
a223 PROGRESS
a224 NO_CHANGE
a219 NO_CHANGE
a227 PROGRESS
a228 REGRESS
a225 PROGRESS
a222 NO_CHANGE
a226 NO_CHANGE
a229 PROGRESS
a231 PROGRESS
a232 NO_CHANGE
a236 NO_CHANGE
a235 NO_CHANGE
a230 PROGRESS
a233 NO_CHANGE
a239 NO_CHANGE
a237 PROGRESS
a240 NO_CHANGE
a215 PROGRESS
a241 REGRESS
a238 NO_CHANGE
a242 NO_CHANGE
a244 NO_CHANGE
a243 PROGRESS
a246 PROGRESS
a250 NO_CHANGE
a245 NO_CHANGE
a252 PROGRESS
a251 NO_CHANGE
a253 PROGRESS
a255 NO_CHANGE
a234 PROGRESS
a249 REGRESS
a257 REGRESS
a248 PROGRESS
a247 PROGRESS
a261 NO_CHANGE
a260 REGRESS
a258 REGRESS
a262 NO_CHANGE
a265 NO_CHANGE
a266 REGRESS
a256 REGRESS
a259 NO_CHANGE
a267 NO_CHANGE
a254 PROGRESS
a263 NO_CHANGE
a272 NO_CHANGE
a271 REGRESS
a273 NO_CHANGE
a275 NO_CHANGE
a274 PROGRESS
a264 PROGRESS
a277 PROGRESS
a278 PROGRESS
a280 PROGRESS
a281 NO_CHANGE
a276 PROGRESS
a269 PROGRESS
a282 REGRESS
a283 REGRESS
a284 REGRESS
a268 REGRESS
a287 REGRESS
a289 NO_CHANGE
a290 PROGRESS
a291 NO_CHANGE
a286 NO_CHANGE
a288 NO_CHANGE
a270 REGRESS
a285 PROGRESS
a293 NO_CHANGE
a296 NO_CHANGE
a279 PROGRESS
a292 REGRESS
a300 NO_CHANGE
a301 PROGRESS
a298 NO_CHANGE
a294 PROGRESS
a302 PROGRESS
a295 NO_CHANGE
a299 PROGRESS
a304 NO_CHANGE
a305 NO_CHANGE
a308 NO_CHANGE
a310 PROGRESS
a309 NO_CHANGE
a307 NO_CHANGE
a303 PROGRESS
a313 PROGRESS
a315 NO_CHANGE
a316 NO_CHANGE
a297 PROGRESS
a314 NO_CHANGE
a311 NO_CHANGE
a312 NO_CHANGE
a321 NO_CHANGE
a317 REGRESS
a306 NO_CHANGE
a324 NO_CHANGE
a322 PROGRESS
a318 REGRESS
a326 NO_CHANGE
a327 NO_CHANGE
a328 NO_CHANGE
a329 NO_CHANGE
a323 NO_CHANGE
a331 REGRESS
a333 NO_CHANGE
a325 NO_CHANGE
a332 NO_CHANGE
a320 NO_CHANGE
a336 PROGRESS
a334 NO_CHANGE
a339 REGRESS
a340 NO_CHANGE
a337 REGRESS
a319 REGRESS
a342 REGRESS
a335 PROGRESS
a344 PROGRESS
a345 REGRESS
a346 NO_CHANGE
a341 PROGRESS
a347 NO_CHANGE
a338 NO_CHANGE
a350 NO_CHANGE
a348 NO_CHANGE
a343 REGRESS
a353 REGRESS
a349 NO_CHANGE
a354 REGRESS
a355 REGRESS
a351 NO_CHANGE
a356 NO_CHANGE
a352 PROGRESS
a359 PROGRESS
a362 PROGRESS
a330 REGRESS
a363 PROGRESS
a357 REGRESS
a364 NO_CHANGE
a361 NO_CHANGE
a358 REGRESS
a367 REGRESS
a368 PROGRESS
a369 NO_CHANGE
a366 NO_CHANGE
a371 NO_CHANGE
a374 NO_CHANGE
a360 REGRESS
a365 REGRESS
a372 NO_CHANGE
a378 NO_CHANGE
a376 REGRESS
a377 PROGRESS
a381 PROGRESS
a380 PROGRESS
a373 PROGRESS
a383 NO_CHANGE
a379 NO_CHANGE
a384 PROGRESS
a386 NO_CHANGE
a387 NO_CHANGE
a382 NO_CHANGE
a389 PROGRESS
a388 PROGRESS
a392 NO_CHANGE
a391 REGRESS
a370 PROGRESS
a394 PROGRESS
a396 NO_CHANGE
a397 NO_CHANGE
a398 PROGRESS
a375 REGRESS
a393 PROGRESS
a400 REGRESS
a395 PROGRESS
a402 NO_CHANGE
a390 PROGRESS
a401 NO_CHANGE
a385 NO_CHANGE
a403 REGRESS
a407 REGRESS
a406 PROGRESS
a404 NO_CHANGE
a408 NO_CHANGE
a410 PROGRESS
a412 NO_CHANGE
a405 REGRESS
a413 NO_CHANGE
a416 PROGRESS
a409 NO_CHANGE
a418 REGRESS
a417 PROGRESS
a414 NO_CHANGE
a420 PROGRESS
a415 NO_CHANGE
a422 NO_CHANGE
a423 NO_CHANGE
a419 NO_CHANGE
a425 NO_CHANGE
a399 PROGRESS
a411 NO_CHANGE
a427 PROGRESS
a424 REGRESS
a430 NO_CHANGE
a429 NO_CHANGE
a421 NO_CHANGE
a426 NO_CHANGE
a433 NO_CHANGE
a434 NO_CHANGE
a432 NO_CHANGE
a437 NO_CHANGE
a436 NO_CHANGE
a428 NO_CHANGE
a438 PROGRESS
a431 NO_CHANGE
a442 PROGRESS
a443 NO_CHANGE
a439 PROGRESS
a444 PROGRESS
a445 NO_CHANGE
a441 NO_CHANGE
a440 NO_CHANGE
a448 NO_CHANGE
a435 NO_CHANGE
a449 NO_CHANGE
a446 REGRESS
a451 NO_CHANGE
a452 PROGRESS
a453 PROGRESS
a455 PROGRESS
a447 NO_CHANGE
a457 NO_CHANGE
a454 PROGRESS
a456 NO_CHANGE
a461 REGRESS
a460 NO_CHANGE
a462 REGRESS
a458 PROGRESS
a450 NO_CHANGE
a465 PROGRESS
a459 PROGRESS
a466 REGRESS
a467 NO_CHANGE
a468 NO_CHANGE
a463 NO_CHANGE
a470 PROGRESS
a471 PROGRESS
a464 PROGRESS
a473 REGRESS
a476 NO_CHANGE
a475 NO_CHANGE
a472 PROGRESS
a477 NO_CHANGE
a478 NO_CHANGE
a482 REGRESS
a479 PROGRESS
a481 NO_CHANGE
a480 PROGRESS
a486 NO_CHANGE
a469 NO_CHANGE
a483 NO_CHANGE
a488 NO_CHANGE
a484 NO_CHANGE
a491 NO_CHANGE
a489 PROGRESS
a487 NO_CHANGE
a492 NO_CHANGE
a485 PROGRESS
a494 NO_CHANGE
a490 NO_CHANGE
a495 NO_CHANGE
a499 PROGRESS
a493 PROGRESS
a496 REGRESS
a474 NO_CHANGE
a502 NO_CHANGE
a498 REGRESS
a501 NO_CHANGE
a503 NO_CHANGE
a505 NO_CHANGE
a506 NO_CHANGE
a509 NO_CHANGE
a508 PROGRESS
a497 PROGRESS
a507 PROGRESS
a512 NO_CHANGE
a500 PROGRESS
a504 PROGRESS
a514 PROGRESS
a516 NO_CHANGE
a517 PROGRESS
a511 PROGRESS
a513 REGRESS
a515 PROGRESS
a510 NO_CHANGE

```


## 4.2 GPT 全量评审：失败重试第 1 轮

- 模型：`ciyuan/gpt-6.1-sol`
- 开始时间：2026-11-18T00:32:07-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据：仅通过子进程环境变量传入。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/gpt-6.1-sol --workers 6`
- 执行前已有记录数：518

### 阶段结束：4.2 GPT 全量评审：失败重试第 1 轮 / ciyuan/gpt-6.1-sol

```json
{
  "stage": "4.2 GPT 全量评审：失败重试第 1 轮",
  "model": "ciyuan/gpt-6.1-sol",
  "started_at": "2026-11-18T00:32:07-08:00",
  "ended_at": "2026-11-18T00:32:32-08:00",
  "exit_code": 0,
  "target_scope": 518,
  "records_total": 520,
  "records_added": 2,
  "answered_total": 518,
  "valid_in_scope": 518,
  "missing_ids": [],
  "invalid": [],
  "unexpected_ids": [],
  "valid_but_missing_raw": [],
  "new_failure_reasons": {}
}
```

终端输出：
```text
2 items to judge with ciyuan/gpt-6.1-sol via http://127.0.0.1:14407/v1
a051 PROGRESS
a010 PROGRESS

```


## 两主评审完整性检查通过

- 时间：2026-11-18T00:33:08-08:00。
- 两文件均覆盖 items.jsonl 的全部 518 个 ID，无额外 ID；所有最新标签有效、model 字段匹配、raw 非空。
- GPT 共 520 条历史记录，按 ID 取最后一条后 518 条有效；a010、a051 均在第 1 轮同参数重试中成功，无须 --no-max-tokens。
- Claude Opus 5.5 共 518 条记录且全部有效，无失败、无须重试。
- 两主评审分歧共 139 条；第三模型仅评这些条目。
- prompt.py、report.py、items.jsonl 的 SHA256 与执行前完全一致。未读取 key.jsonl。


## 4.3 第三方裁决：首次

- 模型：`ciyuan/claude-opus-5`
- 开始时间：2026-11-18T00:33:08-08:00
- 网关：`http://127.0.0.1:14407/v1`
- 凭据：仅通过子进程环境变量传入。
- 命令：`python3 scripts/audit/judge_api.py --audit outputs/audit_v3 --model ciyuan/claude-opus-5 --workers 6 --only-disagree judge_gpt-6_1-sol.jsonl judge_claude-opus-5-5.jsonl`
- 执行前已有记录数：0

### 阶段结束：4.3 第三方裁决：首次 / ciyuan/claude-opus-5

```json
{
  "stage": "4.3 第三方裁决：首次",
  "model": "ciyuan/claude-opus-5",
  "started_at": "2026-11-18T00:33:08-08:00",
  "ended_at": "2026-11-18T00:37:16-08:00",
  "exit_code": 0,
  "target_scope": 139,
  "records_total": 139,
  "records_added": 139,
  "answered_total": 139,
  "valid_in_scope": 139,
  "missing_ids": [],
  "invalid": [],
  "unexpected_ids": [],
  "valid_but_missing_raw": [],
  "new_failure_reasons": {}
}
```

终端输出：
```text
139 items to judge with ciyuan/claude-opus-5 via http://127.0.0.1:14407/v1
a003 NO_CHANGE
a018 NO_CHANGE
a008 PROGRESS
a001 NO_CHANGE
a012 REGRESS
a013 REGRESS
a024 NO_CHANGE
a031 NO_CHANGE
a028 PROGRESS
a042 NO_CHANGE
a046 REGRESS
a039 NO_CHANGE
a055 REGRESS
a058 NO_CHANGE
a057 REGRESS
a061 NO_CHANGE
a060 REGRESS
a062 NO_CHANGE
a063 REGRESS
a064 PROGRESS
a076 NO_CHANGE
a078 NO_CHANGE
a068 NO_CHANGE
a081 REGRESS
a082 REGRESS
a087 REGRESS
a090 NO_CHANGE
a092 NO_CHANGE
a088 REGRESS
a096 REGRESS
a097 REGRESS
a105 NO_CHANGE
a098 REGRESS
a107 PROGRESS
a112 REGRESS
a117 REGRESS
a116 PROGRESS
a118 NO_CHANGE
a120 NO_CHANGE
a121 NO_CHANGE
a126 NO_CHANGE
a124 NO_CHANGE
a128 PROGRESS
a141 REGRESS
a129 REGRESS
a132 REGRESS
a148 NO_CHANGE
a150 REGRESS
a152 REGRESS
a151 REGRESS
a164 NO_CHANGE
a155 REGRESS
a168 REGRESS
a169 NO_CHANGE
a180 REGRESS
a177 PROGRESS
a186 REGRESS
a197 NO_CHANGE
a187 NO_CHANGE
a199 NO_CHANGE
a203 NO_CHANGE
a205 NO_CHANGE
a213 PROGRESS
a218 NO_CHANGE
a216 REGRESS
a209 PROGRESS
a219 PROGRESS
a221 REGRESS
a228 REGRESS
a234 REGRESS
a229 NO_CHANGE
a237 PROGRESS
a244 PROGRESS
a255 REGRESS
a243 NO_CHANGE
a247 REGRESS
a261 NO_CHANGE
a260 NO_CHANGE
a269 REGRESS
a280 NO_CHANGE
a277 PROGRESS
a270 REGRESS
a271 REGRESS
a304 REGRESS
a308 REGRESS
a310 NO_CHANGE
a317 REGRESS
a313 PROGRESS
a319 REGRESS
a302 NO_CHANGE
a329 REGRESS
a326 NO_CHANGE
a339 NO_CHANGE
a331 NO_CHANGE
a350 NO_CHANGE
a355 REGRESS
a353 PROGRESS
a356 NO_CHANGE
a368 NO_CHANGE
a373 NO_CHANGE
a375 REGRESS
a380 NO_CHANGE
a376 PROGRESS
a400 REGRESS
a404 NO_CHANGE
a405 NO_CHANGE
a407 REGRESS
a419 NO_CHANGE
a417 NO_CHANGE
a420 NO_CHANGE
a410 PROGRESS
a425 NO_CHANGE
a424 NO_CHANGE
a427 PROGRESS
a429 PROGRESS
a433 REGRESS
a436 NO_CHANGE
a438 REGRESS
a442 NO_CHANGE
a449 REGRESS
a452 NO_CHANGE
a462 NO_CHANGE
a461 REGRESS
a453 REGRESS
a478 PROGRESS
a479 NO_CHANGE
a482 PROGRESS
a489 NO_CHANGE
a480 PROGRESS
a451 PROGRESS
a496 NO_CHANGE
a505 REGRESS
a507 NO_CHANGE
a508 NO_CHANGE
a512 NO_CHANGE
a513 NO_CHANGE
a514 NO_CHANGE
a517 NO_CHANGE
a515 NO_CHANGE

```


## 4.4 汇总与判定

- 开始时间：2026-11-18T00:37:59-08:00。
- 裁决覆盖已核对：只包含 139 条主评审分歧，无额外、缺失或无效项，raw 均非空。
- 所有模型调用已结束；仅由原汇总脚本在此阶段读取 key.jsonl，不向任何模型发送该文件。
- 命令：`python3 scripts/audit/report.py outputs/audit_v3 --judges judge_gpt-6_1-sol.jsonl judge_claude-opus-5-5.jsonl --tiebreak judge_claude-opus-5.jsonl`

- 结束时间：2026-11-18T00:37:59-08:00。
- 退出码：0。

终端输出（结论）：
```text
{
 "judges": "weak: need human adjudication on a subset",
 "checks": {
  "B_bin_acc": {
   "value": 0.833,
   "threshold": 0.8,
   "pass": true
  },
  "B_bin_kappa": {
   "value": 0.299,
   "threshold": 0.6,
   "pass": false
  },
  "B_recall_progress": {
   "value": 0.3,
   "threshold": 0.7,
   "pass": false
  },
  "A_prec_progress": {
   "value": 0.621,
   "threshold": 0.8,
   "pass": false
  },
  "A_prec_neutral": {
   "value": 0.742,
   "threshold": 0.8,
   "pass": false
  },
  "A_prec_regress": {
   "value": 0.452,
   "threshold": 0.6,
   "pass": false
  }
 },
 "phi_pass": false
}

```


## 最终运行汇总

- 完成时间：2026-11-18T00:39:18-08:00（America/Los_Angeles，以下时间同此时区）。
- 基础代码版本：`2e776126389ea76973c192bb9f23dab0e6630e51`（`2e77612`）；唯一代码变更为用户明确授权的一行 `raw, ans = None, None`，尚未提交。
- 实际使用网关：`http://127.0.0.1:14407/v1`，经用户电脑反向转发到 huawei2；认证检查 HTTP 200，三个指定模型均完成了实际图片调用。
- 凭据从用户提供且被 Git 忽略的 `API/APIKEY.md` 在内存中载入 `CIYUAN_API_KEY`，仅通过环境变量传给评审子进程；未打印、另存或提交密钥。
- 三个评审模型、提示词、抽查数据、图片、请求参数、报告阈值和金标准规则均按执行规范使用，没有替换模型或修改判定方案。

| 模型 | 首次开始时间 | 最后结束时间 | 最终有效 / 应评 | 结果历史记录数 | 失败与重试情况 | 最终拒答 / 无效 |
|---|---|---|---|---:|---|---|
| `ciyuan/gpt-6.1-sol` | 2026-11-17 23:45:43 -08:00 | 2026-11-18 00:32:32 -08:00 | 518 / 518 | 520 | 首次冒烟测试 a002 遇脚本异常，原 HTTP 状态未保存；用户授权修复后续跑成功。全量首轮 a010、a051 各记录一次 HTTP 400，第 1 轮同参数重试两条均成功 | 0 / 0 |
| `ciyuan/claude-opus-5-5` | 2026-11-18 00:02:44 -08:00 | 2026-11-18 00:24:50 -08:00 | 518 / 518 | 518 | 冒烟测试及全量首轮均成功，无需重跑 | 0 / 0 |
| `ciyuan/claude-opus-5` | 2026-11-18 00:33:08 -08:00 | 2026-11-18 00:37:16 -08:00 | 139 / 139（仅主评审分歧） | 139 | 首轮裁决全部成功，无需重跑 | 0 / 0 |

- 所有冒烟测试 workers=1；全量及裁决 workers=6。主评审两条全量命令按规范允许的方式并行运行。
- 未使用 `--no-max-tokens`：两个已记录的 HTTP 400 在首次同参数重试中均恢复。
- 表中失败和重试数基于已保存记录、命令输出及人工发起的续跑阶段；原脚本不会逐次记录内部网络重试，因此不推测未记录的请求次数。
- 所有历史评审记录均保留；统计与汇总按每个 ID 的最后一条记录读取。GPT 文件中的两条旧失败记录已由后续有效记录覆盖其最终状态。
- 两主评审一致 379 条；分歧 139 条全部经第三模型评审，其中 113 条形成多数票、26 条三方各不相同，按原规则标记模糊并排除；金标准共 492 条。
- `disagreements.jsonl` 为“两主评审一致但与 Φ 不同”的复查清单，共 103 条，与 139 条第三方裁决范围不是同一集合。
- 原始 `report.py` 已成功执行（退出码 0），终端结论原文保存在上文“4.4 汇总与判定”。`phi_pass=false`，`judges=weak: need human adjudication on a subset`。

### 最终检查

- 两个主评审的最新 ID 集合与 `items.jsonl` 的 518 个 ID 完全相同；最新标签有效、模型名匹配、raw 非空，无额外 ID。
- 裁决文件的 ID 集合与两主评审分歧集合完全相同（139 条）；最新标签有效、raw 非空，无额外或缺失项。
- 汇总报告的覆盖数与评审结果一致；金标准数加模糊数为 518；没有未裁决分歧。
- `prompt.py`、`report.py`、`items.jsonl`、执行规范的 SHA256 均与执行前一致。Git 中唯一受跟踪代码差异为已授权的一行修复。
- 在所有模型调用结束前，执行者和评审程序均未读取 `key.jsonl`；仅在第 4.4 步由原汇总脚本按规范读取，用于本地计算报告。
- 七个要求的文件均存在，JSON / JSONL 可解析；生成文件已检查不包含提供的 API 密钥。

### 交付文件

- `outputs/audit_v3/judge_gpt-6_1-sol.jsonl`
- `outputs/audit_v3/judge_claude-opus-5-5.jsonl`
- `outputs/audit_v3/judge_claude-opus-5.jsonl`
- `outputs/audit_v3/report.json`
- `outputs/audit_v3/report.md`
- `outputs/audit_v3/disagreements.jsonl`
- `outputs/audit_v3/RUN_LOG.md`

### 关键输入校验值

```text
9072f2b2c6611635231751a69dbc6f8a80f454283c76070e7ac00d5403227ec1  docs/audit_runbook_codex.md
a180e79a789f7466b1e5dd8bfb4f89ce312bb02d53942afdbea4efeb50f28ecd  scripts/audit/prompt.py
e5f041e0bc781902e889142a7c4a53ebcea54e130adb42a316195243f31d6e73  scripts/audit/report.py
678da72a59ee9c0ea628af6a2316088d7d79bedf5079efb9cae4b040232b0a30  outputs/audit_v3/items.jsonl
```
