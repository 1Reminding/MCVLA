"""通过 Ciyuan 网关（OpenAI 兼容的 /chat/completions）调用强模型评审抽查片段。

凭据：环境变量 CIYUAN_API_KEY；没有时从 --key-file 读取（默认本地 API/APIKEY.md，该目录已在 .gitignore 中）。
网关：环境变量 CIYUAN_BASE_URL，默认 http://10.40.1.215:4407/v1；使用 SSH 转发时设为 http://127.0.0.1:14407/v1。
用法：python scripts/audit/judge_api.py --audit outputs/audit_v2 --model ciyuan/gpt-6.1-sol --workers 4
输出：<audit>/judge_<模型短名>.jsonl（断点续跑：已有结果的条目跳过）
"""
import argparse
import base64
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import SYSTEM, build_prompt, parse_answer  # noqa: E402


def load_key(key_file: str) -> str:
    k = os.environ.get("CIYUAN_API_KEY")
    if k:
        return k.strip()
    m = re.search(r"[A-Za-z0-9_\-]{20,}", Path(key_file).read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"no API key found in {key_file}")
    return m.group(0)


def call(base: str, key: str, model: str, img_b64: str, text: str, timeout: int = 150, max_tokens: bool = True) -> str:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ]},
        ],
    }
    if max_tokens:
        body["max_completion_tokens"] = 4096
    req = Request(f"{base}/chat/completions", data=json.dumps(body).encode("utf-8"), method="POST",
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                           "X-Client-Request-Id": str(uuid4())})
    with urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="outputs/audit_v2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--key-file", default=str(Path(__file__).resolve().parents[2] / "API" / "APIKEY.md"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（用于连通性测试）")
    ap.add_argument("--no-max-tokens", action="store_true", help="不发送 max_completion_tokens（个别模型返回 400 时使用）")
    ap.add_argument("--only-disagree", nargs=2, default=None, metavar=("JUDGE_A", "JUDGE_B"),
                    help="只评这两个评审结果文件中标签不一致的条目（用于第三方裁决）")
    a = ap.parse_args()
    root = Path(a.audit)
    base = os.environ.get("CIYUAN_BASE_URL", "http://10.40.1.215:4407/v1").rstrip("/")
    key = load_key(a.key_file)
    short = a.model.split("/")[-1].replace(".", "_")
    out_f = root / f"judge_{short}.jsonl"
    # 只有拿到有效标签的条目才算完成；失败的条目重跑时会重试（读取时以最后一条记录为准）
    done = set()
    if out_f.exists():
        last = {j["id"]: j for j in map(json.loads, open(out_f))}
        done = {i for i, j in last.items() if j.get("label") in ("PROGRESS", "NO_CHANGE", "REGRESS")}
    items = [json.loads(l) for l in open(root / "items.jsonl")]
    if a.only_disagree:
        ja, jb = ({j["id"]: j.get("label") for j in map(json.loads, open(root / f))} for f in a.only_disagree)
        valid = ("PROGRESS", "NO_CHANGE", "REGRESS")
        keep = {i for i in ja if ja[i] in valid and jb.get(i) in valid and ja[i] != jb[i]}
        items = [it for it in items if it["id"] in keep]
    todo = [it for it in items if it["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} items to judge with {a.model} via {base}", flush=True)
    lock = threading.Lock()

    def work(it):
        b64 = base64.b64encode(open(root / it["image"], "rb").read()).decode("ascii")
        text = build_prompt(it)
        last = None
        raw, ans = None, None  # 400/401/403/404 会提前跳出循环，先初始化（Codex 执行时发现并修复）
        for attempt in range(4):
            try:
                raw = call(base, key, a.model, b64, text, max_tokens=not a.no_max_tokens)
                ans = parse_answer(raw)
                break
            except HTTPError as e:
                last = f"http {e.code}"
                if e.code in (400, 401, 403, 404):
                    break
            except (URLError, TimeoutError, OSError) as e:
                last = f"conn {e}"
            time.sleep(2 ** attempt * 3)
        else:
            raw, ans = None, None
        if ans is None:
            raw, ans = None, {"label": None, "confidence": None, "reason": f"failed: {last}"}
        with lock:
            with open(out_f, "a") as f:
                f.write(json.dumps({"id": it["id"], **ans, "model": a.model, "raw": raw}) + "\n")
            print(it["id"], ans.get("label"), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))


if __name__ == "__main__":
    main()
