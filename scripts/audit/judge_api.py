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


def call(base: str, key: str, model: str, img_b64: str, text: str, timeout: int = 150) -> str:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ]},
        ],
        "max_completion_tokens": 4096,
    }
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
    a = ap.parse_args()
    root = Path(a.audit)
    base = os.environ.get("CIYUAN_BASE_URL", "http://10.40.1.215:4407/v1").rstrip("/")
    key = load_key(a.key_file)
    short = a.model.split("/")[-1].replace(".", "_")
    out_f = root / f"judge_{short}.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()
    items = [json.loads(l) for l in open(root / "items.jsonl")]
    todo = [it for it in items if it["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} items to judge with {a.model} via {base}", flush=True)
    lock = threading.Lock()

    def work(it):
        b64 = base64.b64encode(open(root / it["image"], "rb").read()).decode("ascii")
        text = build_prompt(it)
        last = None
        for attempt in range(4):
            try:
                raw = call(base, key, a.model, b64, text)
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
