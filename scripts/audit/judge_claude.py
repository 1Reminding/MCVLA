"""Claude 评审：用 Anthropic Messages API 独立判断抽查片段（图片以 base64 PNG 传入）。

凭据：按 SDK 默认顺序读取（ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login` 的配置）。
已开启服务端拒答回退（server-side fallback，fallbacks="default"）。
用法：python scripts/audit/judge_claude.py --audit outputs/audit_v1 [--model claude-opus-5-5]
输出：<audit>/judge_claude.jsonl（可断点续跑：已有结果的条目会跳过）
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import JSON_SCHEMA, SYSTEM, build_prompt, parse_answer  # noqa: E402


def judge(client, model: str, img_b64: str, text: str):
    resp = client.beta.messages.create(
        model=model,
        max_tokens=2048,
        system=SYSTEM,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JSON_SCHEMA}},
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                {"type": "text", "text": text},
            ],
        }],
    )
    if resp.stop_reason == "refusal":
        cat = resp.stop_details.category if resp.stop_details else None
        return {"label": None, "confidence": None, "reason": f"refusal ({cat})"}, resp.model
    text_out = "".join(b.text for b in resp.content if b.type == "text")
    return parse_answer(text_out), resp.model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="outputs/audit_v1")
    ap.add_argument("--model", default="claude-opus-5-5")
    a = ap.parse_args()
    root = Path(a.audit)
    items = [json.loads(l) for l in open(root / "items.jsonl")]
    out_f = root / "judge_claude.jsonl"
    done = {json.loads(l)["id"] for l in open(out_f)} if out_f.exists() else set()

    client = anthropic.Anthropic(max_retries=4)
    with open(out_f, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            b64 = base64.standard_b64encode(open(root / it["image"], "rb").read()).decode("utf-8")
            try:
                ans, used = judge(client, a.model, b64, build_prompt(it))
            except anthropic.RateLimitError as e:
                print("rate limited, stop here and rerun later:", e)
                break
            except anthropic.APIStatusError as e:
                ans, used = {"label": None, "confidence": None, "reason": f"api error {e.status_code}"}, None
            except anthropic.APIConnectionError as e:
                print("connection error, stop here and rerun later:", e)
                break
            f.write(json.dumps({"id": it["id"], **ans, "model": used}) + "\n")
            f.flush()
            print(it["id"], ans.get("label"))


if __name__ == "__main__":
    main()
