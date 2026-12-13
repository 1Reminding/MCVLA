"""开源评审：用本地 Qwen2.5-VL-32B（vLLM）独立判断抽查片段。

用法（远端，先 source scripts/env.sh）：
  CUDA_VISIBLE_DEVICES=0 python scripts/audit/judge_qwen.py --audit outputs/audit_v1
输出：<audit>/judge_qwen.jsonl
"""
import argparse
import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import SYSTEM, build_prompt, parse_answer  # noqa: E402

MODEL = "/mnt/liyang/xingqinghua/V2A/.storage/models/Qwen2.5-VL-32B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="outputs/audit_v1")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    root = Path(a.audit)
    items = [json.loads(l) for l in open(root / "items.jsonl")]

    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, max_model_len=16384, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 1}, tensor_parallel_size=int(os.environ.get("TP", "1")))
    sp = SamplingParams(temperature=0.0, max_tokens=256)
    convs = []
    for it in items:
        b64 = base64.b64encode(open(root / it["image"], "rb").read()).decode()
        convs.append([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": build_prompt(it)},
            ]},
        ])
    outs = llm.chat(convs, sp)
    with open(root / "judge_qwen.jsonl", "w") as f:
        for it, o in zip(items, outs):
            ans = parse_answer(o.outputs[0].text)
            f.write(json.dumps({"id": it["id"], **ans, "raw": o.outputs[0].text}) + "\n")
    print("wrote", root / "judge_qwen.jsonl")


if __name__ == "__main__":
    main()
