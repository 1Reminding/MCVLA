"""专家迭代（特权提示蒸馏）的数据：从采集时保存的逐轮画面 + 动作文本里，取成功的局，做成状态-动作样本。

每局目录（grow_env 的 MCVLA_DUMP_DIR）：t000.jpg ... t{H}.jpg（第 k 轮开始前看到的画面）+ meta.json
  （won、hinted、task_text = 不带提示的任务描述、actions[k] = 第 k 轮模型输出的动作文本）。
样本 = (画面 t{k}, 不带提示的任务描述, actions[k])：带提示的成功局在这里把提示去掉——
训练的是"不看提示也做出这些动作"的策略（STaR 式 rationalization；与 GROW 冷启动相同的状态-动作分解）。

用法：python scripts/sft/build_rft_data.py --frames outputs/rl_runs/rft1_frames --out outputs/sft/rft1_data.jsonl
"""
import argparse
import collections
import json
import random
from pathlib import Path

END_TOKENS = ("<|im_end|>", "<|endoftext|>")


def clean(text: str) -> str:
    t = text.strip()
    for e in END_TOKENS:
        t = t.replace(e, "")
    return t.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-task", type=int, default=600, help="每个任务最多取多少个样本（防止长轨迹任务主导）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-tasks", default=None, help="任务表 json：这些任务（干净划分的测试集）不进训练数据")
    ap.add_argument("--plain-only", action="store_true", help="只用不带提示的成功局（消融：普通拒绝采样微调）")
    a = ap.parse_args()
    excl = set(json.load(open(a.exclude_tasks))) if a.exclude_tasks else set()
    rng = random.Random(a.seed)
    by_task = collections.defaultdict(list)
    stats = collections.Counter()
    for root in a.frames:
        for d in sorted(Path(root).iterdir()):
            mf = d / "meta.json"
            if not mf.exists():
                stats["no_meta"] += 1
                continue
            m = json.load(open(mf))
            if m["task"] in excl:
                stats["excluded_test_task"] += 1
                continue
            if a.plain_only and m.get("hinted"):
                stats["excluded_hinted"] += 1
                continue
            stats["episodes"] += 1
            stats[f"episodes_{'hint' if m.get('hinted') else 'plain'}"] += 1
            if not m.get("won"):
                continue
            acts = m.get("actions") or []
            stats[f"success_{'hint' if m.get('hinted') else 'plain'}"] += 1
            for k, t in enumerate(acts):
                img = d / f"t{k:03d}.jpg"
                if not t or not img.exists():
                    stats["skipped_turns"] += 1
                    continue
                by_task[m["task"]].append({"image": str(img.resolve()), "task_text": m["task_text"], "response": clean(t),
                                           "task": m["task"], "fam": m.get("fam"), "hinted": bool(m.get("hinted")),
                                           "turn": k, "n_turns": len(acts), "weight": 1.0})
    out = []
    for t, S in by_task.items():
        if len(S) > a.max_per_task:
            S = rng.sample(S, a.max_per_task)
            stats["capped_tasks"] += 1
        out += S
    rng.shuffle(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    fam = collections.Counter(s["fam"] for s in out)
    hint = collections.Counter("hint" if s["hinted"] else "plain" for s in out)
    print(json.dumps({"stats": stats, "samples": len(out), "tasks": len(by_task), "by_family": fam, "by_source": hint}, indent=1))


if __name__ == "__main__":
    main()
