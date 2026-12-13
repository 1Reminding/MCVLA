"""专家迭代的下一轮采集计划（M2：按任务能力分配提示与采样量）。

依据上一轮采集（每局 meta.json：任务、是否带提示、成败）给每个任务估计不带提示 / 带提示的成功率（Beta(1,1) 后验均值），然后：
  - 提示表：不带提示的成功率 < 0.5，且带提示的成功率比不带提示高（提示确实有帮助）的任务 → 这些任务的奇数局带提示；
    其余任务一律不带提示（全量采集发现：已经会做的合成任务，带提示反而略降）。
  - 采样量：不带提示的成功率 < 0.25 的任务在任务表里出现 2 次（多采一倍），已稳定成功（> 0.9）的任务只出现在一半的轮次里。
输出：<out>_tasks.json（采集任务表，含重复）、<out>_hint.json（提示任务表）、<out>_stats.json（每任务估计）。
用法：python scripts/sft/plan_next_round.py --frames outputs/rl_runs/rft1_frames --out configs/rft2
"""
import argparse
import collections
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cnt = collections.defaultdict(lambda: {"plain": [0, 0], "hint": [0, 0]})
    for root in a.frames:
        for mf in Path(root).glob("*/meta.json"):
            m = json.load(open(mf))
            s = cnt[m["task"]]["hint" if m.get("hinted") else "plain"]
            s[0] += int(bool(m.get("won")))
            s[1] += 1
    stats, hint, tasks = {}, [], []
    rng = random.Random(a.seed)
    for t, c in sorted(cnt.items()):
        pp = (c["plain"][0] + 1) / (c["plain"][1] + 2)
        ph = (c["hint"][0] + 1) / (c["hint"][1] + 2) if c["hint"][1] else None
        stats[t] = {"plain": c["plain"], "hint": c["hint"], "p_plain": pp, "p_hint": ph}
        if ph is not None and pp < 0.5 and ph > pp:
            hint.append(t)
        reps = 2 if pp < 0.25 else (1 if pp <= 0.9 or rng.random() < 0.5 else 0)
        tasks += [t] * reps
    rng.shuffle(tasks)
    json.dump(tasks, open(f"{a.out}_tasks.json", "w"), indent=0)
    json.dump(sorted(hint), open(f"{a.out}_hint.json", "w"), indent=0)
    json.dump(stats, open(f"{a.out}_stats.json", "w"), indent=0)
    print(f"tasks {len(cnt)} -> collection list {len(tasks)} entries ({len(set(tasks))} distinct), hinted tasks {len(hint)}")


if __name__ == "__main__":
    main()
