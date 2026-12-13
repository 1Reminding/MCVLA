"""多次训练取平均的比较（阶段 2 主比较：每组两次独立训练，训练序列不同）。

对每个评测局（同一任务、同一种子），先把一组的几次训练取平均（成功率 ∈ {0, 0.5, 1}），再与另一组的平均逐局配对相减；
95% 区间用按任务整群的自助法。同时报告同一组两次训练之间的差（衡量训练本身的随机性，与组间差对照看）。
未见任务 / 训练过的任务两栏分开；总分按 811 个任务的类别比例加权。
用法：python scripts/rl/analyze_seeds.py --arm c2g c2b --base c0g c0b
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ckpt import FAMS, ROOT, cluster_ci  # noqa: E402
from analyze_clean import C, model, compare  # noqa: E402


def mean_over(models, split):
    keys = set(models[0][split])
    if not keys or any(set(m[split]) != keys for m in models):
        raise ValueError(f"Missing or unpaired episodes in seed average: {split}")
    if any(models[0][split][k][:2] != m[split][k][:2] for m in models for k in keys):
        raise ValueError(f"Task mismatch in seed average: {split}")
    return {k: (models[0][split][k][0], models[0][split][k][1], float(np.mean([m[split][k][2] for m in models]))) for k in keys}


def report(a, b, pool, label):
    return compare(a, b, pool, label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", required=True, help="方法组的各次训练（评测名）")
    ap.add_argument("--base", nargs="+", required=True, help="对照组的各次训练（评测名）")
    ap.add_argument("--out", default=None, help="Optional JSON output; console retains the complete report")
    a = ap.parse_args()
    meta = json.load(open(C / "atlas_meta.json"))
    cat, pool = meta["category"], meta["pool_sizes"]
    test = set(json.load(open(C / "clean_test_tasks.json")))
    trained = set(json.load(open(C / "clean_eval_trained_tasks.json")))
    A = [model(n, cat, test, trained) for n in a.arm]
    B = [model(n, cat, test, trained) for n in a.base]
    result = {}
    for split in ("unseen", "trained"):
        print(f"\n=== [{split} tasks] mean of {a.arm} vs mean of {a.base}")
        result[split] = {"mean": report(mean_over(B, split), mean_over(A, split), pool, "method - baseline")}
        for name, runs in (("method", a.arm), ("baseline", a.base)):
            if len(runs) >= 2:
                M = A if name == "method" else B
                result[split][name + "_run_to_run"] = report(M[0][split], M[1][split], pool, f"run-to-run ({runs[1]} - {runs[0]})")
    if a.out:
        json.dump(result, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
