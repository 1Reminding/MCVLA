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
from analyze_clean import C, model  # noqa: E402


def mean_over(models, split):
    keys = set.intersection(*[set(m[split]) for m in models])
    return {k: (models[0][split][k][0], models[0][split][k][1], float(np.mean([m[split][k][2] for m in models]))) for k in keys}


def report(a, b, pool, label):
    keys = sorted(set(a) & set(b))
    assert all(a[k][0] == b[k][0] for k in keys)
    print(f"  {label}: {len(keys)} paired episodes")
    eb = en = W = 0.0
    for f in FAMS + ["all"]:
        ks = [k for k in keys if f == "all" or a[k][1] == f]
        if not ks:
            continue
        bt = collections.defaultdict(list)
        for k in ks:
            bt[a[k][0]].append(b[k][2] - a[k][2])
        lo, hi = cluster_ci(bt)
        pa, pb = np.mean([a[k][2] for k in ks]), np.mean([b[k][2] for k in ks])
        if f != "all":
            eb += pool[f] * pa; en += pool[f] * pb; W += pool[f]
        print(f"    {f:9s} {len(bt):4d} tasks  {pa:.3f} -> {pb:.3f}  {100 * (pb - pa):+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]")
    # 加权总分的区间：按任务整群重抽，每个类别内部重抽
    rng = np.random.default_rng(0)
    by_f = {f: collections.defaultdict(list) for f in FAMS}
    for k in keys:
        by_f[a[k][1]][a[k][0]].append(b[k][2] - a[k][2])
    fams = [f for f in FAMS if by_f[f]]
    Wf = sum(pool[f] for f in fams)
    boots = []
    for _ in range(5000):
        tot = 0.0
        for f in fams:
            ts = list(by_f[f]); idx = rng.integers(0, len(ts), len(ts))
            d = [x for i in idx for x in by_f[f][ts[i]]]
            tot += pool[f] * np.mean(d)
        boots.append(tot / Wf)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"    weighted by the 811-task pool: {eb / W:.3f} -> {en / W:.3f} ({100 * (en - eb) / W:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}])")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", required=True, help="方法组的各次训练（评测名）")
    ap.add_argument("--base", nargs="+", required=True, help="对照组的各次训练（评测名）")
    a = ap.parse_args()
    meta = json.load(open(C / "atlas_meta.json"))
    cat, pool = meta["category"], meta["pool_sizes"]
    test = set(json.load(open(C / "clean_test_tasks.json")))
    trained = set(json.load(open(C / "clean_eval_trained_tasks.json")))
    A = [model(n, cat, test, trained) for n in a.arm]
    B = [model(n, cat, test, trained) for n in a.base]
    for split in ("unseen", "trained"):
        print(f"\n=== [{split} tasks] mean of {a.arm} vs mean of {a.base}")
        report(mean_over(B, split), mean_over(A, split), pool, "method - baseline")
        for name, runs in (("method", a.arm), ("baseline", a.base)):
            if len(runs) >= 2:
                M = A if name == "method" else B
                report(M[0][split], M[1][split], pool, f"run-to-run ({runs[1]} - {runs[0]})")


if __name__ == "__main__":
    main()
