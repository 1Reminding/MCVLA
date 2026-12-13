"""闭环实验的分析：未见任务 / 训练过的任务两栏（对应 GROW 论文 Table 2 的 RL-Unseen / RL-Trained），逐局配对。

未见任务 = configs/clean_test_tasks.json（任务图谱 120 个 + 17 个熔炼），结果来自 TAG atlas[_名字] / r4probe2[_名字]。
训练过的任务 = configs/clean_eval_trained_tasks.json（120 个非熔炼，TAG etr[_名字]；18 个熔炼来自 r4probe2[_名字]）。
GROW 官方权重的 TAG 不带名字后缀。每个模型与 GROW 比，也可与 --ref 指定的模型比（例如 R2 对 R1）。
区间：按任务整群自助法的 95% 区间。总分按 811 个任务的类别比例加权。
用法：python scripts/rl/analyze_clean.py --name r0 r1 r2 [--ref r1]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_ckpt import FAMS, ROOT, cluster_ci, invalid_pairs, load  # noqa: E402

C = ROOT / "configs"


def evaluation_exclusions(names):
    """Apply the union of failed full-episode retries to every compared model."""
    by_model = {}
    for name in dict.fromkeys(names):
        suf = f'_{name}' if name else ''
        by_model[name or 'GROW'] = set().union(*(invalid_pairs(tag + suf) for tag in ('atlas', 'r4probe2', 'etr')))
    excluded = set().union(*by_model.values())
    report = {'policy': 'union_of_invalid_task_seed_pairs_across_all_compared_models',
              'invalid_pairs_by_model': {n: len(v) for n, v in by_model.items()},
              'union_invalid_pairs': len(excluded),
              'excluded_task_seed_pairs': [list(k) for k in sorted(excluded)],
              'note': 'An invalid episode requires a failed full-episode retry. Earlier logs without validity fields cannot retrospectively identify infrastructure failures.'}
    return excluded, report


def model(name, cat, test, trained, excluded_pairs=None):
    suf = f"_{name}" if name else ""
    d = {**load(f"atlas{suf}", cat, excluded_pairs=excluded_pairs),
         **load(f"r4probe2{suf}", cat, smelt_only=True, excluded_pairs=excluded_pairs),
         **load(f"etr{suf}", cat, excluded_pairs=excluded_pairs)}
    out = {"unseen": {}, "trained": {}}
    for k, v in d.items():
        if v[0] in test:
            out["unseen"][k] = v
        elif v[0] in trained:
            out["trained"][k] = v
    return out


def weighted_cluster_ci(a, b, pool, n=10000, seed=0):
    """Resample paired task clusters within each benchmark family."""
    keys = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    boots, total = np.zeros(n), 0.
    for f in FAMS:
        by_task = collections.defaultdict(list)
        for k in keys:
            if a[k][1] == f:
                by_task[a[k][0]].append(b[k][2] - a[k][2])
        if not by_task:
            continue
        means = np.array([np.mean(v) for _, v in sorted(by_task.items())])
        idx = rng.integers(0, len(means), size=(n, len(means)))
        boots += pool[f] * means[idx].mean(1)
        total += pool[f]
    if not total:
        return float('nan'), float('nan')
    return tuple(float(v) for v in np.percentile(boots / total, [2.5, 97.5]))


def paper_columns(a, b):
    columns = {}
    for label, families in [('gather', {'mine'}), ('GUI', {'craft3x3', 'craft2x2', 'smelt'}), ('combat', {'kill'})]:
        tasks = collections.defaultdict(lambda: [[], []])
        for k in sorted(set(a) & set(b)):
            if a[k][1] in families:
                tasks[a[k][0]][0].append(a[k][2])
                tasks[a[k][0]][1].append(b[k][2])
        if not tasks:
            continue
        pa = float(np.mean([np.mean(v[0]) for v in tasks.values()]))
        pb = float(np.mean([np.mean(v[1]) for v in tasks.values()]))
        lo, hi = cluster_ci({t: [np.mean(v[1]) - np.mean(v[0])] for t,v in tasks.items()})
        columns[label] = {'tasks':len(tasks), 'a':pa, 'b':pb, 'diff':pb-pa, 'ci95':[lo,hi]}
        print(f"    paper {label:6s} {len(tasks):4d} tasks  {pa:.3f} -> {pb:.3f}  {100*(pb-pa):+5.1f} [{100*lo:+5.1f}, {100*hi:+5.1f}]")
    return columns


def compare(a, b, pool, label):
    keys = sorted(set(a) & set(b))
    if not keys:
        print(f"  {label}: no paired episodes")
        return None
    assert all(a[k][0] == b[k][0] for k in keys)
    rows, eb, en, W = [], 0.0, 0.0, 0.0
    for f in FAMS + ["all"]:
        ks = [k for k in keys if f == "all" or a[k][1] == f]
        if not ks:
            continue
        bt = collections.defaultdict(list)
        for k in ks:
            bt[a[k][0]].append(b[k][2] - a[k][2])
        # Tasks retain equal weight when an invalid pair leaves fewer than8 trials.
        lo, hi = cluster_ci({t: [np.mean(v)] for t, v in bt.items()})
        by_task = collections.defaultdict(lambda: [[], []])
        for k in ks:
            by_task[a[k][0]][0].append(a[k][2])
            by_task[a[k][0]][1].append(b[k][2])
        pa = float(np.mean([np.mean(v[0]) for v in by_task.values()]))
        pb = float(np.mean([np.mean(v[1]) for v in by_task.values()]))
        if f != "all":
            eb += pool[f] * pa; en += pool[f] * pb; W += pool[f]
        rows.append((f, len(bt), len(ks), pa, pb, lo, hi))
    print(f"  {label}: {len(keys)} paired episodes")
    for f, nt, ne, pa, pb, lo, hi in rows:
        print(f"    {f:9s} {nt:4d} tasks {ne:5d} eps  {pa:.3f} -> {pb:.3f}  {100 * (pb - pa):+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]")
    lo, hi = weighted_cluster_ci(a, b, pool)
    print(f"    weighted by benchmark category counts ({sum(pool.values())} categorized tasks): {eb / W:.3f} -> {en / W:.3f} ({100 * (en - eb) / W:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}])")
    columns = paper_columns(a, b)
    return {"families": {r[0]: {"tasks": r[1], "episodes": r[2], "a": r[3], "b": r[4], "ci95": [r[5], r[6]]} for r in rows}, "weighted": [eb / W, en / W], "weighted_ci95": [lo, hi], "paper_columns": columns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="+", required=True)
    ap.add_argument("--ref", default=None, help="另一个参照模型的名字（除 GROW 之外）")
    ap.add_argument("--invalid-models", nargs="*", default=[], help="Additional model names whose invalid task/seed pairs must be removed from the common evaluation cohort")
    ap.add_argument("--out", default=str(ROOT / "outputs/rl_runs/clean_results.json"))
    a = ap.parse_args()
    meta = json.load(open(C / "atlas_meta.json"))
    cat, pool = meta["category"], meta["pool_sizes"]
    test = set(json.load(open(C / "clean_test_tasks.json")))
    trained = set(json.load(open(C / "clean_eval_trained_tasks.json")))
    excluded, exclusion_report = evaluation_exclusions(['', *a.name, *([a.ref] if a.ref else []), *a.invalid_models])
    print('Evaluation exclusions: ' + json.dumps(exclusion_report, ensure_ascii=False))
    grow = model("", cat, test, trained, excluded)
    ref = model(a.ref, cat, test, trained, excluded) if a.ref else None
    res = {'_evaluation_exclusions': exclusion_report}
    for n in a.name:
        m = model(n, cat, test, trained, excluded)
        res[n] = {}
        for split in ("unseen", "trained"):
            print(f"\n=== {n} [{split} tasks]")
            res[n][f"{split}_vs_grow"] = compare(grow[split], m[split], pool, "vs GROW")
            if ref is not None and n != a.ref:
                res[n][f"{split}_vs_{a.ref}"] = compare(ref[split], m[split], pool, f"vs {a.ref}")
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
