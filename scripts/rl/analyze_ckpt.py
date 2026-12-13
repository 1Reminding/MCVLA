"""新 checkpoint 与 GROW 官方权重在论文评测集上的逐局配对比较。

评测集 = 任务图谱：configs/atlas_tasks.json（120 个随机任务，TAG=atlas，种子基数 50000017，15 份，每任务 8 局）
       + 熔炼 35 个（configs/r4_probe_tasks.json 的前 35 个，TAG=r4probe2，种子基数 40000003，8 份）。
新 checkpoint 用同样的任务表、种子基数和分份重跑（TAG = <基线 TAG>_<名字>），于是 (份号, env_id) 一一对应同一任务、同一种子。
输出：各类别成功率与配对差（按任务整群自助法的 95% 区间），以及按 811 个任务的类别比例加权的基准总分估计。
用法：python scripts/rl/analyze_ckpt.py --name v1 [--name v2 ...]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"
FAMS = ["craft3x3", "craft2x2", "mine", "kill", "smelt"]


def episode_records(tag):
    import re
    # 目录名必须是 eval_<实验>_s<步数>_<tag>_c<份号数字>。只用通配符 *_{tag}_c* 时，tag=atlas 会把
    # atlas_c2g_c0（评测名以 c 开头的模型）也当成 GROW 的结果读进来并覆盖同一份号（2026-11-28 发现并修复）
    pat = re.compile(rf"^eval_.+_s\d+_{re.escape(tag)}_c(\d+)$")
    for f in sorted(RUNS.glob(f"eval_*_s*_{tag}_c*/episodes.jsonl")):
        m = pat.match(f.parent.name)
        if m is None:
            continue
        for line in open(f):
            e = json.loads(line)
            if e.get('split') == 'val':
                yield m.group(1), e


def invalid_episode(e):
    return bool(e.get('eval_invalid') or e.get('infra_error') or e.get('terminal_reason') == 'infra_error')


def invalid_pairs(tag):
    return {(e['task'], int(e['seed'])) for _, e in episode_records(tag) if invalid_episode(e)}


def load(tag, cat, smelt_only=False, excluded_pairs=None):
    d = {}
    excluded_pairs = excluded_pairs or set()
    for ch, e in episode_records(tag):
        c = cat.get(e["task"])
        if e["split"] != "val" or c is None or (smelt_only and c != "smelt"):
            continue
        if invalid_episode(e) or (e['task'], int(e['seed'])) in excluded_pairs:
            continue
        d[(tag.split("_")[0], ch, int(e["env_id"]))] = (e["task"], c, float(e["won"] > .5))
    return d


def cluster_ci(by_task, n=10000, seed=0):
    ts = list(by_task)
    if not ts:
        return float("nan"), float("nan")
    s = np.array([np.sum(by_task[t]) for t in ts])
    c = np.array([len(by_task[t]) for t in ts])
    idx = np.random.default_rng(seed).integers(0, len(ts), size=(n, len(ts)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="+", required=True)
    a = ap.parse_args()
    meta = json.load(open(ROOT / "configs" / "atlas_meta.json"))
    cat, pool = meta["category"], meta["pool_sizes"]
    tags = [tag + (f'_{name}' if name else '') for name in ['', *a.name] for tag in ('atlas', 'r4probe2')]
    excluded = set().union(*(invalid_pairs(tag) for tag in tags))
    print(f'Common invalid task/seed exclusions: {len(excluded)}')
    base = {**load("atlas", cat, excluded_pairs=excluded), **load("r4probe2", cat, smelt_only=True, excluded_pairs=excluded)}
    out = {}
    for name in a.name:
        new = {**load(f"atlas_{name}", cat, excluded_pairs=excluded), **load(f"r4probe2_{name}", cat, smelt_only=True, excluded_pairs=excluded)}
        keys = sorted(set(base) & set(new))
        assert all(base[k][0] == new[k][0] for k in keys), "task mismatch between baseline and new run"
        print(f"\n=== {name} vs GROW: {len(keys)} paired episodes (baseline {len(base)}, new {len(new)})")
        print(f"{'family':9s} {'tasks':>5s} {'eps':>5s} {'GROW':>6s} {name:>6s} {'diff':>7s} {'95% CI (task cluster)':>22s}")
        rec, est_b, est_n = {}, 0.0, 0.0
        for f in FAMS:
            ks = [k for k in keys if base[k][1] == f]
            if not ks:
                continue
            by_task = collections.defaultdict(list)
            for k in ks:
                by_task[base[k][0]].append(new[k][2] - base[k][2])
            pb = np.mean([base[k][2] for k in ks])
            pn = np.mean([new[k][2] for k in ks])
            lo, hi = cluster_ci(by_task)
            rec[f] = {"tasks": len(by_task), "episodes": len(ks), "grow": pb, "new": pn, "diff": pn - pb, "ci95": [lo, hi]}
            est_b += pool[f] * pb
            est_n += pool[f] * pn
            print(f"{f:9s} {len(by_task):5d} {len(ks):5d} {pb:6.3f} {pn:6.3f} {100 * (pn - pb):+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]")
        W = sum(pool[f] for f in rec)
        by_task = collections.defaultdict(list)
        for k in keys:
            by_task[base[k][0]].append(new[k][2] - base[k][2])
        lo, hi = cluster_ci(by_task)
        print(f"{'all':9s} {len(by_task):5d} {len(keys):5d} {np.mean([base[k][2] for k in keys]):6.3f} "
              f"{np.mean([new[k][2] for k in keys]):6.3f} {100 * np.mean([new[k][2] - base[k][2] for k in keys]):+6.1f} "
              f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}]")
        print(f"benchmark estimate (weighted by the 811-task pool): GROW {est_b / W:.3f} -> {name} {est_n / W:.3f} "
              f"({100 * (est_n - est_b) / W:+.1f} points)")
        out[name] = {"families": rec, "benchmark_grow": est_b / W, "benchmark_new": est_n / W}
    json.dump(out, open(RUNS / "ckpt_vs_grow.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
