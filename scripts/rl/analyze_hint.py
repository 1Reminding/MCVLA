"""提示检查：同一批任务、同一批种子，初始模型不带提示（hintoff）与带特权提示（hinton，MCVLA_HINT=1）逐局配对比较。

回答：模型会不会利用提示？如果带提示后成功率明显上升（尤其是原本全失败的任务变成有成有败），
"训练时给提示、逐步撤掉"这条路才走得通。
另外单列初始背包与配方不符（配置有误、做不成）的任务。
用法（远端，需要 OPENHA_ROOT）：PYTHONPATH=src python scripts/rl/analyze_hint.py
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"


def load(tag):
    d = {}
    for f in sorted(RUNS.glob(f"eval_r2_grow_s0_{tag}_c*/episodes.jsonl")):
        ch = f.parent.name.rsplit("_c", 1)[1]
        for line in open(f):
            e = json.loads(line)
            if e["split"] == "val":
                d[(ch, int(e["env_id"]))] = e
    return d


def stage_of(e, cat):
    ms = [m for m in (e.get("ms") or []) if m != 9]
    if cat == "smelt":
        if 6 in ms:
            return "result ready, not taken"
        if 7 in ms:
            return "opened inventory (left furnace)"
        if any(2 <= m <= 5 for m in ms):
            return "partly loaded"
        return "nothing put in"
    if 4 in ms:
        return "result ready, not taken"
    if 7 in ms:
        return "wrong station"
    if 2 in ms or 3 in ms:
        return "grid partly filled"
    return "nothing placed"


def cluster_ci(by_task, n=10000, seed=0):
    ts = list(by_task)
    s = np.array([np.sum(by_task[t]) for t in ts])
    c = np.array([len(by_task[t]) for t in ts])
    idx = np.random.default_rng(seed).integers(0, len(ts), size=(n, len(ts)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    meta = json.load(open(ROOT / "configs" / "hintchk_meta.json"))  # task -> [category, atlas p]
    off, on = load("hintoff"), load("hinton")
    keys = sorted(set(off) & set(on))
    bad = [k for k in keys if off[k]["task"] != on[k]["task"] or off[k].get("seed") != on[k].get("seed")]
    print(f"paired episodes {len(keys)} (off {len(off)}, on {len(on)}); task/seed mismatches {len(bad)}; "
          f"hinted flags: off {sum(bool(off[k].get('hinted')) for k in keys)}, on {sum(bool(on[k].get('hinted')) for k in keys)}")
    try:
        from mcvla.rl.hints import ingredients_available
        avail = {t: ingredients_available(t) for t in meta}
    except Exception as ex:  # noqa: BLE001
        print("[warn] cannot check inventories:", ex)
        avail = {t: None for t in meta}
    broken = sorted(t for t, v in avail.items() if v is False)
    print(f"tasks whose initial inventory does not cover the recipe (likely unsolvable as configured): {len(broken)}")
    for t in broken:
        print("   ", t)

    out = {}
    print(f"\n{'group':22s} {'tasks':>5s} {'eps':>5s} {'atlas':>6s} {'off':>6s} {'on':>6s} {'on-off':>7s} {'95% CI (task cluster)':>22s} "
          f"{'all-fail->mixed':>16s}")
    groups = [("craft3x3", lambda t: meta[t][0] == "craft3x3"), ("craft2x2", lambda t: meta[t][0] == "craft2x2"),
              ("smelt", lambda t: meta[t][0] == "smelt"), ("all", lambda t: True),
              ("all, inventory ok", lambda t: avail.get(t) is not False)]
    for name, sel in groups:
        ks = [k for k in keys if sel(off[k]["task"])]
        if not ks:
            continue
        by_task = collections.defaultdict(list)
        per = collections.defaultdict(lambda: [[], []])
        for k in ks:
            t = off[k]["task"]
            by_task[t].append(float(on[k]["won"] > .5) - float(off[k]["won"] > .5))
            per[t][0].append(off[k]["won"] > .5)
            per[t][1].append(on[k]["won"] > .5)
        f_off = np.mean([off[k]["won"] > .5 for k in ks])
        f_on = np.mean([on[k]["won"] > .5 for k in ks])
        atlas = np.mean([meta[t][1] for t in by_task])
        lo, hi = cluster_ci(by_task)
        n_af = sum(1 for t, (a, b) in per.items() if not any(a))
        n_af_mixed = sum(1 for t, (a, b) in per.items() if not any(a) and any(b))
        out[name] = {"tasks": len(by_task), "episodes": len(ks), "atlas": atlas, "off": f_off, "on": f_on,
                     "diff": f_on - f_off, "ci95": [lo, hi], "allfail_tasks_off": n_af, "allfail_to_mixed": n_af_mixed}
        print(f"{name:22s} {len(by_task):5d} {len(ks):5d} {atlas:6.2f} {f_off:6.2f} {f_on:6.2f} {100 * (f_on - f_off):+6.1f} "
              f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}]       {n_af_mixed}/{n_af}")

    print("\n== failures by stage (share of failed episodes), off -> on")
    for cat in ("craft3x3", "craft2x2", "smelt"):
        ks = [k for k in keys if meta[off[k]["task"]][0] == cat]
        for lab, D in (("off", off), ("on", on)):
            F = [D[k] for k in ks if D[k]["won"] <= .5]
            cnt = collections.Counter(stage_of(e, cat) for e in F)
            print(f"  {cat:9s} {lab:3s} ({len(F):3d} failed): " + "  ".join(f"{s} {v / len(F):.0%}" for s, v in sorted(cnt.items())))

    print("\n== per task (off -> on successes of 8)")
    rows = collections.defaultdict(lambda: [0, 0])
    for k in keys:
        t = off[k]["task"]
        rows[t][0] += off[k]["won"] > .5
        rows[t][1] += on[k]["won"] > .5
    for t in sorted(rows, key=lambda t: (meta[t][0], rows[t][1] - rows[t][0])):
        flag = "  [inventory mismatch]" if avail.get(t) is False else ""
        print(f"  {meta[t][0]:9s} {t:45s} {rows[t][0]} -> {rows[t][1]}{flag}")
    json.dump(out, open(RUNS / "hint_check_analysis.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
