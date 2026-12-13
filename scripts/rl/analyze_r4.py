"""第四轮检查点评测分析（判定规则见 docs/rl_round4_design_20261122.md 第 5 节）。

每个臂有两次训练（训练序列 a / b，MCVLA_TRAIN_SEQ = 0 / 1），各评第 50、60 步两个检查点，各两组种子。
配对单位：同一训练序列、同一检查点步数、同一 (种子组, env_id) = 同一 (任务, 种子)。
置信区间：按任务做整群自助法（任务是推广的单位；同一任务的各局不独立），另给两条序列各自的差值（看方向是否一致）。

类别（--cats：analyze_probe.py 写出的 <tag>_analysis.json，任务 → 探测分类；kill 任务为阴性对照）：
  train-hard / train-anchor / held-hard / held-anchor / control-kill；主指标 hard = train-hard ∪ held-hard。
用法：python scripts/rl/analyze_r4.py --arms grow=r4_grow_a,r4_grow_b msvt=r4_msvt_a,r4_msvt_b \
        [--base-model r2_grow:0] [--steps 50 60] [--bases 10000019 20000033] [--tag r4b] [--out x.json]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"


def load(run, step, base, tag, expected):
    f = RUNS / f"eval_{run}_s{step}_{tag}{base}" / "episodes.jsonl"
    if not f.exists():
        print(f"[missing] {f.parent.name}")
        return {}
    d = {}
    for line in open(f):
        r = json.loads(line)
        if r["split"] != "val":
            continue
        e = int(r["env_id"])
        assert expected[e] == r["task"], f"{f}: env {e} task {r['task']} != {expected[e]}"
        d[e] = float(r["won"])
    return d


def cluster_boot(diffs_by_task, n=10000, seed=0):
    """diffs_by_task: {task: [逐局配对差]} → 按任务重抽样的均值差 95% 区间（每个任务权重 = 其局数）。"""
    tasks = list(diffs_by_task)
    if not tasks:
        return float("nan"), float("nan")
    s = np.array([np.sum(diffs_by_task[t]) for t in tasks])
    c = np.array([len(diffs_by_task[t]) for t in tasks])
    idx = np.random.default_rng(seed).integers(0, len(tasks), size=(n, len(tasks)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="name=run_seq_a,run_seq_b")
    ap.add_argument("--base-model", default="r2_grow:0")
    ap.add_argument("--steps", nargs="+", default=["50", "60"])
    ap.add_argument("--bases", nargs="+", default=["10000019", "20000033"])
    ap.add_argument("--rep", type=int, default=2)
    ap.add_argument("--tag", default="r4b")
    ap.add_argument("--tasks", default=str(ROOT / "configs" / "r4_eval_tasks.json"))
    ap.add_argument("--train", default=str(ROOT / "configs" / "r4_train_tasks.json"))
    ap.add_argument("--cats", default=str(RUNS / "r4probe_analysis.json"))
    ap.add_argument("--out", default=str(RUNS / "r4_eval_analysis.json"))
    a = ap.parse_args()
    tasks = json.load(open(a.tasks))
    train = set(json.load(open(a.train)))
    expected = [t for t in tasks for _ in range(a.rep)]
    cls = {r["task"]: r["cls"] for r in json.load(open(a.cats))} if Path(a.cats).exists() else {}

    def cat(t):
        if t.startswith("kill_entity:"):
            return "control-kill"
        c = "hard" if cls.get(t, "").startswith("hard") else "anchor"
        return f"{'train' if t in train else 'held'}-{c}"

    cats = ["train-hard", "held-hard", "train-anchor", "held-anchor", "control-kill"]
    groups = {"hard": ("train-hard", "held-hard"), **{c: (c,) for c in cats}}
    arms = {}
    for spec in a.arms:
        name, runs = spec.split("=")
        arms[name] = runs.split(",")

    # 每个臂：{(序列号, 步数, 种子组, env_id): won}
    data = {}
    for name, runs in arms.items():
        d = {}
        for q, run in enumerate(runs):
            for s in a.steps:
                for b in a.bases:
                    for e, w in load(run, s, b, a.tag, expected).items():
                        d[(q, s, b, e)] = w
        data[name] = d
    bexp, bstep = a.base_model.split(":")
    base = {}
    for b in a.bases:
        for e, w in load(bexp, bstep, b, a.tag, expected).items():
            base[(b, e)] = w

    out = {"rates": {}, "paired": {}}
    print(f"{'':10s} " + " ".join(f"{g:>13s}" for g in groups))
    if base:
        r = {g: np.mean([w for (b, e), w in base.items() if cat(expected[e]) in groups[g]] or [np.nan]) for g in groups}
        out["rates"]["base"] = r
        print(f"{'base':10s} " + " ".join(f"{r[g]:13.3f}" for g in groups))
    for name, d in data.items():
        r = {g: np.mean([w for k, w in d.items() if cat(expected[k[3]]) in groups[g]] or [np.nan]) for g in groups}
        per_seq = {g: [np.mean([w for k, w in d.items() if k[0] == q and cat(expected[k[3]]) in groups[g]] or [np.nan])
                       for q in range(len(arms[name]))] for g in groups}
        out["rates"][name] = {"pooled": r, "per_seq": per_seq}
        print(f"{name:10s} " + " ".join(f"{r[g]:13.3f}" for g in groups)
              + "   per-seq hard " + " / ".join(f"{x:.3f}" for x in per_seq["hard"]))

    names = list(arms)
    ref = names[0]
    for other in names[1:]:
        common = sorted(set(data[ref]) & set(data[other]))
        rec = {}
        for g, cs in groups.items():
            sel = [k for k in common if cat(expected[k[3]]) in cs]
            by_task = collections.defaultdict(list)
            for k in sel:
                by_task[expected[k[3]]].append(data[other][k] - data[ref][k])
            diff = [data[other][k] - data[ref][k] for k in sel]
            per_seq = [float(np.mean([data[other][k] - data[ref][k] for k in sel if k[0] == q] or [np.nan]))
                       for q in range(len(arms[ref]))]
            rec[g] = {"diff": float(np.mean(diff)) if diff else None, "ci95_task_cluster": cluster_boot(by_task),
                      "n_episodes": len(diff), "n_tasks": len(by_task), "per_seq": per_seq}
        did = None
        if rec["hard"]["diff"] is not None and rec["control-kill"]["diff"] is not None:
            did = rec["hard"]["diff"] - rec["control-kill"]["diff"]
        rec["did_hard_minus_control"] = did
        out["paired"][f"{other} - {ref}"] = rec
        print(f"\n{other} - {ref}  (paired; 95% CI = task-cluster bootstrap)")
        for g, v in rec.items():
            if g == "did_hard_minus_control":
                continue
            lo, hi = v["ci95_task_cluster"]
            if v["diff"] is None:
                print(f"   {g:13s}   (no episodes)")
                continue
            print(f"   {g:13s} {100 * v['diff']:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]  tasks {v['n_tasks']:2d} "
                  f"episodes {v['n_episodes']:4d}  per-seq " + " / ".join(f"{100 * x:+.1f}" for x in v["per_seq"]))
        if did is not None:
            print(f"   hard − control-kill (difference in differences): {100 * did:+.1f}")
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
