"""检查点评测分析：各模型在相同 (种子组, env_id) = 相同 (任务, 种子) 上逐局配对比较。

输入：outputs/rl_runs/eval_<实验>_s<步数>_b<种子基数>/episodes.jsonl（split=val）。
任务表 configs/pilot_eval_tasks.json = 17 个训练任务 + 17 个留出任务，每个任务重复 REPEAT 局。
输出：各模型的成功率（分布内 / 留出 / 合计、按任务族）；模型两两配对差与 95% 自助法置信区间（以局为单位）、各自独赢局数。
用法：python scripts/rl/analyze_eval.py --models r2_grow:0 r2_grow:60 r2_phiseg03:60 [--bases 10000019 20000033] [--rep 2]
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    m = np.random.default_rng(seed).choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--bases", nargs="+", default=["10000019", "20000033"])
    ap.add_argument("--rep", type=int, default=2)
    ap.add_argument("--out", default=str(RUNS / "eval_analysis.json"))
    a = ap.parse_args()
    tasks = json.load(open(ROOT / "configs" / "pilot_eval_tasks.json"))
    train = set(json.load(open(ROOT / "configs" / "pilot_train_tasks.json")))
    expected = [t for t in tasks for _ in range(a.rep)]  # env_id → 任务

    res = {}  # model → {(base, env_id): won}
    meta = {}
    for m in a.models:
        exp, step = m.split(":")
        d = {}
        for b in a.bases:
            f = RUNS / f"eval_{exp}_s{step}_b{b}" / "episodes.jsonl"
            if not f.exists():
                print(f"[missing] {f.parent.name}")
                continue
            for l in open(f):
                r = json.loads(l)
                if r["split"] != "val":
                    continue
                e = int(r["env_id"])
                assert expected[e] == r["task"], f"{f}: env {e} task {r['task']} != {expected[e]}"
                if r.get("seed") is not None:
                    assert int(r["seed"]) == int(b) + e, f"{f}: seed mismatch at env {e}"
                d[(b, e)] = float(r["won"])
        res[m] = d

    out = {"models": {}, "paired": {}}
    for m, d in res.items():
        def rate(keys):
            v = [d[k] for k in keys]
            return (float(np.mean(v)) if v else None, len(v))
        ks = list(d)
        ind = [k for k in ks if expected[k[1]] in train]
        ood = [k for k in ks if expected[k[1]] not in train]
        fam = {}
        for f in ("mine_block", "kill_entity", "craft_item"):
            fam[f] = rate([k for k in ks if expected[k[1]].startswith(f)])
        out["models"][m] = {"all": rate(ks), "train_tasks": rate(ind), "heldout_tasks": rate(ood), "by_family": fam}
    for m1, m2 in itertools.combinations(a.models, 2):
        common = sorted(set(res[m1]) & set(res[m2]))
        rec = {}
        for name, sel in [("all", common), ("train_tasks", [k for k in common if expected[k[1]] in train]),
                          ("heldout_tasks", [k for k in common if expected[k[1]] not in train])]:
            diff = [res[m2][k] - res[m1][k] for k in sel]
            rec[name] = {"diff": float(np.mean(diff)) if diff else None, "ci95": boot_ci(diff), "n": len(diff),
                         f"only_{m2}": int(sum(x > 0 for x in diff)), f"only_{m1}": int(sum(x < 0 for x in diff))}
        out["paired"][f"{m2} - {m1}"] = rec
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for m, s in out["models"].items():
        print(f"{m:16s} all={s['all'][0]:.3f} (n={s['all'][1]})  train-tasks={s['train_tasks'][0]:.3f}  "
              f"held-out={s['heldout_tasks'][0]:.3f}  | " + " ".join(f"{k.split('_')[0]}={v[0]:.2f}" for k, v in s["by_family"].items() if v[0] is not None))
    for k, rec in out["paired"].items():
        print(k)
        for name, v in rec.items():
            extra = ", ".join(f"{x}={v[x]}" for x in v if x.startswith("only_"))
            print(f"   {name:14s} diff={v['diff']:+.3f} 95%CI=[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] n={v['n']}  {extra}")


if __name__ == "__main__":
    main()
