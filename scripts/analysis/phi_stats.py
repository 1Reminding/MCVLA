"""给探测轨迹计算 Φ、切片段，统计「结果与过程不一致」的程度（论文动机数据）。

用法（远端，先 source scripts/env.sh）：
  python scripts/analysis/phi_stats.py outputs/probe_v2 --out outputs/phi_v1
输出：summary.json、trajectories.csv、phi_curves.png、phi_arrays.npz
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), os.environ["OPENHA_ROOT"]]

from mcvla.credit import phi as P  # noqa: E402

EPS = 0.02


def load_traj(d: Path):
    rows = [json.loads(l) for l in open(d / "steps.jsonl")]
    summ = json.load(open(d / "summary.json")) if (d / "summary.json").exists() else None
    return rows, summ


def load_frames(d: Path) -> dict:
    out = {}
    for p in (d / "frames").glob("*.jpg"):
        out[int(p.stem)] = np.asarray(Image.open(p).convert("RGB"))
    return out


def classify(phi, segs):
    lab = []
    for s, e in segs:
        before = phi[s - 1] if s > 0 else phi[0]
        dphi = phi[e - 1] - before
        lab.append(("progress" if dphi > EPS else "regress" if dphi < -EPS else "neutral", e - s, float(dphi)))
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="outputs/phi_v1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from openagents.agents.base_agent import MineCraftAgent
    from openagents.envs.tasks.craft_item import get_available_craft_item_tasks

    craft_tasks = set(get_available_craft_item_tasks())
    mapper, transformer = MineCraftAgent.init_action_mapper_and_transformer()

    trajs = []
    for d in sorted(p.parent for p in Path(a.root).rglob("steps.jsonl")):
        rows, summ = load_traj(d)
        if summ is None:
            continue  # 中途被打断的轨迹
        task = summ["task"]
        fam, target = task.split(":", 1)
        if fam == "craft_item":
            fam = "craft" if task in craft_tasks else "smelt"
        elif fam == "mine_block":
            fam = "mine"
        elif fam == "kill_entity":
            fam = "kill"
        trajs.append(dict(dir=d, rows=rows, summ=summ, task=task, fam=fam, target=target))

    # 第一遍：从成功的挖掘轨迹里估计每种方块的「连续攻击多少步才破坏」
    attacks = {}
    counts = defaultdict(list)
    for t in trajs:
        if t["fam"] == "mine":
            attacks[id(t)] = P.decode_attack(t["rows"], mapper, transformer)
            _, _, info = P.phi_mine(t["rows"], t["target"], attacks[id(t)], {})
            counts[t["target"]] += [c for c in info["break_counts"] if c > 0]
    t_break = {k: float(np.median(v)) for k, v in counts.items() if v}

    recipes_cache = {}
    results, arrays = [], {}
    for t in trajs:
        rows, fam, target = t["rows"], t["fam"], t["target"]
        if fam == "mine":
            phi, phase, info = P.phi_mine(rows, target, attacks[id(t)], t_break)
        elif fam == "kill":
            phi, phase, info = P.phi_kill(rows, target)
        else:
            if target not in recipes_cache:
                recipes_cache[target] = P.load_recipes(os.environ["OPENHA_ROOT"], target)
            recs = recipes_cache[target]
            recs = [r for r in recs if (r.kind == "smelting") == (fam == "smelt")]
            phi, phase, info = P.phi_gui(rows, target, recs, load_frames(t["dir"]), fam == "smelt")
            info = {"n_recipes": len(recs), "layouts": {k: info["layouts"].count(k) for k in set(info["layouts"])}}
        segs = P.segments(phase)
        lab = classify(phi, segs)
        success = bool(t["summ"]["success"])
        T = len(phi)
        done_idx = int(np.argmax(phi >= 1.0)) if (phi >= 1.0).any() else T
        pre = phi[:done_idx] if done_idx > 0 else phi[:1]
        peak = float(pre.max())
        first_peak = int(np.argmax(pre >= peak - 1e-6))
        steps = {k: sum(n for c, n, _ in lab if c == k and True) for k in ("progress", "neutral", "regress")}
        # 只统计完成之前的部分
        lab_pre = [(c, n, dp) for (c, n, dp), (s, e) in zip(lab, segs) if s < done_idx]
        n_pre = sum(n for _, n, _ in lab_pre) or 1
        rec = {
            "task": t["task"], "fam": fam, "rep": t["dir"].parent.name, "success": success, "steps": T,
            "n_segments_pre": len(lab_pre),
            "seg_progress": sum(c == "progress" for c, _, _ in lab_pre),
            "seg_neutral": sum(c == "neutral" for c, _, _ in lab_pre),
            "seg_regress": sum(c == "regress" for c, _, _ in lab_pre),
            "step_frac_progress": sum(n for c, n, _ in lab_pre if c == "progress") / n_pre,
            "step_frac_neutral": sum(n for c, n, _ in lab_pre if c == "neutral") / n_pre,
            "step_frac_regress": sum(n for c, n, _ in lab_pre if c == "regress") / n_pre,
            "peak_phi_before_done": round(peak, 3),
            "final_phi": round(float(phi[-1]), 3),
            "steps_after_peak_before_done": (done_idx - first_peak) if success else None,
            "info": info,
        }
        results.append(rec)
        arrays[f"{fam}/{t['task']}/{rec['rep']}"] = phi

    # 汇总
    def agg(sel):
        if not sel:
            return None
        n_seg = sum(r["n_segments_pre"] for r in sel) or 1
        return {
            "n_traj": len(sel),
            "seg_frac_progress": round(sum(r["seg_progress"] for r in sel) / n_seg, 3),
            "seg_frac_neutral": round(sum(r["seg_neutral"] for r in sel) / n_seg, 3),
            "seg_frac_regress": round(sum(r["seg_regress"] for r in sel) / n_seg, 3),
            "mean_step_frac_progress": round(float(np.mean([r["step_frac_progress"] for r in sel])), 3),
            "mean_step_frac_nonprogress": round(float(np.mean([1 - r["step_frac_progress"] for r in sel])), 3),
            "mean_peak_phi": round(float(np.mean([r["peak_phi_before_done"] for r in sel])), 3),
            "mean_final_phi": round(float(np.mean([r["final_phi"] for r in sel])), 3),
        }

    summary = {"eps": EPS, "t_break": t_break, "by_outcome": {}, "by_family": {}}
    for ok in (True, False):
        summary["by_outcome"]["success" if ok else "failure"] = agg([r for r in results if r["success"] == ok])
    for fam in ("mine", "kill", "craft", "smelt"):
        for ok in (True, False):
            summary["by_family"][f"{fam}/{'success' if ok else 'failure'}"] = agg(
                [r for r in results if r["fam"] == fam and r["success"] == ok])
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    with open(out / "trajectories.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in results[0] if k != "info"] + ["info"])
        w.writeheader()
        for r in results:
            w.writerow({**r, "info": json.dumps(r["info"])})
    np.savez_compressed(out / "phi_arrays.npz", **{k.replace("/", "|"): v for k, v in arrays.items()})

    print(json.dumps(summary, indent=1))
    try:
        import matplotlib
    except ImportError:
        return  # 远端环境没有 matplotlib：用 scripts/analysis/plot_phi.py 在本地画
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
    for ax, fam in zip(axes, ("mine", "kill", "craft", "smelt")):
        for r in results:
            if r["fam"] != fam:
                continue
            y = arrays[f"{fam}/{r['task']}/{r['rep']}"]
            ax.plot(y, lw=1.1, ls="-" if r["success"] else "--", color="#2a7" if r["success"] else "#c44", alpha=0.75)
        ax.set_title(fam)
        ax.set_xlabel("env step")
    axes[0].set_ylabel("Φ")
    fig.tight_layout()
    fig.savefig(out / "phi_curves.png", dpi=110)


if __name__ == "__main__":
    main()
