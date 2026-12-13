"""给探测轨迹计算 Φ、切片段，统计「结果与过程不一致」的程度，并做敏感性分析和失败模式拆解。

用法（远端，先 source scripts/env.sh）：
  python scripts/analysis/phi_stats.py outputs/probe_v3 [outputs/probe_v2 ...] --out outputs/phi_v2
输出：summary.json（默认设置 + 敏感性 + 失败模式）、trajectories.csv、phi_arrays.npz
本地作图：python scripts/analysis/plot_phi.py outputs/phi_v2/phi_arrays.npz outputs/phi_v2/trajectories.csv out.png
"""
import argparse
import csv
import json
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), os.environ["OPENHA_ROOT"]]

from mcvla.credit import phi as P  # noqa: E402

DEFAULT_EPS, DEFAULT_MAXLEN = 0.02, 20


def load_frames(d: Path) -> dict:
    return {int(p.stem): np.asarray(Image.open(p).convert("RGB")) for p in (d / "frames").glob("*.jpg")}


def seg_metrics(phi, phase, done, eps, max_len):
    segs = P.segments(phase, max_len=max_len)
    T = len(phi)
    done_idx = int(np.argmax(done)) if done.any() else T
    lab = []
    for s, e in segs:
        if s >= done_idx:
            break
        before = phi[s - 1] if s > 0 else phi[0]
        d = phi[min(e, done_idx + 1) - 1] - before
        lab.append(("progress" if d > eps else "regress" if d < -eps else "neutral", min(e, done_idx) - s))
    n = sum(x for _, x in lab) or 1
    pre = phi[:done_idx] if done_idx > 0 else phi[:1]
    peak = float(pre.max())
    return {
        "n_seg": len(lab),
        "seg": {k: sum(c == k for c, _ in lab) for k in ("progress", "neutral", "regress")},
        "step_frac": {k: sum(x for c, x in lab if c == k) / n for k in ("progress", "neutral", "regress")},
        "peak": peak,
        "final": float(phi[-1]),
        "after_peak": done_idx - int(np.argmax(pre >= peak - 1e-6)) if done.any() else None,
    }


def aggregate(recs):
    if not recs:
        return None
    nseg = sum(r["n_seg"] for r in recs) or 1
    return {
        "n_traj": len(recs),
        "seg_frac": {k: round(sum(r["seg"][k] for r in recs) / nseg, 3) for k in ("progress", "neutral", "regress")},
        "mean_step_frac_nonprogress": round(float(np.mean([1 - r["step_frac"]["progress"] for r in recs])), 3),
        "mean_peak": round(float(np.mean([r["peak"] for r in recs])), 3),
        "mean_final": round(float(np.mean([r["final"] for r in recs])), 3),
        "frac_peak_ge_0.5": round(float(np.mean([r["peak"] >= 0.5 for r in recs])), 3),
        "frac_lost_ge_0.2": round(float(np.mean([r["final"] < r["peak"] - 0.2 for r in recs])), 3),
        "median_after_peak": (float(np.median([r["after_peak"] for r in recs if r["after_peak"] is not None]))
                              if any(r["after_peak"] is not None for r in recs) else None),
    }


def key_numbers(recs):
    s = [r for r in recs if r["success"]]
    f = [r for r in recs if not r["success"]]
    a, b = aggregate(s), aggregate(f)
    return {"succ_nonprogress_steps": a and a["mean_step_frac_nonprogress"],
            "succ_regress_segs": a and a["seg_frac"]["regress"],
            "fail_progress_segs": b and b["seg_frac"]["progress"],
            "fail_mean_peak": b and b["mean_peak"],
            "fail_frac_peak_ge_0.5": b and b["frac_peak_ge_0.5"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default="outputs/phi_v2")
    ap.add_argument("--n-random-weights", type=int, default=30)
    ap.add_argument("--recompute", default="", help="逗号分隔的任务族，忽略缓存重算（例如 kill）")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from openagents.agents.base_agent import MineCraftAgent
    from openagents.envs.tasks.craft_item import get_available_craft_item_tasks

    craft_tasks = set(get_available_craft_item_tasks())
    mapper, transformer = MineCraftAgent.init_action_mapper_and_transformer()

    trajs = []
    for root in a.roots:
        for d in sorted(p.parent for p in Path(root).rglob("steps.jsonl")):
            if not (d / "summary.json").exists():
                continue
            summ = json.load(open(d / "summary.json"))
            task = summ["task"]
            if ":" not in task:
                continue  # 自定义任务（如 "craft item crafting_table"）不在四个任务族里
            fam, target = task.split(":", 1)
            fam = {"mine_block": "mine", "kill_entity": "kill"}.get(fam, fam)
            if fam == "craft_item":
                fam = "craft" if task in craft_tasks else "smelt"
            if fam not in ("mine", "kill", "craft", "smelt"):
                continue
            trajs.append(dict(dir=d, summ=summ, task=task, fam=fam, target=target,
                              key=str(d.relative_to(Path(root).parent))))
    print(f"{len(trajs)} trajectories", flush=True)

    cache_f = out / "components.pkl"
    cache = pickle.load(open(cache_f, "rb")) if cache_f.exists() else {}
    redo = set(filter(None, a.recompute.split(",")))
    for t in trajs:
        if t["fam"] in redo:
            cache.pop(t["key"], None)

    # 第一遍：挖掘任务的攻击解码 + 估计破坏所需步数
    rows_of = {}
    counts = defaultdict(list)
    for t in trajs:
        if t["fam"] == "mine" and t["key"] not in cache:
            rows = [json.loads(l) for l in open(t["dir"] / "steps.jsonl")]
            rows_of[t["key"]] = (rows, P.decode_attack(rows, mapper, transformer))
            c = P.components_mine(rows, t["target"], rows_of[t["key"]][1], {})
            counts[t["target"]] += [x for x in c["diag"]["break_counts"] if x > 0]
    t_break = {k: float(np.median(v)) for k, v in counts.items() if v}
    if "__t_break__" in cache:
        t_break = {**cache["__t_break__"], **t_break}
    cache["__t_break__"] = t_break

    recipes_cache = {}
    for i, t in enumerate(trajs):
        if t["key"] in cache:
            continue
        rows = rows_of[t["key"]][0] if t["key"] in rows_of else [json.loads(l) for l in open(t["dir"] / "steps.jsonl")]
        if t["fam"] == "mine":
            attack = rows_of[t["key"]][1] if t["key"] in rows_of else P.decode_attack(rows, mapper, transformer)
            c = P.components_mine(rows, t["target"], attack, t_break)
        elif t["fam"] == "kill":
            c = P.components_kill(rows, t["target"], P.decode_attack(rows, mapper, transformer))
        else:
            if t["target"] not in recipes_cache:
                recipes_cache[t["target"]] = P.load_recipes(os.environ["OPENHA_ROOT"], t["target"])
            recs = [r for r in recipes_cache[t["target"]] if (r.kind == "smelting") == (t["fam"] == "smelt")]
            c = P.components_gui(rows, t["target"], recs, load_frames(t["dir"]), t["fam"] == "smelt")
            c["diag"]["n_recipes"] = len(recs)
        cache[t["key"]] = c
        if i % 20 == 0:
            print(f"  components {i}/{len(trajs)}", flush=True)
            pickle.dump(cache, open(cache_f, "wb"))
    pickle.dump(cache, open(cache_f, "wb"))

    def evaluate(weights=None, eps=DEFAULT_EPS, max_len=DEFAULT_MAXLEN, keep_arrays=False):
        recs, arrays = [], {}
        for t in trajs:
            c = cache[t["key"]]
            phi = P.combine(t["fam"], c, weights)
            m = seg_metrics(phi, c["phase"], c["done"], eps, max_len)
            m.update(task=t["task"], fam=t["fam"], key=t["key"], success=bool(t["summ"]["success"]),
                     steps=int(t["summ"]["steps"]), diag=c["diag"])
            recs.append(m)
            if keep_arrays:
                arrays[t["key"]] = phi
        return recs, arrays

    recs, arrays = evaluate(keep_arrays=True)
    summary = {"n_traj": len(recs), "t_break": t_break, "default": {}, "by_family": {}, "sensitivity": {},
               "failure_modes": {}, "success_rate_by_family": {}}
    for ok in (True, False):
        summary["default"]["success" if ok else "failure"] = aggregate([r for r in recs if r["success"] == ok])
    for fam in ("mine", "kill", "craft", "smelt"):
        fr = [r for r in recs if r["fam"] == fam]
        summary["success_rate_by_family"][fam] = f"{sum(r['success'] for r in fr)}/{len(fr)}"
        for ok in (True, False):
            summary["by_family"][f"{fam}/{'success' if ok else 'failure'}"] = aggregate(
                [r for r in fr if r["success"] == ok])

    # 敏感性分析：权重、阈值、片段长度
    sens = {"default": key_numbers(recs)}
    # 正权重项改为等权；负权重项（v2 的 wrong 惩罚）保持不变
    uniform = {f: {k: (1.0 if v > 0 else v) for k, v in w.items()} for f, w in P.DEFAULT_WEIGHTS.items()}
    sens["uniform_weights"] = key_numbers(evaluate(uniform)[0])
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(a.n_random_weights):
        w = {}
        for f, ws in P.DEFAULT_WEIGHTS.items():
            pos = [k for k, v in ws.items() if v > 0]
            draw = rng.dirichlet(np.array([ws[k] for k in pos]) * 10)
            w[f] = {**{k: v for k, v in ws.items() if v <= 0}, **dict(zip(pos, draw))}
        rand.append(key_numbers(evaluate(w)[0]))
    sens["random_weights_range"] = {k: [round(min(x[k] for x in rand), 3), round(max(x[k] for x in rand), 3)]
                                    for k in rand[0]}
    for eps in (0.01, 0.05):
        sens[f"eps={eps}"] = key_numbers(evaluate(eps=eps)[0])
    for ml in (12, 40):
        sens[f"max_len={ml}"] = key_numbers(evaluate(max_len=ml)[0])
    summary["sensitivity"] = sens

    # 失败模式拆解（成功 vs 失败的诊断量均值）
    def mean_diag(sel, k):
        v = [r["diag"].get(k) for r in sel if isinstance(r["diag"].get(k), (int, float, bool))]
        return round(float(np.mean(v)), 3) if v else None

    diag_keys = {"mine": ["attack_bursts_interrupted", "wasted_attack_steps", "wrong_block_breaks", "frac_target_unseen"],
                 "kill": ["hits", "need_hits", "mean_cooldown_mult", "eff_damage_frac", "health_lost",
                          "hits_ge_need_but_alive", "eff_dmg_ge_hp_but_alive"],
                 "craft": ["frac_no_gui", "frac_wrong_station", "frac_recipe_book", "max_grid",
                           "steps_grid_complete_before_done", "grid_regressions"],
                 "smelt": ["frac_no_gui", "frac_wrong_station", "frac_recipe_book", "steps_result_ready_before_done"]}
    for fam, ks in diag_keys.items():
        for ok in (True, False):
            sel = [r for r in recs if r["fam"] == fam and r["success"] == ok]
            summary["failure_modes"][f"{fam}/{'success' if ok else 'failure'}"] = {k: mean_diag(sel, k) for k in ks}

    # Φ 的预测效度：截至第 t 步的最高 Φ 预测最终成败（只用 t 时尚未结束、尚未完成的轨迹）
    def auc(pos, neg):
        if not pos or not neg:
            return None
        pos, neg = np.array(pos), np.array(neg)
        return round(float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()), 3)

    summary["predictive_auc"] = {}
    for fam in ("all", "mine", "kill", "craft", "smelt"):
        row = {}
        for tt in (50, 100, 200, 300):
            pos, neg = [], []
            for r in recs:
                if fam != "all" and r["fam"] != fam:
                    continue
                y = arrays[r["key"]]
                if len(y) <= tt or y[tt] >= 1.0:
                    continue
                (pos if r["success"] else neg).append(float(y[:tt + 1].max()))
            row[tt] = auc(pos, neg)
        summary["predictive_auc"][fam] = row

    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=str)
    with open(out / "trajectories.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "fam", "rep", "success", "steps", "n_seg", "seg_progress", "seg_neutral", "seg_regress",
                    "step_frac_progress", "peak_phi_before_done", "final_phi", "steps_after_peak_before_done", "diag"])
        for r in recs:
            w.writerow([r["task"], r["fam"], r["key"], r["success"], r["steps"], r["n_seg"], r["seg"]["progress"],
                        r["seg"]["neutral"], r["seg"]["regress"], round(r["step_frac"]["progress"], 3),
                        round(r["peak"], 3), round(r["final"], 3), r["after_peak"], json.dumps(r["diag"], default=str)])
    np.savez_compressed(out / "phi_arrays.npz", **{k.replace("/", "|"): v for k, v in arrays.items()})
    print(json.dumps({k: summary[k] for k in ("success_rate_by_family", "default", "sensitivity", "predictive_auc")}, indent=1))


if __name__ == "__main__":
    main()
