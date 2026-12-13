"""任务图谱分析：按类别（mine / kill / craft2x2 / craft3x3 / smelt）回答四个问题。

  1. 提升空间在哪：初始模型成功率，按任务池大小加权后各类占总提升空间的比例
  2. 组内比较有没有梯度：8 局一组时全成功 / 全失败（GROW 类方法梯度恒为 0）的概率
  3. 失败停在哪个阶段：按类别定义的失败阶段分布（由在线检测器给出；检测器另行抽查核对）
  4. 中间状态能否提前预测成败（不循环）：只看前 T0 轮、只保留到第 T0 轮还没结束的局，
     里程碑价值只用同类其他任务标定（离开任务），在同一任务内部比较后来成功与失败的局（任务内 AUC）

输入：outputs/rl_runs/eval_r2_grow_s0_atlas_c*/episodes.jsonl（每局带 ms、fam、stage）；
      熔炼另用 eval_r2_grow_s0_r4probe2_c*（35 个熔炼任务各 8 局，没有 stage 字段）。
      类别与任务池大小：configs/atlas_meta.json（make_atlas_tasks.py 写出）。
用法：PYTHONPATH=src python scripts/rl/analyze_atlas.py [--out outputs/rl_runs/atlas_analysis.json]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import r4_offline as O  # noqa: E402  离开任务的提升量价值（与 advantage._LiftTables 一致）

GAMMA, DONE, WRONG = 0.995, 9, 7
FAMS = ["craft3x3", "craft2x2", "mine", "kill", "smelt"]


def load(meta):
    cat = meta["category"]
    eps = []
    for tag in ("atlas", "r4probe2"):
        for f in sorted(RUNS.glob(f"eval_r2_grow_s0_{tag}_c*/episodes.jsonl")):
            for line in open(f):
                e = json.loads(line)
                if e["split"] != "val" or not e.get("ms"):
                    continue
                c = cat.get(e["task"])
                if c is None or (tag == "r4probe2" and c != "smelt"):
                    continue  # r4probe2 的合成任务是按难度挑的，不是随机样本；图谱只用它的熔炼部分
                e["cat"] = c
                e["ms"] = [int(m) for m in e["ms"]]
                eps.append(e)
    return eps


def failure_stage(e):
    """按类别定义的失败阶段（只对失败局）。"""
    c, ms = e["cat"], [m for m in e["ms"] if m != DONE]
    st = e.get("stage") or {}
    far = max(ms or [0])
    if c == "mine":
        return {0: "0 never saw target", 1: "1 saw, not in reach", 2: "2 in reach, never aimed",
                3: "3 aimed/attacked, <50% break", 4: "4 >=50% break, not collected"}.get(far, f"? {far}")
    if c == "kill":
        return {0: "0 no detected damage", 1: "1 light damage", 2: "2 medium damage", 3: "3 heavy damage, not killed"}.get(far, f"? {far}")
    if c == "smelt":
        prog = max([m for m in ms if 2 <= m <= 6] or [0])
        if prog == 0:
            return "w wrong station only" if WRONG in ms else ("1 furnace open, nothing in" if 1 in ms else "0 never opened a GUI")
        lab = {2: "2 input in", 3: "3 fuel in", 4: "4 loaded", 5: "5 burning", 6: "6 result ready, not taken"}[prog]
        return lab + (" (+wrong station)" if WRONG in ms else "")
    # craft2x2 / craft3x3
    gui = st.get("gui")
    if far == 0 and WRONG not in ms:
        return "0 never opened a GUI" if (gui is None or "1" not in gui) else "0 GUI parsed but not a station"
    prog = max([m for m in ms if 2 <= m <= 4] or [0])
    if prog == 0:
        return "w wrong station only" if WRONG in ms else "1 station open, nothing placed"
    return {2: "2 grid started", 3: "3 grid >=50%", 4: "4 grid full / result, not taken"}[prog] + (" (+wrong station)" if WRONG in ms else "")


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, float)
    pos, neg = s[y > .5], s[y < .5]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUNS / "atlas_analysis.json"))
    a = ap.parse_args()
    meta = json.load(open(ROOT / "configs" / "atlas_meta.json"))
    pool = meta["pool_sizes"]
    eps = load(meta)
    by_task = collections.defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e)
    tasks_of = collections.defaultdict(list)
    for t, E in by_task.items():
        tasks_of[E[0]["cat"]].append(t)
    out = {"families": {}}

    # ---- 1 / 2：成功率、提升空间、零梯度组
    print("== 1-2. outcome, headroom, zero-gradient groups (8 rollouts per group)")
    print(f"{'family':9s} {'pool':>5s} {'tasks':>5s} {'eps':>5s} {'mean p':>7s} {'p=0':>5s} {'mixed':>6s} {'p=1':>5s} "
          f"{'all-same':>8s} {'(succ/fail)':>12s} {'headroom':>9s} {'turns succ/fail':>16s}")
    head = {}
    for f in FAMS:
        T = tasks_of.get(f, [])
        if not T:
            continue
        p_raw = np.array([np.mean([e["won"] > .5 for e in by_task[t]]) for t in T])
        p_sh = np.array([(sum(e["won"] > .5 for e in by_task[t]) + .5) / (len(by_task[t]) + 1) for t in T])
        head[f] = pool[f] * (1 - p_raw.mean())
        ts = [e["turns"] for t in T for e in by_task[t] if e["won"] > .5]
        tf = [e["turns"] for t in T for e in by_task[t] if e["won"] <= .5]
        out["families"][f] = {
            "pool": pool[f], "n_tasks": len(T), "n_episodes": sum(len(by_task[t]) for t in T),
            "mean_p": float(p_raw.mean()), "frac_p0": float(np.mean(p_raw == 0)), "frac_p1": float(np.mean(p_raw == 1)),
            "frac_mixed": float(np.mean((p_raw > 0) & (p_raw < 1))),
            "p_all_success": float(np.mean(p_sh ** 8)), "p_all_fail": float(np.mean((1 - p_sh) ** 8)),
            "turns_success_median": float(np.median(ts)) if ts else None,
            "turns_fail_median": float(np.median(tf)) if tf else None}
    tot = sum(head.values())
    for f, r in out["families"].items():
        r["headroom_share"] = head[f] / tot
        print(f"{f:9s} {r['pool']:5d} {r['n_tasks']:5d} {r['n_episodes']:5d} {r['mean_p']:7.2f} {r['frac_p0']:5.2f} "
              f"{r['frac_mixed']:6.2f} {r['frac_p1']:5.2f} {r['p_all_success'] + r['p_all_fail']:8.2f} "
              f"{r['p_all_success']:5.2f}/{r['p_all_fail']:<5.2f} {r['headroom_share']:9.1%} "
              f"{r['turns_success_median'] or 0:7.0f}/{r['turns_fail_median'] or 0:<7.0f}")
    w = sum(r["pool"] for r in out["families"].values())
    z = sum(r["pool"] * (r["p_all_success"] + r["p_all_fail"]) for r in out["families"].values()) / w
    print(f"uniform sampling over the pool: {z:.0%} of 8-rollout groups have zero GROW gradient")
    out["zero_gradient_frac_uniform"] = z

    # ---- 3：失败阶段
    print("\n== 3. where failures stop (share of failed episodes; online detectors)")
    for f in FAMS:
        F = [e for t in tasks_of.get(f, []) for e in by_task[t] if e["won"] <= .5]
        if not F:
            continue
        cnt = collections.Counter(failure_stage(e) for e in F)
        out["families"][f]["failure_stages"] = {k: v / len(F) for k, v in cnt.items()}
        print(f"-- {f} ({len(F)} failed episodes)")
        for k, v in sorted(cnt.items()):
            print(f"     {k:42s} {v / len(F):6.1%}")
        if f.startswith("craft"):
            S = [e for t in tasks_of[f] for e in by_task[t] if e["won"] > .5]
            rb = lambda E: np.mean([("1" in ((e.get("stage") or {}).get("rb") or "")) for e in E]) if E else float("nan")  # noqa: E731
            out["families"][f]["recipe_book_use"] = {"success": rb(S), "failure": rb(F)}
            print(f"     recipe book seen at least once: successes {rb(S):.0%}, failures {rb(F):.0%}")

    # ---- 4：早期预测力（不循环）
    print("\n== 4. do intermediate states predict the outcome early? (within-task AUC, leave-task-out values)")
    recs = []
    for e in eps:
        ms = e["ms"]
        H = len(ms) - 1
        R = float(e["won"] > .5)
        g = collections.defaultdict(list)
        for u in range(H):
            g[ms[u]].append(GAMMA ** (H - 1 - u) * R)
        fam_key = "craft" if e["cat"].startswith("craft") else e["cat"]
        recs.append(dict(task=e["task"], fam=fam_key, cat=e["cat"], R=R, H=H, ms=ms, stage=e.get("stage") or {},
                         g={m: float(np.mean(v)) for m, v in g.items()}))
    rtask = collections.defaultdict(list)
    for r in recs:
        rtask[r["task"]].append(r)
    vfun = {t: O.value_lift([q for q in recs if q["task"] != t] + Q, Q[0], hide_task_outcomes=True) for t, Q in rtask.items()}
    for f in FAMS:
        res = {}
        for T0 in (10, 20, 40):
            feats, n_t, n_e = collections.defaultdict(list), 0, 0
            for t in tasks_of.get(f, []):
                alive = [r for r in rtask[t] if r["H"] > T0]
                if len({r["R"] for r in alive}) < 2:
                    continue
                n_t += 1
                n_e += len(alive)
                V = vfun[t]
                rows = []
                for r in alive:
                    pre = [m for m in r["ms"][:T0 + 1] if m != DONE]
                    rb = (r["stage"].get("rb") or "")[:T0 + 1]
                    rows.append((V(pre[-1]) - V(r["ms"][0]), float("1" in rb), r["R"]))
                arr = np.array(rows)
                for j, name in enumerate(("milestone_lift", "recipe_book")):
                    feats[name].append((arr[:, j] - arr[:, j].mean(), arr[:, 2]))
            if not n_t:
                continue
            res[T0] = {"n_tasks": n_t, "n_episodes": n_e}
            for name, L in feats.items():
                res[T0][name] = auc(np.concatenate([x for x, _ in L]), np.concatenate([y for _, y in L]))
        out["families"].setdefault(f, {})["early_auc"] = res
        line = "  ".join(f"T0={T0}: lift {v['milestone_lift']:.2f}" + (f" rb {v['recipe_book']:.2f}" if f.startswith("craft") else "")
                         + f" ({v['n_tasks']}t/{v['n_episodes']}e)" for T0, v in res.items())
        print(f"{f:9s} {line}")
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
