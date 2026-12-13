"""第四轮离线检验：全失败组里过程信用的大小与方向。

两种里程碑价值：
  cur  ：现有 v3（任务级均值向族级收缩，族级向族均值收缩）
  lift ：任务内中心化的"提升量" + 按结果方差 w_t = 4 p_t (1 − p_t) 加权的族级迁移
         V_t(m) = c_t + L_t(m)，L_t(m) = (w_t Σ y + κ L_f(m)) / (w_t N_t(m) + κ)，L_f(m) = Σ w y / (Σ w + κ_f)
         全失败 / 全成功的任务 w_t = 0：自己的结果不提供方向信息，方向完全来自同族其他任务。

检验 1（迁移有效性）：对每个有成有败的任务，把它的结果全部藏起来（离开任务估计），只用同族其他任务标定价值，
         看整局净过程信用 S_j = V(完成前最后状态) − V(开局) 能否在该任务内部区分成败（AUC）。
检验 2（全失败组的信号）：对真正全失败的任务（全部数据，留一），过程项每轮的大小、组内差异。
检验 3（失败局累积后的符号）：把同一全失败任务的失败局复制 8 份放进缓存（≈ 训练中 8 步缓存的典型数量），
         看"进入某里程碑"那一步的 δ：smelt 进入 7（进错工作台）应为负、进入 4/5/6 应为正；craft 进入 4 应为正。
这是第四轮设计（docs/rl_round4_design_20261122.md 第 1 节）的证据。生产代码里的同一估计在 src/mcvla/rl/advantage.py: _LiftTables。
用法：PYTHONPATH=src python scripts/analysis/r4_offline.py <components.pkl> <trajectories.csv>（outputs/phi_v3/）
"""
import csv
import math
import pickle
import sys
from collections import defaultdict

import numpy as np

from mcvla.credit import phi as P  # noqa: E402

GAMMA, LAM, KAPPA, KAPPA_F, FLOOR = 0.995, 0.95, 4.0, 2.0, 0.25
DONE = P.MS_DONE


def build(cache, rows):
    recs = []
    for r in rows:
        c = cache.get(r["rep"])
        if c is None:
            continue
        T = len(c["done"])
        H = math.ceil(T / 4)
        idx = [0] + [min(4 * k + 3, T - 1) for k in range(H)]
        ms = P.debounce(P.milestones(r["fam"], c)[idx]).tolist()
        R = 1.0 if r["success"] == "True" else 0.0
        g = defaultdict(list)
        for u in range(H):
            g[ms[u]].append(GAMMA ** (H - 1 - u) * R)
        pre = [m for m in ms if m != DONE]
        recs.append(dict(key=r["rep"], fam=r["fam"], task=r["task"], R=R, H=H, ms=ms, m0=ms[0],
                         mlast=pre[-1] if pre else DONE, g={m: float(np.mean(v)) for m, v in g.items()}))
    return recs


# ---------- 现有 v3 的价值
def value_cur(pool, r):
    S_t, N_t, S_f, N_f = (defaultdict(float) for _ in range(4))
    tot = defaultdict(lambda: [0.0, 0])
    for q in pool:
        for m, g in q["g"].items():
            S_t[(q["task"], m)] += g; N_t[(q["task"], m)] += 1
            S_f[(q["fam"], m)] += g; N_f[(q["fam"], m)] += 1
            if m != DONE:
                tot[q["fam"]][0] += g; tot[q["fam"]][1] += 1
    pf = tot[r["fam"]][0] / max(tot[r["fam"]][1], 1)

    def V(m):
        vf = (S_f[(r["fam"], m)] + KAPPA_F * pf) / (N_f[(r["fam"], m)] + KAPPA_F)
        return (S_t[(r["task"], m)] + KAPPA * vf) / (N_t[(r["task"], m)] + KAPPA)
    return V


# ---------- 提升量 + 方差加权迁移
def value_lift(pool, r, hide_task_outcomes=False):
    by_task = defaultdict(list)
    for q in pool:
        by_task[q["task"]].append(q)
    c, w = {}, {}
    for t, Q in by_task.items():
        e = [g for q in Q for m, g in q["g"].items() if m != DONE]
        c[t] = float(np.mean(e)) if e else 0.0
        p = float(np.mean([q["R"] for q in Q]))
        w[t] = 4.0 * p * (1.0 - p)
    if hide_task_outcomes:
        w[r["task"]] = 0.0
    Sf, Wf, St, Nt = (defaultdict(float) for _ in range(4))
    for q in pool:
        t = q["task"]
        for m, g in q["g"].items():
            if m == DONE:
                continue
            y = g - c[t]
            if q["fam"] == r["fam"]:
                Sf[m] += w[t] * y; Wf[m] += w[t]
            if t == r["task"]:
                St[m] += y; Nt[m] += 1
    ct = c.get(r["task"], 0.0) if not hide_task_outcomes else 0.0
    wt = w.get(r["task"], 0.0)

    def V(m):
        Lf = Sf[m] / (Wf[m] + KAPPA_F)
        return ct + (wt * St[m] + KAPPA * Lf) / (wt * Nt[m] + KAPPA)
    return V


def proc_turns(r, V):
    ms = r["ms"]
    v = np.array([V(m) for m in ms])
    pre = np.array([m != DONE for m in ms])
    d = np.where(pre[:-1] & pre[1:], v[1:] - v[:-1], 0.0)
    adv, run = np.zeros(r["H"]), 0.0
    for u in reversed(range(r["H"])):
        run = d[u] + LAM * run
        adv[u] = run
    return adv, float(d.sum())


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    pos, neg = s[y > .5], s[y < .5]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main():
    cache = pickle.load(open(sys.argv[1], "rb"))
    rows = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
    recs = build(cache, rows)
    tasks = defaultdict(list)
    for r in recs:
        tasks[r["task"]].append(r)
    fam_of = {t: Q[0]["fam"] for t, Q in tasks.items()}
    print(f"{len(recs)} trajectories, {len(tasks)} tasks")

    print("\n== 检验 1：迁移有效性（藏起该任务的全部结果，只用同族其他任务标定；有成有败的任务内 S_j 对 R_j 的 AUC）")
    for fam in ("mine", "kill", "craft", "smelt"):
        res = {"cur": [], "lift": []}
        n_tasks = 0
        for t, Q in tasks.items():
            if fam_of[t] != fam or len({q["R"] for q in Q}) < 2:
                continue
            n_tasks += 1
            others = [q for q in recs if q["task"] != t]
            for name in res:
                S = []
                for r in Q:
                    V = value_cur(others, r) if name == "cur" else value_lift(others + [q for q in Q if q is not r], r, True)
                    S.append(proc_turns(r, V)[1])
                res[name].append((S, [q["R"] for q in Q]))
        # 合并：任务内中心化后的整体 AUC，以及逐任务 AUC 的均值
        for name, L in res.items():
            s = np.concatenate([np.asarray(S) - np.mean(S) for S, _ in L]) if L else []
            y = np.concatenate([np.asarray(Y) for _, Y in L]) if L else []
            per = [auc(S, Y) for S, Y in L]
            print(f"  {fam:6s} {name:5s} tasks {n_tasks:2d}  pooled-AUC {auc(s, y):.3f}  mean per-task AUC {np.nanmean(per):.3f}")

    print("\n== 检验 2：全失败任务的过程信号（全部数据留一；β=1, ρ=1；组内中心化后 / max(σ_g, 0.25)，σ_g = 0）")
    print(f"  {'task':40s} {'fam':6s}  cur: |a|/turn  spread(net)   lift: |a|/turn  spread(net)   max-ms of failures")
    for t, Q in sorted(tasks.items(), key=lambda kv: (fam_of[kv[0]], kv[0])):
        if any(q["R"] > .5 for q in Q):
            continue
        out = []
        for name in ("cur", "lift"):
            A, net = [], []
            for r in Q:
                pool = [q for q in recs if q is not r]
                V = value_cur(pool, r) if name == "cur" else value_lift(pool, r)
                a, s = proc_turns(r, V)
                A.append(a); net.append(s)
            mu = np.mean(np.concatenate(A))
            x = [np.abs(a - mu).mean() / FLOOR for a in A]
            out.append((np.mean(x), np.ptp(net) / FLOOR))
        mx = [max([m for m in q["ms"] if m != DONE] or [-1]) for q in Q]
        print(f"  {t:40s} {fam_of[t]:6s}  {out[0][0]:12.3f}  {out[0][1]:11.3f}   {out[1][0]:12.3f}  {out[1][1]:11.3f}   {mx}")

    print("\n== 族级提升量 L_f(m)（lift，全部数据）与现有族级价值 V_f(m)（cur）")
    for fam in ("mine", "kill", "craft", "smelt"):
        probe = next(q for q in recs if q["fam"] == fam)
        fake = dict(probe, task="__none__")
        Vl = value_lift(recs, fake)
        Vc = value_cur(recs, fake)
        ms = sorted({m for q in recs if q["fam"] == fam for m in q["ms"] if m != DONE})
        print(f"  {fam:6s} " + "  ".join(f"m{m}: lift {Vl(m):+.3f} / cur {Vc(m):.3f}" for m in ms))

    print("\n== 检验 3：失败局累积后，进入关键里程碑那一步的 δ（均值，正的比例）")
    for fam, targets in (("smelt", (7, 4, 5, 6)), ("craft", (2, 3, 4))):
        hard = [t for t, Q in tasks.items() if not any(q["R"] > .5 for q in Q) and Q[0]["fam"] == fam]
        for name in ("cur", "lift"):
            for rep in (1, 8):
                d_in = defaultdict(list)
                for t in hard:
                    Q = tasks[t]
                    for r in Q:
                        pool = [q for q in recs if q["task"] != t] + [q for q in Q if q is not r] * rep
                        V = value_cur(pool, r) if name == "cur" else value_lift(pool, r)
                        for a, b in zip(r["ms"][:-1], r["ms"][1:]):
                            if a != b and a != DONE and b != DONE:
                                d_in[b].append(V(b) - V(a))
                print(f"  {fam:5s} {name:4s} N≈{3 * rep:2d}: " + "  ".join(
                    f"into {m}: {np.mean(d_in[m]):+.3f} ({np.mean(np.array(d_in[m]) > 0):.0%}+, n={len(d_in[m])})"
                    for m in targets if d_in[m]))


if __name__ == "__main__":
    main()
