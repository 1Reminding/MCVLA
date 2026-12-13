"""离线对比三种优势估计（GROW / v1 phi_seg / v3 里程碑价值）在真实 GROW 轨迹上的行为。不需要 GPU，不调用模型。

输入：phi_stats.py 生成的 components.pkl（逐步分量、阶段、完成标记）和 trajectories.csv（任务、是否成功）。
同一任务的几次重复当作一个组（uid）。轨迹按 4 步一轮采样，与训练时 GrowEnvCore.turn_ends 一致（近似）。

用法：PYTHONPATH=src python scripts/analysis/msv_offline.py --cache <components.pkl> --csv <trajectories.csv> [--out x.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from collections import defaultdict

import numpy as np
import torch

from mcvla.credit import phi as P
from mcvla.rl import advantage as A

GAMMA = 0.995


def build(cache, rows):
    recs = []
    for r in rows:
        c = cache.get(r["rep"])
        if c is None:
            continue
        fam, task = r["fam"], r["task"]
        T = len(c["done"])
        n_turns = math.ceil(T / 4)
        idx = [0] + [min(4 * k + 3, T - 1) for k in range(n_turns)]
        phi = P.combine(fam, c)
        ms_step = P.milestones(fam, c)
        recs.append(dict(key=r["rep"], fam=fam, task=task, R=1.0 if r["success"] == "True" else 0.0, H=n_turns,
                         phi=[float(phi[i]) for i in idx], phase=[int(c["phase"][i]) for i in idx],
                         ms=P.debounce(ms_step[idx]).tolist()))
    return recs


def to_batch(recs):
    uid, tu, ti, G, phi, pha, ms = [], [], [], [], [], [], []
    for r in recs:
        for u in range(r["H"]):
            last = u == r["H"] - 1
            uid.append(r["task"]); tu.append(r["key"]); ti.append(u)
            G.append(GAMMA ** (r["H"] - 1 - u) * r["R"])
            phi.append(r["phi"] if last else None); pha.append(r["phase"] if last else None)
            ms.append(dict(fam=r["fam"], task=r["task"], ms=r["ms"]) if last else None)
    obj = lambda x: np.array(x + [None], dtype=object)[:-1]  # noqa: E731  保持一维 object 数组
    return (torch.tensor(G, dtype=torch.float32), torch.ones(len(G), 4), np.array(uid, dtype=object),
            np.array(tu, dtype=object), np.array(ti), obj(phi), obj(pha), obj(ms))


def auc(score, y):
    score, y = np.asarray(score), np.asarray(y)
    pos, neg = score[y > 0.5], score[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cache = pickle.load(open(a.cache, "rb"))
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    recs = build(cache, rows)
    G, mask, uid, tu, ti, phi, pha, ms = to_batch(recs)
    print(f"{len(recs)} trajectories, {len(G)} turns")

    a_grow = A.grow_advantage(G, mask, uid)[0][:, 0].numpy()
    a_v1 = A.phi_seg_advantage(G, mask, uid, tu, ti, phi, pha, lam=0.3, renorm=True)[0][:, 0].numpy()
    a_v1_raw = A.phi_seg_advantage(G, mask, uid, tu, ti, phi, pha, lam=0.3, renorm=False)[0][:, 0].numpy()
    seg_term = (a_v1_raw - a_grow) / 0.3  # v1 的片段优势本身（每轮）
    bank = A.MilestoneValueBank()
    a_v3, _, st = A.msv_advantage(G, mask, uid, tu, ti, ms, bank=bank, update_bank=False)
    a_v3 = a_v3[:, 0].numpy()
    a_v3_raw = A.msv_advantage(G, mask, uid, tu, ti, ms, bank=A.MilestoneValueBank(), update_bank=False,
                               renorm=False)[0][:, 0].numpy()
    proc = a_v3_raw - a_grow  # v3 的过程项本身（每轮，组内已中心化）

    # v1 片段归一化的「放大噪声」：(uid, 段首阶段) 组内原始得分的极差 < 0.01，却被除以标准差放大到单位方差
    seg_groups = defaultdict(list)
    for r in recs:
        for (s, e, ph, d) in A.segment_scores(np.asarray(r["phi"]), np.asarray(r["phase"]), 5, 0.002):
            seg_groups[(r["task"], ph)].append((d, e - s, r["fam"]))
    amp = defaultdict(lambda: [0, 0])
    for g, v in seg_groups.items():
        ds = np.array([x[0] for x in v])
        if len(v) < 2:
            continue
        fam = v[0][2]
        n_turns = sum(x[1] for x in v)
        amp[fam][1] += n_turns
        if ds.max() - ds.min() < 0.01:
            amp[fam][0] += n_turns

    out = {"stats_v3": st, "families": {}}
    pos = 0
    by_traj = {}
    for r in recs:
        idx = np.arange(pos, pos + r["H"])
        pos += r["H"]
        by_traj[r["key"]] = idx
    for fam in ("mine", "kill", "craft", "smelt"):
        F = [r for r in recs if r["fam"] == fam]
        if not F:
            continue
        succ = [r for r in F if r["R"] > 0.5]
        fail = [r for r in F if r["R"] < 0.5]
        # 「整局净信用与结果矛盾」只在有成有败的组里才有意义（全成功/全失败的组内部本来就要分出高低）
        mixed_tasks = {t for t in {r["task"] for r in F}
                       if len({r["R"] for r in F if r["task"] == t}) > 1}
        succ_m = [r for r in succ if r["task"] in mixed_tasks]
        fail_m = [r for r in fail if r["task"] in mixed_tasks]
        net_seg = {r["key"]: float(seg_term[by_traj[r["key"]]].sum()) for r in F}
        net_proc = {r["key"]: float(proc[by_traj[r["key"]]].sum()) for r in F}
        # 片段优势的整局净值是否与结果一致
        fail_pos = float(np.mean([net_seg[r["key"]] > 0 for r in fail_m])) if fail_m else float("nan")
        succ_neg = float(np.mean([net_seg[r["key"]] < 0 for r in succ_m])) if succ_m else float("nan")
        # 过程信号预测结果的能力：完成前平均 Φ（v1）
        pre_phi = [np.mean([p for p, m in zip(r["phi"][:-1], r["ms"][:-1]) if m != P.MS_DONE] or [r["phi"][0]]) for r in F]
        # 失败局里拿到正优势的轮的比例
        def pos_frac(arr, group):
            v = np.concatenate([arr[by_traj[r["key"]]] for r in group]) if group else np.zeros(0)
            return float((v > 0).mean()) if len(v) else float("nan")
        # 里程碑价值表（族级，所有局）
        vt = defaultdict(list)
        for r in F:
            gsum = defaultdict(list)
            for u in range(r["H"]):
                gsum[r["ms"][u]].append(GAMMA ** (r["H"] - 1 - u) * r["R"])
            for m, v in gsum.items():
                vt[m].append(float(np.mean(v)))
        out["families"][fam] = {
            "n": len(F), "success_rate": len(succ) / len(F),
            "v1_noise_amplified_turn_frac": amp[fam][0] / max(amp[fam][1], 1),
            "v1_fail_traj_net_seg_positive": fail_pos, "v1_succ_traj_net_seg_negative": succ_neg,
            "v3_fail_traj_net_proc_positive": float(np.mean([net_proc[r["key"]] > 1e-9 for r in fail_m])) if fail_m else None,
            "v3_succ_traj_net_proc_negative": float(np.mean([net_proc[r["key"]] < -1e-9 for r in succ_m])) if succ_m else None,
            "n_mixed_group_traj": [len(succ_m), len(fail_m)],
            "auc_pre_done_mean_phi": auc(pre_phi, [r["R"] for r in F]),
            "v3_ev": st.get(f"msv/ev_{fam}"), "v3_rho": st.get(f"msv/rho_{fam}"),
            "fail_turns_adv_pos": {"grow": pos_frac(a_grow, fail), "v1": pos_frac(a_v1, fail), "v3": pos_frac(a_v3, fail)},
            "succ_turns_adv_neg": {"grow": float(1 - pos_frac(a_grow, succ)) if succ else None,
                                   "v1": float(1 - pos_frac(a_v1, succ)) if succ else None,
                                   "v3": float(1 - pos_frac(a_v3, succ)) if succ else None},
            "corr_with_grow": {"v1": float(np.corrcoef(np.concatenate([a_v1[by_traj[r["key"]]] for r in F]),
                                                       np.concatenate([a_grow[by_traj[r["key"]]] for r in F]))[0, 1]),
                               "v3": float(np.corrcoef(np.concatenate([a_v3[by_traj[r["key"]]] for r in F]),
                                                       np.concatenate([a_grow[by_traj[r["key"]]] for r in F]))[0, 1])},
            "milestone_value": {int(m): [round(float(np.mean(v)), 3), len(v)] for m, v in sorted(vt.items())},
        }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
