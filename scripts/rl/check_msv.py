"""msv_advantage（v3 里程碑价值信用）的自检。纯 CPU，合成数据，几秒钟。

检查设计文档里依赖的性质：
  1. 可伸缩：Σ_u γ^u δ_u = γ^(H−1)·R − V(m_0)（任意 λ）
  2. 刷里程碑无利可图：λ=1 时，结果相同的两局，来回反复进出某个里程碑的那局，开局轮的过程优势不比直接走的高
  3. 留一：改变第 j 局自己的结果，不改变第 j 局用到的 V
  4. 里程碑没有信息（全程同一个里程碑）时，退化为 GROW（逐行完全相等）
  5. 门控：里程碑能预测结果的族 ρ > 0；里程碑与结果无关的族 ρ = 0，且该族优势与 GROW 完全相等
  6. 全败组：GROW 优势为 0；过程优势组内均值为 0，推进的那一轮为正
  7. 跨步缓存只保留最近 horizon 步
  8. 训练器复制 / 打乱行时，按 turn_idx 对齐不出错
以上在 value_mode="shrink"（第三轮）与 "lift"（第四轮）下都检查（3 只对 shrink）。lift 另加：
  9. 全失败任务的过程信用不随缓存里该任务的失败局数变化（不衰减）
 10. 全失败任务里：常见的推进（进入装好料的状态）为正、罕见的陷阱（进错工作台）为负
 11. 留一是精确的：改变第 j 局自己的结果与回报，第 j 局用到的 V 完全不变
 12. 全成功 / 只有一局的任务：数值有限
用法：PYTHONPATH=src python scripts/rl/check_msv.py
"""
from __future__ import annotations

import numpy as np
import torch

from mcvla.rl import advantage as A

GAMMA = 0.995
RNG = np.random.default_rng(0)


def batch(trajs):
    """trajs: [(uid, fam, task, ms 序列(长度 H+1), R)] → msv_advantage 的输入。"""
    uid, tu, ti, G, ms = [], [], [], [], []
    for k, (u, fam, task, m, R) in enumerate(trajs):
        H = len(m) - 1
        for t in range(H):
            uid.append(u); tu.append(f"t{k}"); ti.append(t)
            G.append(GAMMA ** (H - 1 - t) * R)
            ms.append(dict(fam=fam, task=task, ms=list(m)) if t == H - 1 else None)
    o = np.empty(len(ms), dtype=object)
    o[:] = ms
    return (torch.tensor(G, dtype=torch.float32), torch.ones(len(G), 2), np.array(uid, dtype=object),
            np.array(tu, dtype=object), np.array(ti), o)


MODE = "shrink"


def run(trajs, **kw):
    G, mask, uid, tu, ti, ms = batch(trajs)
    kw.setdefault("value_mode", MODE)
    kw.setdefault("bank", A.MilestoneValueBank())
    kw.setdefault("update_bank", False)
    adv, _, st = A.msv_advantage(G, mask, uid, tu, ti, ms, gamma=GAMMA, **kw)
    grow = A.grow_advantage(G, mask, uid)[0][:, 0].numpy()
    return adv[:, 0].numpy(), grow, st, tu


def informative_group(uid, fam, task, n=8, H=30):
    """像真实的挖掘任务：成功的局很快找到目标（0 → 1 → 2）；失败的局大多一直找不到（停在 0），少数走到 1。"""
    out = []
    for i in range(n):
        R = float(i % 2 == 0)
        if R:
            k = int(RNG.integers(1, 4))
            m = [0] * k + [1] * 3 + [2] * (H - k - 4) + [9, 9]
        elif i % 4 == 1:
            m = [0] * (H + 1)
        else:
            k = int(RNG.integers(15, 25))
            m = [0] * k + [1] * (H + 1 - k)
        out.append((uid, fam, task, m[:H + 1], R))
    return out


def main():
    global MODE
    ok = True
    for MODE in ("shrink", "lift"):
        print(f"== value_mode={MODE}")
        ok &= suite(MODE)
    print("== lift-only")
    ok &= lift_suite()
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    raise SystemExit(0 if ok else 1)


def suite(mode):
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    trajs = informative_group("g1", "mine", "mine_block:a") + informative_group("g2", "mine", "mine_block:b")
    adv, grow, st, _ = run(trajs, gae_lambda=0.9)
    check("1 telescoping", st["msv/telescope_err_max"] < 1e-9, f"max err {st['msv/telescope_err_max']:.2e}")

    # 2：同一组里加两局成功：一局直接 0→1→2，一局在 1 和 2 之间来回切换；λ=1 时比较两局开局轮的过程项
    H = 30
    straight = [0] * 8 + [1] * 6 + [2] * 15 + [9, 9]
    cyc = [0] * 8 + [1, 2] * 10 + [2] * 1 + [9, 9]
    # 同任务先放 10 步的历史数据进缓存，使两局各自的留一估计几乎相同（否则差异来自留一，不是来自路径）
    bank2 = A.MilestoneValueBank(horizon=20)
    for s in range(10):
        run(informative_group(f"h{s}", "mine", "mine_block:c"), bank=bank2, update_bank=True)
    base = informative_group("g3", "mine", "mine_block:c", n=6)
    tr = base + [("g3", "mine", "mine_block:c", straight[:H + 1], 1.0), ("g3", "mine", "mine_block:c", cyc[:H + 1], 1.0)]
    adv1, grow1, st1, tu1 = run(tr, bank=bank2, gae_lambda=1.0, fixed_rho={"mine": 1.0}, renorm=False)
    proc = adv1 - grow1
    first = {t: np.where(tu1 == t)[0][0] for t in (f"t{len(base)}", f"t{len(base) + 1}")}
    a_s, a_c = proc[first[f"t{len(base)}"]], proc[first[f"t{len(base) + 1}"]]
    check("2 no gain from cycling", abs(a_c - a_s) < 0.01 * abs(a_s), f"straight {a_s:.4f} cycling {a_c:.4f}")

    if mode == "shrink":  # 3 只针对 shrink 的近似留一（lift 的精确留一见 11）
        # 3：留一。翻转第 0 局的结果，看它自己的 V 序列是否不变（用 λ=0 的 δ 反推 V 太绕，这里直接调内部函数）
        recs = [dict(fam="mine", task="x", R=R, g={0: 0.3 * R, 1: 0.6 * R, 2: 0.9 * R}) for R in (1, 0, 1, 0, 1)]
        tabs = A._value_tables(recs)
        v_before = [A._loo_value(recs[0], m, tabs, 4.0, 2.0) for m in (0, 1, 2)]
        recs2 = [dict(r) for r in recs]
        recs2[0] = dict(fam="mine", task="x", R=0, g={0: 0.0, 1: 0.0, 2: 0.0})
        tabs2 = A._value_tables(recs2)
        v_after = [A._loo_value(recs2[0], m, tabs2, 4.0, 2.0) for m in (0, 1, 2)]
        # 族先验 p_f 含自身（影响很小，设计如此），所以只要求任务级部分不变：用 kappa_fam→∞ 的极限近似检查差异很小
        check("3 leave-one-out", np.allclose(v_before, v_after, atol=0.02), f"{np.round(v_before, 3)} vs {np.round(v_after, 3)}")

    # 4：全程同一里程碑 → 过程项为 0 → 与 GROW 相同
    flat = [("g4", "craft", "craft_item:z", [1] * 21, float(i < 3)) for i in range(8)]
    adv4, grow4, _, _ = run(flat, fixed_rho={"craft": 1.0})
    check("4 flat milestones == GROW", np.allclose(adv4, grow4, atol=1e-5), f"max |diff| {np.abs(adv4 - grow4).max():.2e}")

    # 5：门控
    noise = []
    for g in range(4):
        for i in range(8):
            m = list(RNG.integers(0, 3, size=31))
            m = [int(x) for x in m]
            noise.append((f"n{g}", "kill", f"kill_entity:{g}", m, float(RNG.random() < 0.5)))
    info = []
    for g in range(4):
        info += informative_group(f"i{g}", "mine", f"mine_block:{g}")
    adv5, grow5, st5, tu5 = run(noise + info)
    kill_rows = np.isin(tu5, [f"t{k}" for k in range(len(noise))])
    check("5a gate opens for informative family", st5["msv/rho_mine"] > 0.2, f"rho_mine {st5['msv/rho_mine']:.3f} ev {st5['msv/ev_mine']:.3f}")
    check("5b gate closes for uninformative family", st5["msv/rho_kill"] == 0.0, f"rho_kill {st5['msv/rho_kill']:.3f} ev {st5['msv/ev_kill']:.3f}")
    check("5c closed family == GROW", np.allclose(adv5[kill_rows], grow5[kill_rows], atol=1e-5))

    # 6：全败组：GROW 为 0；过程项组内均值 0，推进轮为正（价值来自另一个有成功的组，同族同任务）
    bank = A.MilestoneValueBank()
    run(informative_group("p1", "mine", "mine_block:q"), bank=bank, update_bank=True)
    fails = [("p2", "mine", "mine_block:q", [0] * 10 + [1] * 21, 0.0) for _ in range(4)] + \
            [("p2", "mine", "mine_block:q", [0] * 31, 0.0) for _ in range(4)]
    adv6, grow6, st6, tu6 = run(fails, bank=bank, fixed_rho={"mine": 1.0})
    progress_row = np.where(tu6 == "t0")[0][9]  # 第 0 局第 9 轮：0 → 1
    check("6a all-fail: GROW is zero", np.allclose(grow6, 0.0))
    check("6b all-fail: centred", abs(adv6.mean()) < 1e-6, f"mean {adv6.mean():.2e}")
    check("6c all-fail: progress turn positive", adv6[progress_row] > 0, f"{adv6[progress_row]:.4f}")

    # 8：训练器补齐 batch 时会复制部分行。复制行必须拿到与原行相同的优势，且不能让后面的轮错位
    trajs8 = informative_group("d1", "mine", "mine_block:d") + informative_group("d2", "mine", "mine_block:e")
    G8, mask8, uid8, tu8, ti8, ms8 = batch(trajs8)
    kw8 = dict(gamma=GAMMA, fixed_rho={"mine": 1.0}, renorm=False, update_bank=False, value_mode=mode)
    base8 = A.msv_advantage(G8, mask8, uid8, tu8, ti8, ms8, bank=A.MilestoneValueBank(), **kw8)
    dup = RNG.choice(len(G8), size=25, replace=True)
    cat = lambda a, b: np.concatenate([a, b])  # noqa: E731
    msd = np.empty(len(G8) + len(dup), dtype=object)
    msd[:] = list(ms8) + [ms8[i] for i in dup]
    perm = RNG.permutation(len(msd))  # 打乱行顺序，确认不依赖行的位置
    dup8 = A.msv_advantage(torch.cat([G8, G8[dup]])[perm], torch.ones(len(msd), 2), cat(uid8, uid8[dup])[perm],
                           cat(tu8, tu8[dup])[perm], cat(ti8, ti8[dup])[perm], msd[perm],
                           bank=A.MilestoneValueBank(), **kw8)
    proc_base = (base8[0][:, 0] - A.grow_advantage(G8, mask8, uid8)[0][:, 0]).numpy()
    inv = np.argsort(perm)
    G_d, uid_d = torch.cat([G8, G8[dup]]), cat(uid8, uid8[dup])
    proc_dup = (dup8[0][:, 0].numpy()[inv] - A.grow_advantage(G_d, torch.ones(len(G_d), 2), uid_d)[0][:, 0].numpy())
    # 复制行会改变组内均值和组内标准差（过程项按组中心化、按 σ_g 缩放），所以只要求每组内是同一个仿射变换
    same = True
    for g_id in set(uid8.tolist()):
        m = uid8 == g_id
        r = np.corrcoef(proc_dup[:len(G8)][m], proc_base[m])[0, 1]
        same &= bool(r > 0.99999)
    same &= bool(np.allclose(proc_dup[len(G8):], proc_dup[:len(G8)][dup], atol=1e-6))
    check("8 duplicated/shuffled rows keep turn alignment", same and dup8[2]["msv/n_len_mismatch"] == 0,
          f"len_mismatch {dup8[2]['msv/n_len_mismatch']}")

    # 7：缓存
    b = A.MilestoneValueBank(horizon=3)
    for s in range(6):
        b.push([dict(fam="mine", task="x", R=1.0, g={0: 1.0})])
    check("7 bank horizon", len(b.records) == 3 and min(r["step"] for r in b.records) == 4)
    return ok


def smelt_family(n_anchor_groups=3, n=8, H=24):
    """同族的有成有败任务（锚点）：成功的局 0→1→4→6→完成；失败的局一半进错工作台（7）后回到 1，一半停在 1。"""
    out = []
    for g in range(n_anchor_groups):
        for i in range(n):
            if i % 2 == 0:
                m = [0] * 2 + [1] * 4 + [4] * 6 + [6] * (H - 14) + [9, 9]
                R = 1.0
            elif i % 4 == 1:
                m = [0] * 2 + [1] * 4 + [7] * 6 + [1] * (H - 11)
                R = 0.0
            else:
                m = [0] * 2 + [1] * (H - 1)
                R = 0.0
            out.append((f"a{g}", "smelt", f"craft_item:anchor{g}", m[:H + 1], R))
    return out


def hard_group(uid, n_progress=6, n_trap=2, H=24):
    """全失败的难任务：多数局推进到 4（装好料）后退回，少数进错工作台（7）。"""
    out = []
    for i in range(n_progress):
        out.append((uid, "smelt", "craft_item:hard", ([0] * 2 + [1] * 4 + [4] * 5 + [1] * (H - 10))[:H + 1], 0.0))
    for i in range(n_trap):
        out.append((uid, "smelt", "craft_item:hard", ([0] * 2 + [1] * 4 + [7] * 5 + [1] * (H - 10))[:H + 1], 0.0))
    return out


def transition_credit(trajs, adv_proc, tu, frm, to):
    """所有 frm→to 转移那一轮的过程项（λ 累加后的值）。"""
    vals = []
    for k, (_, _, _, m, _) in enumerate(trajs):
        rows = np.where(tu == f"t{k}")[0]
        for u in range(len(m) - 1):
            if m[u] == frm and m[u + 1] == to:
                vals.append(adv_proc[rows[u]])
    return np.array(vals)


def lift_suite():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    kw = dict(fixed_rho={"smelt": 1.0}, renorm=False, gae_lambda=0.0)  # λ=0：每轮的过程项就是该轮的 δ
    res = {}
    for mode in ("lift", "shrink"):
        for k in (1, 8):
            bank = A.MilestoneValueBank(horizon=100)
            run(smelt_family(), bank=bank, update_bank=True, value_mode=mode)
            for s in range(k):  # 缓存里攒 k 组同一难任务的失败局
                run(hard_group(f"old{s}"), bank=bank, update_bank=True, value_mode=mode)
            tr = hard_group("now")
            adv, grow, st, tu = run(tr, bank=bank, value_mode=mode, **kw)
            res[(mode, k)] = (adv - grow, tr, tu)
    d1, d8 = res[("lift", 1)][0], res[("lift", 8)][0]
    check("9 lift: all-fail credit does not decay with accumulated failures", np.allclose(d1, d8, atol=1e-9),
          f"max |diff| {np.abs(d1 - d8).max():.2e}")
    for mode in ("lift", "shrink"):
        for k in (1, 8):
            proc, tr, tu = res[(mode, k)]
            up, trap = transition_credit(tr, proc, tu, 1, 4).mean(), transition_credit(tr, proc, tu, 1, 7).mean()
            line = f"{mode:6s} bank {k} groups: 1→4 {up:+.3f}  1→7 {trap:+.3f}"
            if mode == "lift" and k == 8:
                check("10 lift: common progress positive, rare trap negative", up > 0 and trap < 0, line)
            else:
                print(f"       ({line})")

    # 11：精确留一
    recs = [dict(fam="smelt", task="x", R=R, g={0: 0.3 * R, 1: 0.6 * R, 4: 0.9 * R}) for R in (1, 0, 1, 0, 1, 0)]
    recs += [dict(fam="smelt", task="y", R=R, g={0: 0.2 * R, 4: 0.8 * R, 7: 0.1 * R}) for R in (1, 0, 0, 1)]
    v_before = [A._value_fn(recs[0], A._make_tables(recs, "lift"), 4.0, 2.0)(m) for m in (0, 1, 4, 7)]
    recs2 = list(recs)
    recs2[0] = dict(fam="smelt", task="x", R=0.0, g={0: 0.0, 1: 0.0, 4: 0.0})
    v_after = [A._value_fn(recs2[0], A._make_tables(recs2, "lift"), 4.0, 2.0)(m) for m in (0, 1, 4, 7)]
    check("11 lift: leave-one-out is exact", np.allclose(v_before, v_after, atol=1e-12),
          f"{np.round(v_before, 4)} vs {np.round(v_after, 4)}")

    # 12：全成功任务、只有一局的任务
    trajs = [("s", "smelt", "craft_item:easy", [0, 1, 4, 6, 9, 9], 1.0) for _ in range(8)] +             [("o", "smelt", "craft_item:once", [0, 1, 7, 1, 1, 1], 0.0)]
    adv12, _, st12, _ = run(trajs, value_mode="lift", fixed_rho={"smelt": 1.0})
    check("12 lift: all-success / single-episode tasks finite", np.isfinite(adv12).all() and st12["msv/telescope_err_max"] < 1e-9)
    return ok


if __name__ == "__main__":
    main()
