"""优势估计：GROW 基线与 Φ 片段优势（ours）。供 verl 的 compute_advantage 调用。

记号：batch 中每一行是一轮（一次模型输出 = 4 个环境步）。
  uid      ：同一任务的一组 rollout（GRPO 的组）
  traj_uid ：同一局
  turn_idx ：该轮在本局中的序号（从 0 开始）
  phi_traj ：本局每轮结束时的 Φ（长度 = 轮数 + 1，第 0 个为开局），只在本局最后一行非空
  phase_traj：同上，离散阶段编号

grow：r_t = γ^(H−t)·R（compute_step_discounted_returns 已给出），在 uid 组内对所有轮做均值/标准差归一化。
phi_seg：A_t = A_grow,t + λ·A_seg,k(t)
  片段：从某一轮开始，连续处于同一阶段的轮合成一段，最长 max_seg_turns 轮；
  片段得分 d = Φ(段末) − Φ(段首) − c·段长（轮）；
  在 (uid, 段首阶段) 内对片段得分做均值/标准差归一化（每个片段只计一次）；只有一个片段的组，按全组（uid）统计归一化。
  势函数差沿整局求和只剩 Φ(终) − Φ(始)，不改变最优策略。
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


def _norm_by_group(values: np.ndarray, groups: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    out = np.zeros_like(values, dtype=np.float64)
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    for g, idx in by.items():
        v = values[idx]
        if len(idx) == 1:
            out[idx] = 0.0
        else:
            out[idx] = (v - v.mean()) / (v.std() + eps)
    return out


def grow_advantage(step_rewards: torch.Tensor, response_mask: torch.Tensor, uid: np.ndarray, eps: float = 1e-6):
    """GROW：组内（同一任务的所有 rollout 的所有轮）对折扣回报做均值/标准差归一化。"""
    r = step_rewards.detach().cpu().double().numpy()
    a = _norm_by_group(r, np.asarray(uid), eps)
    adv = torch.tensor(a, dtype=torch.float32, device=response_mask.device).unsqueeze(-1) * response_mask
    return adv, adv


def _traj_phi(phi_traj: np.ndarray, phase_traj: np.ndarray, traj_uid: np.ndarray):
    """每局只有最后一行带 phi_traj：按 traj_uid 收集。"""
    phis, phases = {}, {}
    for i, t in enumerate(traj_uid):
        p = phi_traj[i]
        if p is not None and not (isinstance(p, float) and np.isnan(p)) and len(p) > 1:
            phis[t] = np.asarray(p, dtype=np.float64)
            phases[t] = np.asarray(phase_traj[i]) if phase_traj[i] is not None else np.zeros(len(p), dtype=int)
    return phis, phases


def segment_scores(phi: np.ndarray, phase: np.ndarray, max_seg_turns: int, time_cost: float):
    """返回 [(起始轮, 结束轮(不含), 段首阶段, 得分)]。phi/phase 下标 k 表示「第 k 轮开始前」。"""
    n_turns = len(phi) - 1
    segs, s = [], 0
    while s < n_turns:
        e = s + 1
        while e < n_turns and e - s < max_seg_turns and phase[e] == phase[s]:
            e += 1
        d = float(phi[e] - phi[s]) - time_cost * (e - s)
        segs.append((s, e, int(phase[s]), d))
        s = e
    return segs


def phi_pbrs_advantage(step_rewards, response_mask, uid, traj_uid, turn_idx, phi_traj, phase_traj,
                       lam: float = 1.0, eps: float = 1e-6):
    """消融：普通势函数塑形（不按阶段分组）。第 k 轮的塑形回报 = γ^(H−t)·R + λ·(Φ_终 − Φ_k)，
    然后与 grow 一样在 uid 组内归一化。Σ_{j≥k} [Φ_{j+1} − Φ_j] = Φ_终 − Φ_k（γ=1 的塑形可伸缩求和）。"""
    r = step_rewards.detach().cpu().double().numpy().copy()
    uid, traj_uid, turn_idx = np.asarray(uid), np.asarray(traj_uid), np.asarray(turn_idx)
    phis, _ = _traj_phi(np.asarray(phi_traj, dtype=object), np.asarray(phase_traj, dtype=object), traj_uid)
    covered = 0
    for i, (t, k) in enumerate(zip(traj_uid, turn_idx)):
        p = phis.get(t)
        if p is not None and int(k) < len(p) - 1:
            r[i] += lam * float(p[-1] - p[int(k)])
            covered += 1
    a = _norm_by_group(r, uid, eps)
    adv = torch.tensor(a, dtype=torch.float32, device=response_mask.device).unsqueeze(-1) * response_mask
    stats = {"phi_pbrs/coverage": covered / max(len(r), 1), "phi_pbrs/n_traj_with_phi": len(phis)}
    return adv, adv, stats


def phi_seg_advantage(step_rewards, response_mask, uid, traj_uid, turn_idx, phi_traj, phase_traj,
                      lam: float = 0.3, time_cost: float = 0.002, max_seg_turns: int = 5, eps: float = 1e-6,
                      renorm: bool = False):
    """renorm=True：合成后在 uid 组内重新归一化到零均值、单位方差，使优势的量级与 grow 完全相同
    （否则 A_grow + λ·A_seg 的方差约为 1 + λ²，相当于更大的步长，会和信用分配的效果混在一起）。"""
    adv_out, _ = grow_advantage(step_rewards, response_mask, uid, eps)
    uid, traj_uid, turn_idx = np.asarray(uid), np.asarray(traj_uid), np.asarray(turn_idx)
    phis, phases = _traj_phi(np.asarray(phi_traj, dtype=object), np.asarray(phase_traj, dtype=object), traj_uid)
    traj_task = {t: u for t, u in zip(traj_uid, uid)}

    # 所有片段：(uid, 段首阶段) 分组归一化
    seg_rows, seg_vals, seg_groups, seg_uid = [], [], [], []
    for t, phi in phis.items():
        for (s, e, ph, d) in segment_scores(phi, phases[t], max_seg_turns, time_cost):
            seg_rows.append((t, s, e))
            seg_vals.append(d)
            seg_groups.append((traj_task[t], ph))
            seg_uid.append(traj_task[t])
    seg_adv = {}
    if seg_vals:
        vals = np.asarray(seg_vals)
        groups = np.empty(len(seg_groups), dtype=object)
        groups[:] = seg_groups
        a = _norm_by_group(vals, groups, eps)
        # 只有一个片段的阶段组：退回到整个任务组上归一化，避免信息直接丢失
        cnt = defaultdict(int)
        for g in seg_groups:
            cnt[g] += 1
        fallback = _norm_by_group(vals, np.asarray(seg_uid, dtype=object), eps)
        for i, g in enumerate(seg_groups):
            if cnt[g] == 1:
                a[i] = fallback[i]
        for (t, s, e), v in zip(seg_rows, a):
            for k in range(s, e):
                seg_adv[(t, k)] = float(v)

    extra = np.array([seg_adv.get((t, int(k)), 0.0) for t, k in zip(traj_uid, turn_idx)], dtype=np.float32)
    covered = float(np.mean([(t, int(k)) in seg_adv for t, k in zip(traj_uid, turn_idx)])) if len(traj_uid) else 0.0
    adv = adv_out + lam * torch.tensor(extra, device=response_mask.device).unsqueeze(-1) * response_mask
    if renorm:
        base = _norm_by_group(step_rewards.detach().cpu().double().numpy(), uid, eps)  # 与 grow_advantage 相同的每行标量
        row = _norm_by_group(base + lam * extra.astype(np.float64), uid, eps)
        adv = torch.tensor(row, dtype=torch.float32, device=response_mask.device).unsqueeze(-1) * response_mask
    # 诊断：哪些轮没有拿到片段优势（没有 Φ 的局 / 轮序号超出 Φ 长度）
    all_traj = set(traj_uid.tolist())
    max_turn = defaultdict(int)
    for t, k in zip(traj_uid, turn_idx):
        max_turn[t] = max(max_turn[t], int(k))
    len_mismatch = [int(max_turn[t] + 1 - (len(phis[t]) - 1)) for t in phis if max_turn[t] + 1 != len(phis[t]) - 1]
    stats = {"phi_seg/coverage": covered, "phi_seg/n_segments": len(seg_vals),
             "phi_seg/abs_seg_adv_mean": float(np.abs(extra).mean()) if len(extra) else 0.0,
             "phi_seg/n_traj": len(all_traj), "phi_seg/n_traj_with_phi": len(phis),
             "phi_seg/n_traj_turn_len_mismatch": len(len_mismatch),
             "phi_seg/turn_len_mismatch_examples": len_mismatch[:5]}
    return adv, adv, stats


# ============================================================ v3：里程碑价值信用（设计见 docs/credit_design_v3_20261121.md）
# 思路：结果决定「这一局整体该被强化还是削弱」（与 GROW 相同），过程只决定「这份信用落在哪几轮」。
#   1. 里程碑 m(s)：按任务族定义的、由智能体造成且可验证的状态抽象（credit/phi.py: milestones）。
#   2. 里程碑价值 V(m)：不是人工权重，而是在线用结果标定的「处于该里程碑时的平均折扣回报」
#      （本任务近几步的局 + 任务族先验做收缩；计算第 j 局的优势时把第 j 局自己留出去）。
#   3. 过程优势：完成之前的里程碑转移 δ_u = V(m_{u+1}) − V(m_u)，按 λ 向前累加（结果只由 GROW 项给出）。
#      V 只是状态的函数，所以沿一局求和可伸缩（Σ_u δ_u = V(完成前最后状态) − V(m_0)），来回刷里程碑净得 0；
#      里程碑没有信息时过程项恰为 0；不再按阶段除以标准差（v1 那样做会破坏可伸缩性）。
#   4. 可信度 ρ_f：该任务族里「过程项给一局的净信用」与「这一局的结果」在同任务内的相关系数（留一估计），
#      低于 rho_min 的族 ρ_f = 0：过程信用与结果对不上的任务族自动退回 GROW。
#   A = A_grow + β·ρ_f·(Â − 组内均值)/max(σ_g, σ_floor)；结果有成有败的组再整体归一化到单位方差。
from collections import deque  # noqa: E402

MS_DONE = 9


class MilestoneValueBank:
    """跨训练步保存每局的摘要：{里程碑: 该局在这个里程碑上各轮折扣回报的均值}。不存画面，内存很小。"""

    def __init__(self, horizon: int = 8):
        self.horizon = horizon
        self.step = 0
        self.records: deque = deque()

    def pool(self) -> list:
        return list(self.records)

    def push(self, recs: list):
        self.step += 1
        for r in recs:
            r = dict(r)
            r["step"] = self.step
            self.records.append(r)
        while self.records and self.records[0]["step"] <= self.step - self.horizon:
            self.records.popleft()


_BANK = MilestoneValueBank()


def _value_tables(pool: list):
    """求和表：task / fam 级别的 S[m]（各局 g 之和）、N[m]（访问过 m 的局数），以及族先验 p_f。"""
    S_t, N_t, S_f, N_f = (defaultdict(float) for _ in range(4))
    for r in pool:
        for m, g in r["g"].items():
            S_t[(r["task"], m)] += g
            N_t[(r["task"], m)] += 1
            S_f[(r["fam"], m)] += g
            N_f[(r["fam"], m)] += 1
    tot = defaultdict(lambda: [0.0, 0])
    for (f, m), s in S_f.items():
        if m != MS_DONE:
            tot[f][0] += s
            tot[f][1] += N_f[(f, m)]
    p_f = {f: s / max(n, 1) for f, (s, n) in tot.items()}
    return S_t, N_t, S_f, N_f, p_f


def _loo_value(r: dict, m: int, tabs, kappa: float, kappa_fam: float) -> float:
    """留出第 r 局自己之后的 V_task(m)：任务级估计向族级估计收缩，族级估计向族均值收缩。"""
    S_t, N_t, S_f, N_f, p_f = tabs
    task, fam = r["task"], r["fam"]
    own_g = r["g"].get(m)
    og, on = (own_g, 1) if own_g is not None else (0.0, 0)
    vf = (S_f[(fam, m)] - og + kappa_fam * p_f.get(fam, 0.0)) / (N_f[(fam, m)] - on + kappa_fam)
    return (S_t[(task, m)] - og + kappa * vf) / (N_t[(task, m)] - on + kappa)


class _LiftTables:
    """value_mode="lift" 的充分统计量（第四轮，docs/rl_round4_design_20261122.md）。

    V_t(m) = c_t + L_t(m)：
      c_t     本任务各局、各（完成前）里程碑上 g 的均值（任务难度；δ 只用差值，c_t 在一局内抵消）
      y       = g − c_t：在本任务内部，处于 m 比平均好多少（"提升量"）
      w_t     = 4 p_t (1 − p_t)：本任务结果的方差（伯努利的 Fisher 信息，p = 0.5 时为 1）。
              全失败 / 全成功的任务 w_t = 0：它的结果没有方差，不能告诉我们哪个里程碑更好，
              所以既不进入族级估计，也不覆盖族级方向
      L_f(m)  = Σ_t w_t Σ y / (Σ_t w_t N_t(m) + κ_f)：族级提升量，向 0 收缩
      L_t(m)  = (w_t Σ y + κ L_f(m)) / (w_t N_t(m) + κ)
    与 "shrink" 的区别：shrink 把任务级均值 V_t(m) 直接向族级均值收缩；一个一直失败的任务在缓存里攒的失败局越多，
    常去的里程碑的 V 越接近 0，罕见的里程碑仍保留族级值，于是差值被压小、甚至变号（例如进错工作台反而得正信用）。
    lift 下全失败任务的方向完全来自同族其他任务，不随失败局数衰减。
    留一：第 r 局自己的贡献从任务级与族级的统计量中精确减去。"""

    def __init__(self, pool: list):
        self.task = {}
        for r in pool:
            T = self.task.setdefault(r["task"], dict(fam=r["fam"], n=0, sR=0.0, G=defaultdict(float),
                                                     N=defaultdict(int), sg=0.0, ng=0))
            T["n"] += 1
            T["sR"] += r["R"]
            for m, g in r["g"].items():
                if m == MS_DONE:
                    continue
                T["G"][m] += g
                T["N"][m] += 1
                T["sg"] += g
                T["ng"] += 1
        self.contrib, self.Sf, self.Wf = {}, defaultdict(float), defaultdict(float)
        for t, T in self.task.items():
            _, _, sy, sw = self.terms(T["n"], T["sR"], T["G"], T["N"], T["sg"], T["ng"])
            self.contrib[t] = (sy, sw)
            for m in sy:
                self.Sf[(T["fam"], m)] += sy[m]
                self.Wf[(T["fam"], m)] += sw[m]

    @staticmethod
    def terms(n, sR, G, N, sg, ng):
        p = sR / n if n > 0 else 0.0
        w = 4.0 * p * (1.0 - p)
        c = sg / ng if ng > 0 else 0.0
        sy = {m: w * (G[m] - N[m] * c) for m in G if N[m] > 0}
        sw = {m: w * N[m] for m in G if N[m] > 0}
        return w, c, sy, sw

    def value_fn(self, r: dict, kappa: float, kappa_fam: float):
        fam, T = r["fam"], self.task.get(r["task"])
        own = {m: g for m, g in r["g"].items() if m != MS_DONE} if T is not None else {}
        if T is None:  # 不在缓存里（不应发生）：只用族级
            c, sy, sw, old_sy, old_sw = 0.0, {}, {}, {}, {}
        else:
            G = defaultdict(float, {m: T["G"][m] - own.get(m, 0.0) for m in T["G"]})
            N = defaultdict(int, {m: T["N"][m] - (1 if m in own else 0) for m in T["N"]})
            _, c, sy, sw = self.terms(T["n"] - 1, T["sR"] - r["R"], G, N, T["sg"] - sum(own.values()),
                                      T["ng"] - len(own))
            old_sy, old_sw = self.contrib[r["task"]]

        def V(m: int) -> float:
            if m == MS_DONE:
                return c  # 不参与 δ（进入完成的转移不计入过程项）
            Sf = self.Sf[(fam, m)] - old_sy.get(m, 0.0) + sy.get(m, 0.0)
            Wf = self.Wf[(fam, m)] - old_sw.get(m, 0.0) + sw.get(m, 0.0)
            Lf = Sf / (Wf + kappa_fam)
            return c + (sy.get(m, 0.0) + kappa * Lf) / (sw.get(m, 0.0) + kappa)
        return V


def _make_tables(pool: list, value_mode: str):
    if value_mode == "lift":
        return _LiftTables(pool)
    if value_mode != "shrink":
        raise ValueError(f"unknown msv value_mode {value_mode!r}")
    return _value_tables(pool)


def _value_fn(r: dict, tabs, kappa: float, kappa_fam: float):
    """第 r 局（留一）使用的价值函数 m → V(m)。"""
    if isinstance(tabs, _LiftTables):
        return tabs.value_fn(r, kappa, kappa_fam)
    return lambda m: _loo_value(r, m, tabs, kappa, kappa_fam)


def _family_ev(pool: list, tabs, kappa: float, kappa_fam: float, min_traj: int) -> dict:
    """每个任务族：用留一估计的 V 预测每局在各里程碑上的平均回报，算解释方差 1 − SSE/SST。"""
    ys, ps = defaultdict(list), defaultdict(list)
    n_traj = defaultdict(int)
    for r in pool:
        n_traj[r["fam"]] += 1
        V = _value_fn(r, tabs, kappa, kappa_fam)
        for m, g in r["g"].items():
            if m == MS_DONE:
                continue
            ys[r["fam"]].append(g)
            ps[r["fam"]].append(V(m))
    out = {}
    for f in ys:
        y, p = np.asarray(ys[f]), np.asarray(ps[f])
        sst = float(((y - y.mean()) ** 2).sum())
        out[f] = 0.0 if (n_traj[f] < min_traj or sst < 1e-8) else float(1.0 - ((y - p) ** 2).sum() / sst)
    return out


def _family_consistency(pool: list, tabs, kappa: float, kappa_fam: float, min_traj: int) -> dict:
    """每个任务族：过程项在整局上的净信用 S_j = V(完成前最后状态) − V(开局状态)（留一估计）与结果 R_j 的相关系数。
    两者都先减去同任务的均值（只看同一任务内部「过程净信用高的局是否更常成功」）。
    这正是 v1 出问题的地方：过程信用与结果在整局层面相互矛盾（例如成功的合成轨迹 64% 拿到负的净片段信用）。"""
    by = defaultdict(list)
    for r in pool:
        if r["mlast"] != MS_DONE:
            V = _value_fn(r, tabs, kappa, kappa_fam)
            S = V(r["mlast"]) - V(r["m0"])
        else:
            S = 0.0
        by[r["fam"]].append((r["task"], S, r["R"]))
    out = {}
    for f, v in by.items():
        if len(v) < min_traj:
            out[f] = 0.0
            continue
        mean_S, mean_R = defaultdict(list), defaultdict(list)
        for t, S, R in v:
            mean_S[t].append(S)
            mean_R[t].append(R)
        s = np.array([S - np.mean(mean_S[t]) for t, S, _ in v])
        y = np.array([R - np.mean(mean_R[t]) for t, _, R in v])
        out[f] = float((s * y).sum() / np.sqrt((s * s).sum() * (y * y).sum())) if s.std() > 1e-9 and y.std() > 1e-9 else 0.0
    return out


def msv_advantage(step_rewards, response_mask, uid, traj_uid, turn_idx, ms_traj,
                  gamma: float = 0.995, gae_lambda: float = 0.95, beta: float = 1.0,
                  kappa: float = 4.0, kappa_fam: float = 2.0, sigma_floor: float = 0.25,
                  min_traj_gate: int = 8, rho_min: float = 0.1, fixed_rho: dict | None = None, renorm: bool = True,
                  value_mode: str = "shrink",
                  bank: MilestoneValueBank | None = None, update_bank: bool = True, eps: float = 1e-6):
    """里程碑价值信用（v3）。ms_traj 每局只在最后一行非空：{"fam", "task", "ms": 长度 = 轮数 + 1 的里程碑序列}，
    ms[u] 是第 u 轮开始前的状态（ms[0] 为开局）。step_rewards 是 compute_step_discounted_returns 给出的
    逐轮折扣回报 G_u = γ^(H−1−u)·R，所以每局最后一行就是结果 R。

    fixed_rho：直接给定每族的可信度（消融用，例如全 1 表示不做门控）。
    value_mode："shrink"（第三轮 v3：任务级均值向族级收缩）或 "lift"（第四轮：任务内提升量 + 按结果方差加权的族级迁移，
    见 _LiftTables）。
    gamma：只作记录。V 由已经折扣过的逐轮回报 G 标定，过程项本身用 γ=1 的势函数差。
    返回 (advantages, returns, stats)。"""
    bank = _BANK if bank is None else bank
    G = step_rewards.detach().cpu().double().numpy()
    uid, traj_uid = np.asarray(uid), np.asarray(traj_uid)
    turn_idx = np.asarray(turn_idx).astype(int)
    a_out = _norm_by_group(G, uid, eps)
    sigma_of = {}
    for g_id in set(uid.tolist()):
        sigma_of[g_id] = float(G[uid == g_id].std())

    # ---- 每局：按轮排好的回报、里程碑序列、结果
    rows_of = defaultdict(list)
    for i, t in enumerate(traj_uid):
        rows_of[t].append(i)
    ms_obj = np.empty(len(ms_traj), dtype=object)
    ms_obj[:] = list(ms_traj)
    trajs = {}
    for t, idx in rows_of.items():
        # 一律按 turn_idx 对齐，不按行的位置：训练器为凑整除会复制部分行（adjust_batch 有放回补齐），
        # 同一轮可能出现多行，按位置数会让之后每一轮的里程碑错开一位
        idx = np.asarray(idx, dtype=int)
        info = next((ms_obj[i] for i in idx if isinstance(ms_obj[i], dict) and ms_obj[i].get("ms")), None)
        if info is None:
            continue
        tidx = turn_idx[idx]
        H = int(tidx.max()) + 1
        g_turn = np.zeros(H)
        have = np.zeros(H, dtype=bool)
        for i, u in zip(idx, tidx):
            g_turn[u], have[u] = G[i], True
        raw = list(info["ms"])
        ms = [int(raw[min(u, len(raw) - 1)]) for u in range(H + 1)]
        g = defaultdict(list)
        for u in range(H):
            if have[u]:
                g[ms[u]].append(float(g_turn[u]))
        R = float(g_turn[-1])
        pre = [m for m in ms if m != MS_DONE]
        trajs[t] = dict(idx=idx, tidx=tidx, H=H, ms=ms, R=R, uid=uid[idx[0]],
                        len_mismatch=(len(raw) != H + 1) or not have.all(),
                        rec=dict(fam=info["fam"], task=info["task"], R=R, m0=ms[0],
                                 mlast=pre[-1] if pre else MS_DONE,
                                 g={m: float(np.mean(v)) for m, v in g.items()}))

    pool = bank.pool() + [tr["rec"] for tr in trajs.values()]
    tabs = _make_tables(pool, value_mode)
    ev = _family_ev(pool, tabs, kappa, kappa_fam, min_traj_gate)  # 只作诊断
    cons = _family_consistency(pool, tabs, kappa, kappa_fam, min_traj_gate)
    # 可信度 ρ_f = 过程净信用与结果的同任务内相关系数；低于 rho_min（含负相关）的族直接关掉，退回 GROW
    rho = {f: (float(c) if c >= rho_min else 0.0) for f, c in cons.items()}
    if fixed_rho is not None:
        rho = {f: float(v) for f, v in fixed_rho.items()}

    # ---- 过程优势：只用「完成之前」的里程碑转移 δ_u = V(m_{u+1}) − V(m_u)（γ=1 的势函数差），λ 加权向前累加。
    #   进入完成、以及完成之后的转移不计入（δ=0）：结果本身只由 GROW 项给出，不在过程项里重复计算。
    #   这样里程碑没有信息时（V 处处相等）过程项恰好为 0，整体退化为 GROW；
    #   沿一局求和 Σ_u δ_u = V(完成前最后一个状态) − V(m_0)，来回进出同一里程碑净得 0。
    a_hat = np.zeros(len(G))
    telescope_err = 0.0
    for tr in trajs.values():
        rec, H, ms = tr["rec"], tr["H"], tr["ms"]
        vfun = _value_fn(rec, tabs, kappa, kappa_fam)
        V = np.array([vfun(m) for m in ms])  # 长度 H+1
        pre = np.array([m != MS_DONE for m in ms])
        delta = np.where(pre[:-1] & pre[1:], V[1:] - V[:-1], 0.0)
        adv, run = np.zeros(H), 0.0
        for u in reversed(range(H)):
            run = delta[u] + gae_lambda * run
            adv[u] = run
        a_hat[tr["idx"]] = adv[tr["tidx"]]  # 复制出来的行拿到与原行相同的值
        k_last = int(np.argmin(pre)) - 1 if not pre.all() else H  # 完成前最后一个状态的下标
        tel = float(delta.sum()) - (float(V[k_last]) - float(V[0]) if k_last >= 0 else 0.0)
        telescope_err = max(telescope_err, abs(tel))

    # ---- 合成：结果优势（GROW，原样）+ 门控后的过程优势
    adv_row = a_out.copy()
    proc_row = np.zeros(len(G))
    by_uid = defaultdict(list)
    for t, tr in trajs.items():
        by_uid[tr["uid"]].append(t)
    n_mixed = n_degenerate = n_allfail = 0
    allfail_rows = []
    for g_id, ts in by_uid.items():
        idx = np.concatenate([trajs[t]["idx"] for t in ts])
        fam = trajs[ts[0]]["rec"]["fam"]
        Rs = [trajs[t]["R"] for t in ts]
        mixed = (max(Rs) - min(Rs)) > 0.5
        x = a_hat[idx] - a_hat[idx].mean()  # 组内常数基线：不改变期望梯度
        proc_row[idx] = beta * rho.get(fam, 0.0) * x / max(sigma_of[g_id], sigma_floor)
        comb = a_out[idx] + proc_row[idx]
        if renorm and mixed and comb.std() > eps:
            comb = (comb - comb.mean()) / (comb.std() + eps)  # 与 GROW 同样的组内方差，避免步长混杂
        adv_row[idx] = comb
        n_mixed += int(mixed)
        n_degenerate += int(not mixed)
        if max(Rs) < 0.5:
            n_allfail += 1
            allfail_rows.append(idx)

    if update_bank and trajs:
        bank.push([tr["rec"] for tr in trajs.values()])

    adv = torch.tensor(adv_row, dtype=torch.float32, device=response_mask.device).unsqueeze(-1) * response_mask
    fail = [tr["idx"] for tr in trajs.values() if tr["R"] < 0.5]
    fail_rows = np.concatenate(fail) if fail else np.zeros(0, dtype=int)
    covered = np.zeros(len(G), dtype=bool)
    for tr in trajs.values():
        covered[tr["idx"]] = True
    stats = {"msv/coverage": float(covered.mean()) if len(G) else 0.0,
             "msv/n_traj": len(rows_of), "msv/n_traj_with_ms": len(trajs),
             "msv/n_len_mismatch": int(sum(tr["len_mismatch"] for tr in trajs.values())),
             "msv/bank_size": len(bank.records),
             "msv/n_groups_mixed": n_mixed, "msv/n_groups_degenerate": n_degenerate, "msv/n_groups_allfail": n_allfail,
             "msv/abs_proc_allfail": float(np.abs(proc_row[np.concatenate(allfail_rows)]).mean()) if allfail_rows else 0.0,
             "msv/value_mode_lift": float(value_mode == "lift"),
             "msv/abs_proc_mean": float(np.abs(proc_row).mean()) if len(G) else 0.0,
             "msv/fail_rows_proc_pos_frac": float((proc_row[fail_rows] > 0).mean()) if len(fail_rows) else 0.0,
             "msv/corr_with_grow": float(np.corrcoef(adv_row, a_out)[0, 1]) if len(G) > 2 and a_out.std() > 0 else 1.0,
             "msv/telescope_err_max": telescope_err}
    for f in sorted(set(rho) | set(ev) | set(cons)):
        stats[f"msv/rho_{f}"] = rho.get(f, 0.0)
        stats[f"msv/consistency_{f}"] = float(cons.get(f, 0.0))
        stats[f"msv/ev_{f}"] = float(ev.get(f, 0.0))
    return adv, adv, stats


# ---------------------------------------------------------------------------
# 反事实信用转移（M3，docs/closed_loop_plan_20261124.md 第 3 节）
# 带提示的局在不带提示的提示词下训练（rollout 已替换提示词）。每步的反事实量
#   Δ_t = log π(a_t | s_t, h) − log π(a_t | s_t)   （动作块所有 token 的对数概率之和）
# 衡量提示改变这一步决策的程度。权重 w_t = softplus(Δ_t)，在每局带提示的步上归一化到均值 1（总信用不变），
# 截断到 [0, w_max] 后再归一化一次。不带提示的行 w = 1。优势乘以 w。
def compute_hint_delta(batch, hint_dp, actor_wg, pad_fn, unpad_fn):
    """在 old_log_prob 之后调用：对带提示的行，用带提示的提示词再算一次对数概率，得到 Δ（写入 non_tensor mc_delta）。"""
    import torch
    from verl import DataProto

    n = len(batch)
    flag = batch.non_tensor_batch.get("mc_hinted")
    hinted = np.array([bool(x) for x in flag]) if flag is not None else np.zeros(n, dtype=bool)
    delta = np.zeros(n, dtype=np.float64)
    stats = {"mc/hint_rows": float(hinted.sum()), "mc/rows": float(n)}
    if hinted.any():
        idx = np.nonzero(hinted)[0]
        ti = torch.as_tensor(idx)
        td = batch.batch.select("responses").clone()[ti]
        td["input_ids"] = hint_dp.batch["hint_input_ids"][ti]
        td["attention_mask"] = hint_dp.batch["hint_attention_mask"][ti]
        td["position_ids"] = hint_dp.batch["hint_position_ids"][ti]
        ntb = {}
        if "multi_modal_inputs" in batch.non_tensor_batch:
            ntb["multi_modal_inputs"] = batch.non_tensor_batch["multi_modal_inputs"][idx]
        sub = DataProto(batch=td, non_tensor_batch=ntb, meta_info={})
        padded, pad = pad_fn(sub, actor_wg.world_size)
        out = unpad_fn(actor_wg.compute_log_prob(padded), pad_size=pad)
        lp_h = out.batch["old_log_probs"].float()
        lp_p = batch.batch["old_log_probs"][ti].float()
        m = batch.batch["response_mask"][ti].float()
        d = ((lp_h - lp_p) * m).sum(-1).cpu().numpy().astype(np.float64)
        delta[idx] = d
        stats.update({"mc/delta_mean": float(d.mean()), "mc/delta_std": float(d.std()),
                      "mc/delta_pos_frac": float((d > 0).mean())})
    batch.non_tensor_batch["mc_delta"] = delta
    return stats


def apply_delta_weights(batch, w_max: float = 5.0):
    """在 compute_advantage 之后调用：带提示的行的优势乘以每局归一化的 softplus(Δ)。"""
    import torch

    flag = batch.non_tensor_batch.get("mc_hinted")
    delta = batch.non_tensor_batch.get("mc_delta")
    if flag is None or delta is None:
        return {}
    hinted = np.array([bool(x) for x in flag])
    delta = np.asarray(delta, dtype=np.float64)
    w = np.ones(len(batch), dtype=np.float64)
    traj = np.asarray(batch.non_tensor_batch["traj_uid"])
    sp = np.logaddexp(0.0, delta)  # softplus，数值稳定
    for t in np.unique(traj[hinted]):
        r = np.nonzero(hinted & (traj == t))[0]
        x = sp[r] / max(sp[r].mean(), 1e-8)
        x = np.clip(x, 0.0, w_max)
        w[r] = x / max(x.mean(), 1e-8)
    adv = batch.batch["advantages"]
    batch.batch["advantages"] = adv * torch.as_tensor(w, dtype=adv.dtype, device=adv.device).unsqueeze(-1)
    wh = w[hinted]
    return {"mc/w_max": float(wh.max()) if wh.size else 1.0, "mc/w_gt2_frac": float((wh > 2).mean()) if wh.size else 0.0}
