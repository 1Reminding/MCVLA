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


def phi_seg_advantage(step_rewards, response_mask, uid, traj_uid, turn_idx, phi_traj, phase_traj,
                      lam: float = 0.3, time_cost: float = 0.002, max_seg_turns: int = 5, eps: float = 1e-6):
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
