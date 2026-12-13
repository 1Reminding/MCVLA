"""e4 trajectory-normalized token-PPO utilities (opt-in only).

For B real trajectories and N real decision rows, row i has weight N/(B H_i).
Each action block first averages valid response-token losses. The weighted row
mean then equals mean_i mean_t loss_it. This is a token-PPO adaptation, not an
unbiased trajectory-likelihood policy gradient. Uniform row subsampling preserves
this mean in expectation; copied padding rows get zero weight and a P/m scale.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import os

import numpy as np
import torch


def enabled():
    return os.environ.get("MCVLA_TRAJ_NORM", "") == "1"


def trajectory_row_weights(traj_uid, turn_idx=None):
    ids = np.asarray(traj_uid)
    counts = Counter(ids.tolist())
    if not counts:
        raise ValueError("Trajectory normalization requires real decision rows")
    if turn_idx is not None:
        turns = defaultdict(list)
        for trajectory, turn in zip(ids, turn_idx):
            turns[trajectory].append(int(turn))
        for trajectory, values in turns.items():
            if sorted(values) != list(range(len(values))):
                raise ValueError(f"Incomplete or duplicated trajectory rows: {trajectory}")
    n, b = len(ids), len(counts)
    return np.asarray([n / (b * counts[t]) for t in ids], dtype=np.float64)


def aggregate_trajectory_loss(loss_mat, response_mask, row_weights):
    """Row-token mean, then an externally normalized weighted physical-row mean.

    Never renormalize by the microbatch's sum of weights: that would change the
    estimator depending on minibatch composition. Zero-weight padding stays zero.
    """
    mask = response_mask.to(loss_mat.dtype)
    lengths = mask.sum(-1)
    per_row = (loss_mat * mask).sum(-1) / lengths.clamp_min(1)
    return (per_row * row_weights.to(loss_mat.dtype)).mean()


def prepare_trajectory_batch(data):
    """Called on ALL real rollout rows, before any distributed padding."""
    from mcvla.rl.advantage import grow_advantage
    if "mcvla_loss_weight" in data.batch:
        raise ValueError("Trajectory batch was already prepared")
    excluded = infra_excluded_rows(data)
    if excluded.any():
        return _prepare_infra_filtered_batch(data, excluded)
    mask = data.batch["response_mask"]
    if (mask.sum(-1) == 0).any():
        raise ValueError("Real action row has no response tokens")
    ids = data.non_tensor_batch["traj_uid"]
    weights = trajectory_row_weights(ids, data.non_tensor_batch["turn_idx"])
    trajectories = len(set(ids.tolist()))
    expected = data.meta_info.get("mcvla_valid_trajectories", data.meta_info.get("traj_level_batch_size", trajectories))
    if int(expected) != trajectories:
        raise ValueError(f"Rollout lost trajectories: expected {expected}, got {trajectories}")
    advantages, returns = grow_advantage(data.batch["step_rewards"], mask, data.non_tensor_batch["uid"])
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    data.batch["mcvla_loss_weight"] = torch.as_tensor(weights, dtype=torch.float32, device=mask.device)
    data.batch["mcvla_real_row"] = torch.ones(len(ids), dtype=torch.bool, device=mask.device)
    data.meta_info["mcvla_traj_norm"] = True
    data.meta_info["mcvla_real_rollout_rows"] = len(ids)
    data.meta_info["mcvla_real_trajectories"] = trajectories
    scalar_adv = (advantages * mask).sum(-1) / mask.sum(-1)
    credit = scalar_adv.abs()
    weighted_credit = credit * data.batch["mcvla_loss_weight"]
    return {
        "mcvla/traj_norm_real_rows": len(ids),
        "mcvla/traj_norm_trajectories": trajectories,
        "mcvla/traj_norm_weight_min": float(min(weights)),
        "mcvla/traj_norm_weight_max": float(max(weights)),
        "mcvla/traj_norm_weight_mean": float(np.mean(weights)),
        "mcvla/row_positive_credit_fraction": float(credit[scalar_adv > 0].sum() / credit.sum().clamp_min(1e-12)),
        "mcvla/traj_positive_credit_fraction": float(weighted_credit[scalar_adv > 0].sum() / weighted_credit.sum().clamp_min(1e-12)),
    }


def prepare_actor_sample(data, max_rows, seed, pad_fn):
    """Select real rows, retain original trajectory weights, then zero-pad."""
    real = data.batch["mcvla_real_row"].detach().cpu().numpy().astype(bool)
    indices = np.flatnonzero(real)
    n = len(indices)
    if max_rows and n > max_rows:
        indices = np.sort(np.random.RandomState(seed).choice(indices, max_rows, replace=False))
    sample = data.select_idxs(indices)
    m = len(sample)
    if not m:
        raise ValueError("No real rows selected for actor")
    sample = pad_fn(sample)
    p = len(sample)
    # Sampling mean is over m real rows; the actor uses a physical-row mean over p.
    sample.batch["mcvla_loss_weight"] *= p / m
    sample.meta_info["global_token_num"] = torch.sum(sample.batch["attention_mask"], dim=-1).tolist()
    stats = {
        "mcvla/rows_before_subsample": n,
        "mcvla/real_actor_rows": m,
        "mcvla/actor_padding_rows": p-m,
        "mcvla/actor_padding_scale": p/m,
        "mcvla/actor_sampling_seed": seed,
        "mcvla/actor_weight_mean": float(sample.batch["mcvla_loss_weight"].mean()),
    }
    return sample, stats


def infra_excluded_rows(data):
    """A group is indivisible: a partially marked uid is an implementation error."""
    flag = data.non_tensor_batch.get("mcvla_infra_excluded")
    if flag is None:
        return np.zeros(len(data), dtype=bool)
    excluded = np.asarray(flag, dtype=bool).reshape(-1)
    if len(excluded) != len(data):
        raise ValueError("Infrastructure exclusion flags do not match action rows")
    if excluded.any() and "uid" in data.non_tensor_batch:
        groups = np.asarray(data.non_tensor_batch["uid"])
        for uid in set(groups[excluded].tolist()):
            if not excluded[groups == uid].all():
                raise ValueError(f"Infrastructure exclusion split a rollout group: {uid}")
    return excluded


def _prepare_infra_filtered_batch(data, excluded):
    """Compute exactly the usual objective on surviving complete trajectories.

    Keep zeroed excluded rows briefly so the boundary can be audited. The trainer
    removes them before reward/log-probability/metrics work and before row sampling.
    They never consume a slot from MAX_UPDATE_ROWS.
    """
    keep = np.flatnonzero(~excluded)
    if not len(keep):
        raise ValueError("Infrastructure exclusion left no valid rollout rows")
    valid = data.select_idxs(keep)
    valid.meta_info = dict(data.meta_info)
    all_ids = np.asarray(data.non_tensor_batch["traj_uid"])
    expected = data.meta_info.get("mcvla_valid_trajectories")
    if expected is None:
        expected = int(data.meta_info.get("traj_level_batch_size", len(set(all_ids.tolist())))) - len(set(all_ids[excluded].tolist()))
    valid.meta_info["traj_level_batch_size"] = int(expected)
    stats = prepare_trajectory_batch(valid)
    device = data.batch["response_mask"].device
    index = torch.as_tensor(keep, dtype=torch.long, device=device)
    for key in ("advantages", "returns", "mcvla_loss_weight", "mcvla_real_row"):
        target = valid.batch[key]
        full = torch.zeros((len(data), *target.shape[1:]), dtype=target.dtype, device=target.device)
        full[index] = target
        data.batch[key] = full
    data.batch["response_mask"] = data.batch["response_mask"].clone()
    data.batch["response_mask"][torch.as_tensor(excluded, device=device)] = 0
    data.meta_info.update({key: value for key, value in valid.meta_info.items() if key.startswith("mcvla_")})
    data.meta_info["mcvla_infra_excluded_rows"] = int(excluded.sum())
    stats.update({"mcvla/infra_valid_rows": len(keep), "mcvla/infra_excluded_rows": int(excluded.sum())})
    return stats


def discard_infra_rows(data):
    """Remove invalid rows before reward, entropy/KL, or sampling statistics."""
    excluded = infra_excluded_rows(data)
    if not excluded.any():
        return data  # No-fault path preserves the existing tensors and arithmetic.
    keep = np.flatnonzero(~excluded)
    if not len(keep):
        raise ValueError("Infrastructure exclusion left no valid rollout rows")
    return data.select_idxs(keep)
