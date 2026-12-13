"""试点结果分析：训练期成功率（按轮次配对）与留出验证成功率（按 (步, 局) 配对），配对差的自助法置信区间。

数据：outputs/rl_runs/pilot_<组>/episodes.jsonl（每局一行）与 train.log（每步指标）。
- 训练局：同一轮次、同一 env_id 在各组中任务与种子完全相同 → 按 (round, env_id) 配对。
  从检查点恢复后重跑的轮次，只保留最后一次运行的记录（按 time）。
- 验证局：每次验证写入一批 34 行（时间戳几乎相同）；按 train.log 中带 val/success_rate 的步号依次对应。
  同一步验证过多次（恢复后重跑）时取最后一次。验证局按 (step, env_id) 配对（同一 env_id = 同一任务与固定种子）。
用法：python scripts/rl/analyze_pilot.py [--arms grow phiseg03 pbrs1 ...] [--out outputs/rl_runs/pilot_analysis.json]
"""
import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"


def load_arm(arm: str, prefix: str = "pilot"):
    d = RUNS / f"{prefix}_{arm}"
    rows = [json.loads(l) for l in open(d / "episodes.jsonl")]
    # 训练：(round, env_id) → 最后一次记录
    train = {}
    for r in rows:
        if r["split"] == "train":
            # 早期记录没有 round 字段（grow 的第一次运行，第 0–30 轮）：那时一次运行内第 call 次 rollout 就是第 call−1 轮
            # （已核对 992 局与预定任务序列完全一致）
            rd = r.get("round")
            rd = int(rd) if rd is not None else int(r["call"]) - 1
            k = (rd, int(r["env_id"]))
            if k not in train or r["time"] >= train[k]["time"]:
                train[k] = r
    # 验证：按时间切成批（同一次验证的记录时间戳相差不到 1 秒）
    val_rows = sorted([r for r in rows if r["split"] == "val"], key=lambda r: r["time"])
    blocks, cur = [], []
    for r in val_rows:
        if cur and r["time"] - cur[-1]["time"] > 5:
            blocks.append(cur)
            cur = []
        cur.append(r)
    if cur:
        blocks.append(cur)
    # train.log 里带验证结果的步号（按出现顺序）
    log = (d / "train.log").read_text(errors="ignore")
    val_steps = [int(m.group(1)) for m in re.finditer(r"step:(\d+) - [^\n]*?val/success_rate:", log)]
    val = {}
    if len(val_steps) == len(blocks):
        for s, b in zip(val_steps, blocks):
            val[s] = {int(r["env_id"]): r for r in b}  # 同一步多次 → 后面的覆盖前面的
    else:
        print(f"[warn] {arm}: {len(blocks)} val blocks vs {len(val_steps)} val steps in log; using block order only")
        for i, b in enumerate(blocks):
            val[i * 10] = {int(r["env_id"]): r for r in b}
    phi = [json.loads(m.group(1).replace("'", '"')) for m in re.finditer(r"\[phi_seg\] (\{[^\n]*\})", log)]
    return train, val, phi


def boot_ci(x: np.ndarray, n: int = 10000, seed: int = 0):
    rng = np.random.default_rng(seed)
    if len(x) == 0:
        return float("nan"), float("nan")
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fam(task: str) -> str:
    return task.split(":")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["grow", "phiseg03", "pbrs1", "gigpo", "phiseg10"])
    ap.add_argument("--base", default="grow")
    ap.add_argument("--prefix", default="pilot")
    ap.add_argument("--out", default=str(RUNS / "pilot_analysis.json"))
    a = ap.parse_args()
    data = {}
    for arm in a.arms:
        try:
            data[arm] = load_arm(arm, a.prefix)
        except FileNotFoundError:
            print(f"[skip] {arm}: no data")
    out = {"arms": {}, "paired_vs_base": {}}
    base = a.base
    bt, bv, _ = data[base]

    for arm, (train, val, phi) in data.items():
        rounds = sorted({k[0] for k in train})
        by_round = collections.defaultdict(list)
        for (rd, _), r in train.items():
            by_round[rd].append(r["won"])
        curve = {rd: float(np.mean(v)) for rd, v in sorted(by_round.items())}
        thirds = {}
        for lo, hi in [(0, 20), (20, 40), (40, 60)]:
            v = [r["won"] for (rd, _), r in train.items() if lo <= rd < hi]
            thirds[f"rounds_{lo}_{hi - 1}"] = (float(np.mean(v)) if v else None, len(v))
        fam_late = collections.defaultdict(list)
        for (rd, _), r in train.items():
            if rd >= 40:
                fam_late[fam(r["task"])].append(r["won"])
        valc = {s: (float(np.mean([r["won"] for r in v.values()])), len(v)) for s, v in sorted(val.items())}
        late_val = [r["won"] for s, v in val.items() if s >= 40 for r in v.values()]
        out["arms"][arm] = {
            "n_rounds": len(rounds), "max_round": max(rounds) if rounds else None,
            "train_success_by_third": thirds,
            "train_success_late_by_family": {k: (float(np.mean(v)), len(v)) for k, v in fam_late.items()},
            "val_success_by_step": valc,
            "val_success_steps40_60": (float(np.mean(late_val)) if late_val else None, len(late_val)),
            "train_mean_turns_late": float(np.mean([r["turns"] for (rd, _), r in train.items() if rd >= 40] or [np.nan])),
            "phi_seg_diag_mean": ({k: float(np.mean([p[k] for p in phi])) for k in phi[0]
                                   if isinstance(phi[0][k], (int, float))} if phi else None),
            "train_curve_by_round": curve,
        }
        if arm == base:
            continue
        # 训练期配对：按轮次比较（每轮 32 局，同任务同种子）；以轮为单位做自助法
        res = {}
        for lo, hi in [(0, 60), (20, 60), (40, 60)]:
            diffs = []
            for rd in range(lo, hi):
                ka = [k for k in train if k[0] == rd]
                kb = [k for k in bt if k[0] == rd]
                common = sorted(set(ka) & set(kb))
                if len(common) >= 16:
                    diffs.append(np.mean([train[k]["won"] - bt[k]["won"] for k in common]))
            diffs = np.asarray(diffs)
            res[f"train_rounds_{lo}_{hi - 1}"] = {"mean_diff": float(diffs.mean()) if len(diffs) else None,
                                                  "ci95": boot_ci(diffs), "n_rounds": int(len(diffs))}
        # 验证配对：(step, env_id)，步 ≥ 40 合并；以局为单位做自助法；并给出 McNemar 计数
        pairs = [(val[s][e]["won"], bv[s][e]["won"]) for s in val if s >= 40 and s in bv for e in val[s] if e in bv[s]]
        d = np.asarray([x - y for x, y in pairs])
        b01 = sum(1 for x, y in pairs if x > y)
        b10 = sum(1 for x, y in pairs if x < y)
        res["val_steps40_60"] = {"mean_diff": float(d.mean()) if len(d) else None, "ci95": boot_ci(d),
                                 "n_pairs": int(len(d)), "arm_wins_only": b01, "base_wins_only": b10}
        out["paired_vs_base"][f"{arm}_minus_{base}"] = res

    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    # 简要打印
    for arm, s in out["arms"].items():
        t = s["train_success_by_third"]
        print(f"{arm:9s} rounds={s['n_rounds']:2d}  train: " + "  ".join(
            f"{k[7:]}={v[0]:.3f}" for k, v in t.items() if v[0] is not None)
              + f"  | val@40-60={s['val_success_steps40_60'][0]:.3f} (n={s['val_success_steps40_60'][1]})"
              + "  | val by step: " + " ".join(f"{st}:{v[0]:.2f}" for st, v in s["val_success_by_step"].items()))
        print("          late-train by family:", {k: f"{v[0]:.2f}(n={v[1]})" for k, v in s["train_success_late_by_family"].items()},
              f" mean turns late={s['train_mean_turns_late']:.1f}")
        if s["phi_seg_diag_mean"]:
            print("          phi_seg diag:", {k: round(v, 3) for k, v in s["phi_seg_diag_mean"].items()})
    for k, r in out["paired_vs_base"].items():
        print(k)
        for kk, v in r.items():
            print(f"   {kk}: diff={v['mean_diff']:+.3f}  95%CI=[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]  "
                  + ", ".join(f"{x}={v[x]}" for x in v if x not in ("mean_diff", "ci95")))


if __name__ == "__main__":
    main()
