"""第四轮任务探测的分析与选任务（规则事先定好，见 docs/rl_round4_design_20261122.md 第 3 节）。

输入：outputs/rl_runs/eval_r2_grow_s0_<TAG>_c*/episodes.jsonl（run_probe_queue.sh 的结果，每局带里程碑序列 ms）。
      可选 --old-csv：第一次探测（probe_v3，每任务 3–7 局）的 trajectories.csv，只把成败并入成功率估计。
      可选 --extra-tags：其他探测标记，同样只并入成败（r4probe 跑在 GUI 键类型修复之前，里程碑无效，成败有效）。

分类（每个任务）：
  hard-structured  p̂ < 0.25，且失败局的里程碑"走到哪一步"不全一样（至少两种签名），且至少 25% 的失败局有推进或进错工作台
                   → 过程信用能在全失败组里给出方向的任务（处理组）
  hard-flat        p̂ < 0.25，失败局全都停在同一处（例如从没打开工作台）→ 过程信用与 GROW 一样为 0，不选
  anchor           0.25 ≤ p̂ ≤ 0.8：有成有败，用来在训练中标定族级里程碑价值
  easy             p̂ > 0.8，不选
失败局签名 = (完成前走到的最远"推进"里程碑, 是否进过错误工作台 7)。
推进里程碑：smelt 2–6（放入原料 / 燃料、装好、在烧、出结果），craft 2–4（放入网格、过半、填满或出结果）。

选任务：每族（smelt、craft）hard-structured 按 (p̂, 名字) 排序；超过 8 个时先在难度范围内均匀取 8 个
       （下标 round(linspace(0, n−1, 8))），再交替分给训练 / 留出（难度均衡），训练优先凑满 4 个，留出最多 4 个。
       （修订，训练开始前：探测得到 18 个 smelt 难任务，其中 7 个 p̂ = 0；原规则只取排序最前的 8 个，
        选出的全是 p̂ = 0 的任务，p̂ 在 0.08–0.2、最可能学得动的任务一个都没有。均匀取样后两边都覆盖 0–0.2。）
       anchor 按 |p̂ − 0.5| 排序，前 3 个训练，再 2 个留出。另加 2 个 kill 任务作阴性对照（ρ_kill = 0，处理组与 GROW 的优势完全相同）。
用法：python scripts/rl/analyze_probe.py [--tag r4probe] [--old-csv outputs/phi_v3/trajectories.csv] [--write]
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "outputs" / "rl_runs"
PROGRESS = {"smelt": {2, 3, 4, 5, 6}, "craft": {2, 3, 4}}
WRONG, DONE = 7, 9
KILL_CONTROLS = ["kill_entity:horse", "kill_entity:salmon"]  # 第一至三轮的训练任务，初始成功率 0.5–0.75


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r4probe")
    ap.add_argument("--old-csv", default="")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--no-spread", action="store_true", help="原规则：不在难度范围内均匀取样")
    ap.add_argument("--extra-tags", nargs="*", default=[],
                    help="其他探测标记：只把成败并入成功率（例如 GUI 键类型修复前的 r4probe，其里程碑无效）")
    a = ap.parse_args()

    eps = collections.defaultdict(list)
    runs = Path(a.runs)
    for f in sorted(runs.glob(f"eval_r2_grow_s0_{a.tag}_c*/episodes.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["split"] == "val":
                eps[r["task"]].append(r)
    old = collections.defaultdict(list)
    for tg in a.extra_tags:
        for f in sorted(runs.glob(f"eval_r2_grow_s0_{tg}_c*/episodes.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if r["split"] == "val":
                    old[r["task"]].append(r["won"] > 0.5)
    if a.old_csv:
        for r in csv.DictReader(open(a.old_csv, encoding="utf-8")):
            old[r["task"]].append(r["success"] == "True")
    probe = json.load(open(ROOT / "configs" / "r4_probe_tasks.json"))
    missing = [t for t in probe if t not in eps]
    print(f"{sum(map(len, eps.values()))} episodes on {len(eps)} tasks; missing {len(missing)}: {missing[:6]}")

    rows = []
    for t in probe:
        E = eps.get(t, [])
        if not E:
            continue
        fam = next((e.get("fam") for e in E if e.get("fam")), None) or ("smelt" if t in probe[:35] else "craft")
        k = sum(e["won"] > 0.5 for e in E) + sum(old.get(t, []))
        n = len(E) + len(old.get(t, []))
        sig, n_fail, n_move = collections.Counter(), 0, 0
        for e in E:
            if e["won"] > 0.5 or not e.get("ms"):
                continue
            pre = [m for m in e["ms"] if m != DONE]
            far = max([m for m in pre if m in PROGRESS.get(fam, set())] or [0])
            wrong = WRONG in pre
            sig[(far, wrong)] += 1
            n_fail += 1
            n_move += int(far > 0 or wrong)
        p = k / n
        if p < 0.25:
            cls = "hard-structured" if (len(sig) >= 2 and n_fail and n_move / n_fail >= 0.25) else "hard-flat"
        elif p <= 0.8:
            cls = "anchor"
        else:
            cls = "easy"
        lo, hi = wilson(k, n)
        rows.append(dict(task=t, fam=fam, k=k, n=n, p=p, lo=lo, hi=hi, cls=cls, n_fail=n_fail,
                         move=n_move / n_fail if n_fail else float("nan"),
                         sig=" ".join(f"{f}{'w' if w else ''}x{c}" for (f, w), c in sorted(sig.items()))))

    print(f"\n{'task':42s} {'fam':6s} {'k/n':>6s} {'p':>5s} {'95% CI':>13s} {'class':16s} {'move':>5s}  failure signatures (far-ms[w=wrong station] x count)")
    for r in sorted(rows, key=lambda r: (r["fam"], r["cls"], r["p"], r["task"])):
        print(f"{r['task']:42s} {r['fam']:6s} {r['k']:>2d}/{r['n']:<3d} {r['p']:5.2f} [{r['lo']:.2f}, {r['hi']:.2f}] "
              f"{r['cls']:16s} {r['move']:5.2f}  {r['sig']}")

    train, held = [], []
    for fam in ("smelt", "craft"):
        hard = sorted((r for r in rows if r["fam"] == fam and r["cls"] == "hard-structured"), key=lambda r: (r["p"], r["task"]))
        n_hard = len(hard)
        if len(hard) > 8 and not a.no_spread:
            hard = [hard[int(round(j))] for j in np.linspace(0, len(hard) - 1, 8)]
        tr, ho = [], []
        for i, r in enumerate(hard):
            need = 4 - len(tr)
            if need > 0 and (i % 2 == 0 or len(hard) - i <= need or len(ho) >= 4):
                tr.append(r["task"])
            elif len(ho) < 4:
                ho.append(r["task"])
        anc = sorted((r for r in rows if r["fam"] == fam and r["cls"] == "anchor"), key=lambda r: (abs(r["p"] - 0.5), r["task"]))
        tr += [r["task"] for r in anc[:3]]
        ho += [r["task"] for r in anc[3:5]]
        print(f"\n{fam}: hard-structured {n_hard} (used {len(hard)}), anchors {len(anc)} -> train {tr} / held-out {ho}")
        train += tr
        held += ho
    train += KILL_CONTROLS
    print(f"\ntrain {len(train)} tasks, held-out {len(held)} tasks, eval {len(train) + len(held)} tasks")
    if a.write:
        json.dump(train, open(ROOT / "configs" / "r4_train_tasks.json", "w"), indent=0)
        json.dump(held, open(ROOT / "configs" / "r4_val_tasks.json", "w"), indent=0)
        json.dump(train + held, open(ROOT / "configs" / "r4_eval_tasks.json", "w"), indent=0)
        json.dump(rows, open(runs / f"{a.tag}_analysis.json", "w"), indent=1)
        print("wrote configs/r4_train_tasks.json, r4_val_tasks.json, r4_eval_tasks.json")


if __name__ == "__main__":
    main()
