"""非循环检验：在线采集、里程碑正确的 472 局探测数据上，"结局之前"的里程碑是否预测成败。

之前的迁移 AUC 用整局净信用 V(完成前最后状态) − V(开局)：成功局完成前的最后状态本来就是"即将完成"，有循环。
这里只看前 T0 轮（只保留到第 T0 轮还没结束的局，避免"短局 = 成功"泄漏），特征：
  lift_T0 ：第 T0 轮所处里程碑的提升量（离开任务估计：价值只用同族其他任务标定）
  max_T0  ：前 T0 轮达到过的最大提升量
  wrong_T0：前 T0 轮是否进过错误工作台
在同一任务内部比较成败（任务内 AUC，合并时先按任务中心化）。
另给"进错工作台"与成败的同任务列联表（注意：失败局更长，进错的机会更多，列联表含暴露时间混淆；等长前缀的 wrong_T0 才是公平比较）。
用法：PYTHONPATH=src python scripts/analysis/early_signal.py outputs/rl_runs/r4probe2_episodes.jsonl scripts/analysis
     （episodes 为 eval_r2_grow_s0_r4probe2_c*/episodes.jsonl 拼接）
"""
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, sys.argv[2])
import r4_offline as O  # noqa: E402

GAMMA, DONE, WRONG = 0.995, 9, 7
eps = [json.loads(l) for l in open(sys.argv[1])]
eps = [e for e in eps if e["split"] == "val" and e.get("ms")]
recs = []
for e in eps:
    ms = [int(m) for m in e["ms"]]
    H = len(ms) - 1
    R = float(e["won"] > 0.5)
    g = defaultdict(list)
    for u in range(H):
        g[ms[u]].append(GAMMA ** (H - 1 - u) * R)
    recs.append(dict(task=e["task"], fam=e["fam"], R=R, H=H, ms=ms, g={m: float(np.mean(v)) for m, v in g.items()}))
by_task = defaultdict(list)
for r in recs:
    by_task[r["task"]].append(r)
print(f"{len(recs)} episodes, {len(by_task)} tasks;",
      "success-episode turns: median", int(np.median([r["H"] for r in recs if r["R"]])),
      "| failure-episode turns: median", int(np.median([r["H"] for r in recs if not r["R"]])))

# 离开任务的价值函数（每个任务一个）：藏起该任务全部结果
vfun = {}
for t, Q in by_task.items():
    others = [q for q in recs if q["task"] != t]
    vfun[t] = O.value_lift(others + Q, Q[0], hide_task_outcomes=True)


def auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, float)
    pos, neg = s[y > .5], s[y < .5]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


for fam in ("smelt", "craft"):
    print(f"\n== {fam}")
    for T0 in (10, 20, 40, 60):
        feats = defaultdict(list)
        n_ep = n_task = n_succ = 0
        for t, Q in by_task.items():
            if Q[0]["fam"] != fam:
                continue
            alive = [r for r in Q if r["H"] > T0]
            if len({r["R"] for r in alive}) < 2:
                continue
            n_task += 1
            n_ep += len(alive)
            n_succ += sum(r["R"] for r in alive)
            V = vfun[t]
            rows = []
            for r in alive:
                pre = [m for m in r["ms"][:T0 + 1] if m != DONE]
                lift = V(pre[-1]) - V(r["ms"][0])
                mx = max(V(m) for m in pre) - V(r["ms"][0])
                rows.append((lift, mx, float(WRONG in pre), r["R"]))
            a = np.array(rows)
            for j, name in enumerate(("lift_T0", "max_T0", "wrong_T0")):
                feats[name].append((a[:, j] - a[:, j].mean(), a[:, 3]))
        if not n_task:
            print(f"  T0={T0:3d}: no task with both outcomes among episodes still running")
            continue
        out = []
        for name, L in feats.items():
            s = np.concatenate([x for x, _ in L]); y = np.concatenate([y for _, y in L])
            out.append(f"{name} AUC {auc(s, y):.2f}")
        print(f"  T0={T0:3d} turns ({4 * T0} steps): {n_task} tasks, {n_ep} episodes ({int(n_succ)} later succeed)  " + "  ".join(out))

print("\n== 进错工作台与成败（smelt，同任务内）：")
tab = np.zeros((2, 2))
for t, Q in by_task.items():
    if Q[0]["fam"] != "smelt" or len({r["R"] for r in Q}) < 2:
        continue
    for r in Q:
        tab[int(WRONG in [m for m in r["ms"] if m != DONE]), int(r["R"])] += 1
print(f"  有成有败的 smelt 任务：没进错 → 成功 {tab[0, 1]:.0f}/{tab[0].sum():.0f} = {tab[0, 1] / max(tab[0].sum(), 1):.2f}；"
      f"进过错 → 成功 {tab[1, 1]:.0f}/{tab[1].sum():.0f} = {tab[1, 1] / max(tab[1].sum(), 1):.2f}")
