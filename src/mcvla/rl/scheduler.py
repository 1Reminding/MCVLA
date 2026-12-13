"""按能力调度任务 + 循环内特权提示的分配（M2 + M1，docs/closed_loop_plan_20261124.md 第 3 节）。

目标：让每一组（同一任务、同一种子的 G 局）有成有败的概率最大。组内全成功或全失败时，GROW 的组内归一化优势全为 0，
这一组不产生梯度（rl5 的训练组里有 32% 是这样）。

每个任务维护两个 Beta 后验：不带提示的成功率 p、带提示的成功率 q（只对有提示的合成 / 熔炼任务）。
一组 G 局：
  - 不带提示：P_mix = 1 − (1−p)^G − p^G
  - 一半带提示（G/2 局带、G/2 局不带）：P_mix = 1 − (1−p)^{G/2}(1−q)^{G/2} − p^{G/2} q^{G/2}
  - 对每个任务取两者中较大的一个，同时决定这个任务这一轮带不带提示。
每轮按 P_mix^k + ε 的权重不放回地抽 env_num 个任务（加权抽样，种子 = 轮次），ε 保证已经会做的任务也偶尔被抽到（防遗忘）。
  k 控制集中程度（离线估计，用先验当真实成功率、150 轮）：k=1 零梯度组 17.8%、覆盖 447 个任务；k=4 为 10.5%、393 个；
  k=8 为 6.4%、339 个；固定轮换为 21.8%。默认 k=4、ε=0.02。
P_mix 用后验均值计算（种子固定、可复现）。

先验：configs/clean_sched_prior.json 的逐任务计数（plain / hint = [成功数, 局数]），每项最多折算成 8 局，加 Beta(1,1)。
  plain 来自 rl5_v1 在训练集任务上的训练局（v1 策略；测试集任务不在里面），hint 来自第一轮采集（GROW 策略）。
  只用弱先验时（每任务 ≤ 4 局），507 个任务在 150 轮里平均只被抽到 2.4 次，后验几乎更新不动，调度退化成均匀抽样。
在线更新：每轮训练结束后，用这一轮的结果更新后验。从检查点恢复时从每局日志（MCVLA_EPISODE_LOG）重建，与不中断时一致。
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path


def p_mix(p: float, q: float | None, g: int) -> tuple[float, bool]:
    """返回 (这一组有成有败的概率, 是否带提示)。"""
    plain = 1.0 - (1.0 - p) ** g - p ** g
    # 只在提示确实有帮助（q > p）且任务还没学会（p < 0.5）时考虑带提示：提示让成功率下降时
    # P_mix 也可能变大（带提示的局失败、不带的成功），但那是靠提示制造失败，不是我们要的信号
    if q is None or q <= p or p >= 0.5:
        return plain, False
    h = g // 2
    hinted = 1.0 - (1.0 - p) ** (g - h) * (1.0 - q) ** h - p ** (g - h) * q ** h
    return (hinted, True) if hinted > plain else (plain, False)


class TaskScheduler:
    def __init__(self, tasks: list[str], group_n: int, prior_path: str | None = None, hintable=None,
                 eps: float = 0.02, seed: int = 0, prior_cap: int = 8, power: float = 4.0):
        self.tasks = sorted(set(tasks))
        self.g = group_n
        self.eps = eps
        self.power = power
        self.seed = seed
        self.hintable = hintable if hintable is not None else (lambda t: False)
        self.s = {t: [1.0, 1.0] for t in self.tasks}          # 不带提示：Beta(α, β)
        self.sh = {t: [1.0, 1.0] for t in self.tasks if self.hintable(t)}  # 带提示
        if prior_path and os.path.exists(prior_path):
            st = json.load(open(prior_path))
            st = st.get("tasks", st)  # configs/clean_sched_prior.json 把逐任务计数放在 "tasks" 下
            for t in self.tasks:
                v = st.get(t)
                if not v:
                    continue
                for key, d in (("plain", self.s), ("hint", self.sh)):
                    w, n = (v.get(key) or [0, 0])[:2]
                    if t in d and n:
                        k = min(1.0, prior_cap / n)  # 先验最多相当于 prior_cap 局
                        d[t][0] += k * w
                        d[t][1] += k * (n - w)

    def mean(self, t: str, hinted: bool = False) -> float | None:
        d = self.sh if hinted else self.s
        if t not in d:
            return None
        a, b = d[t]
        return a / (a + b)

    def update(self, task: str, won: bool, hinted: bool):
        d = self.sh if hinted else self.s
        if task in d:
            d[task][0 if won else 1] += 1.0

    def plan(self, round_idx: int, n: int) -> list[tuple[str, bool]]:
        """第 round_idx 轮的 n 个 (任务, 是否带提示)。"""
        rng = random.Random(self.seed * 1_000_003 + round_idx)
        keys = []
        for t in self.tasks:
            pm, hint = p_mix(self.mean(t), self.mean(t, True), self.g)
            w = pm ** self.power + self.eps
            keys.append((rng.random() ** (1.0 / w), t, hint))  # Efraimidis–Spirakis 加权不放回抽样
        keys.sort(reverse=True)
        return [(t, h) for _, t, h in keys[:n]]

    def replay_log(self, path: str | None):
        """从每局日志重建后验（只用 split=train 的局）。"""
        if not path or not os.path.exists(path):
            return 0
        k = 0
        for line in open(path):
            try:
                e = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if e.get("split") == "train":
                self.update(e["task"], float(e["won"]) > 0.5, bool(e.get("hinted")))
                k += 1
        return k

    def summary(self) -> dict:
        ps = [self.mean(t) for t in self.tasks]
        pm = [p_mix(self.mean(t), self.mean(t, True), self.g) for t in self.tasks]
        return {"tasks": len(self.tasks), "hintable": len(self.sh),
                "mean_p": sum(ps) / len(ps), "mean_pmix": sum(x for x, _ in pm) / len(pm),
                "hint_chosen_frac": sum(h for _, h in pm) / len(pm)}


def build_from_env() -> dict | None:
    """MCVLA_SCHED=1 时启用。返回构造参数；MCVLA_SCHED_HINT=1 时允许带提示。"""
    if os.environ.get("MCVLA_SCHED", "") != "1":
        return None
    root = Path(__file__).resolve().parents[3]
    return {"prior_path": os.environ.get("MCVLA_SCHED_PRIOR", str(root / "configs" / "clean_sched_prior.json")),
            "eps": float(os.environ.get("MCVLA_SCHED_EPS", 0.02)),
            "power": float(os.environ.get("MCVLA_SCHED_POW", 4.0)),
            "hint": os.environ.get("MCVLA_SCHED_HINT", "") == "1"}


def hintable_fn():
    from mcvla.rl.hints import task_hint

    cache = {}

    def f(t):
        if t not in cache:
            try:
                cache[t] = bool(task_hint(t))
            except Exception:  # noqa: BLE001
                cache[t] = False
        return cache[t]
    return f
