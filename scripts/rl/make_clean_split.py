"""闭环实验的干净任务划分（docs/closed_loop_plan_20261124.md 第 4 节）。

未见任务（测试集）= 任务图谱的 120 个随机任务 + 35 个熔炼任务中随机的 17 个。
  基准里熔炼任务一共只有 35 个，不能全部留出，否则训练里没有熔炼。
  GROW 在这些任务上的逐局结果已经测好（TAG atlas / r4probe2），可以直接复用。
训练任务 = 其余全部任务。RL 任务池 = configs/rl5_train_tasks.json 去掉测试任务，保留原来按能力加权的重复次数。
训练过的任务评测集 = 从 RL 任务池里按类别抽：craft3x3 45、craft2x2 25、mine 30、kill 20、smelt 18（剩下的熔炼全部）。
  评测时换新种子，对应 GROW 论文 Table 2 的 RL-Trained 一栏。
训练中验证集 = 从 RL 任务池里另抽 32 个任务（不与上面两个评测集重叠），只用于监控。
输出：configs/clean_{test,train_pool,eval_trained,val}_tasks.json 与 configs/clean_split_meta.json
"""
import collections
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C = ROOT / "configs"
SEED = 20261124
TRAINED_EVAL = {"craft3x3": 45, "craft2x2": 25, "mine": 30, "kill": 20, "smelt": 18}


def main():
    rng = random.Random(SEED)
    meta = json.load(open(C / "atlas_meta.json"))
    cat = meta["category"]
    atlas = json.load(open(C / "atlas_tasks.json"))
    smelt_all = json.load(open(C / "r4_probe_tasks.json"))[:35]
    assert all(cat[t] == "smelt" for t in smelt_all) and len(set(smelt_all)) == 35
    smelt_test = sorted(rng.sample(smelt_all, 17))
    test = sorted(set(atlas) | set(smelt_test))
    rl_pool = [t for t in json.load(open(C / "rl5_train_tasks.json")) if t not in set(test)]
    distinct = sorted(set(rl_pool))
    by_fam = collections.defaultdict(list)
    for t in distinct:
        by_fam[cat[t]].append(t)
    trained_eval = []
    for f, n in TRAINED_EVAL.items():
        trained_eval += sorted(rng.sample(by_fam[f], min(n, len(by_fam[f]))))
    rest = [t for t in distinct if t not in set(trained_eval)]
    val = sorted(rng.sample(rest, 32))
    assert not set(test) & set(rl_pool) and not set(val) & set(trained_eval) and not set(val) & set(test)
    for name, lst in [("test", test), ("train_pool", rl_pool), ("eval_trained", trained_eval), ("val", val)]:
        json.dump(lst, open(C / f"clean_{name}_tasks.json", "w"), indent=0)
    info = {"seed": SEED, "smelt_test": smelt_test,
            "counts": {name: dict(collections.Counter(cat[t] for t in set(lst))) for name, lst in
                       [("test", test), ("train_pool_distinct", distinct), ("eval_trained", trained_eval), ("val", val)]},
            "train_pool_entries": len(rl_pool), "train_pool_entries_by_family": dict(collections.Counter(cat[t] for t in rl_pool))}
    json.dump(info, open(C / "clean_split_meta.json", "w"), indent=1)
    print(json.dumps(info["counts"], indent=1), "\ntrain pool entries", len(rl_pool), info["train_pool_entries_by_family"])


if __name__ == "__main__":
    main()
