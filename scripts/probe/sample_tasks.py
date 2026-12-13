"""从 OpenHA 任务池按任务族分层随机抽样，并均匀分成若干份（每份由一个探测进程顺序执行）。

用法：python scripts/probe/sample_tasks.py --out outputs/probe_v3/shards.json --shards 16 --seed 0
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.environ["OPENHA_ROOT"])

QUOTA = {"mine": 24, "kill": 16, "craft2x2": 14, "craft3x3": 22, "smelt": 12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from openagents.envs.tasks.craft_item import craft_item_spawn_dict as C
    from openagents.envs.tasks.smelt_item import get_available_smelt_item_tasks
    from openagents.envs.tasks.task_manager import get_available_tasks

    tasks = get_available_tasks()
    smelt = set(get_available_smelt_item_tasks())
    pools = {
        "mine": [t for t in tasks if t.startswith("mine_block:")],
        "kill": [t for t in tasks if t.startswith("kill_entity:")],
        "craft2x2": [t for t in tasks if t in C and not C[t]["need_crafting_table"]],
        "craft3x3": [t for t in tasks if t in C and C[t]["need_crafting_table"]],
        # 任务生成器优先匹配合成配置，所以只有不在合成表里的熔炼任务才真正是熔炼
        "smelt": [t for t in tasks if t in smelt and t not in C],
    }
    rng = random.Random(a.seed)
    chosen = []
    for fam, n in QUOTA.items():
        pool = sorted(pools[fam])
        for t in rng.sample(pool, min(n, len(pool))):
            chosen.append({"task": t, "fam": fam})
    rng.shuffle(chosen)
    shards = [[] for _ in range(a.shards)]
    for i, c in enumerate(chosen):
        shards[i % a.shards].append(c["task"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"seed": a.seed, "quota": QUOTA, "pool_sizes": {k: len(v) for k, v in pools.items()},
               "tasks": chosen, "shards": shards}, open(a.out, "w"), indent=1)
    print({k: len(v) for k, v in pools.items()}, "chosen", len(chosen))


if __name__ == "__main__":
    main()
