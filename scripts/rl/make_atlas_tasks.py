"""任务图谱的任务表：从 OpenHA 任务池按类别随机抽样（固定种子），写到 configs/atlas_tasks.json。

类别与 scripts/probe/sample_tasks.py 相同：mine / kill / craft2x2 / craft3x3 / smelt（只有不在合成表里的熔炼任务才算熔炼）。
smelt 全部 35 个已在 r4probe2 里各跑过 8 局（GUI 键类型修复之后），这里不再抽。
各类抽样数按任务池大小大致成比例，但每类至少 20 个，保证每类内部的统计（失败阶段、早期预测力）站得住。
用法（远端，需要 OPENHA_ROOT）：python scripts/rl/make_atlas_tasks.py [--seed 7]
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
N = {"mine": 30, "kill": 20, "craft2x2": 25, "craft3x3": 45}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.path.insert(0, os.environ["OPENHA_ROOT"])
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
        "smelt": [t for t in tasks if t in smelt and t not in C],
    }
    rng = random.Random(a.seed)
    chosen = {f: sorted(rng.sample(sorted(pools[f]), n)) for f, n in N.items()}
    order = [t for f in N for t in chosen[f]]
    json.dump(order, open(ROOT / "configs" / "atlas_tasks.json", "w"), indent=0)
    meta = {"seed": a.seed, "pool_sizes": {f: len(v) for f, v in pools.items()}, "n_total": len(tasks),
            "chosen": chosen, "category": {t: f for f, v in pools.items() for t in v}}
    json.dump(meta, open(ROOT / "configs" / "atlas_meta.json", "w"), indent=0)
    print({f: len(v) for f, v in pools.items()}, "total", len(tasks), "-> chosen", {f: len(v) for f, v in chosen.items()})


if __name__ == "__main__":
    main()
