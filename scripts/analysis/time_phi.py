"""测量 Φ 分量计算的耗时（每步毫秒数），判断能否放进在线 RL 循环。

RL 中画面直接是内存数组，不需要读 JPEG，所以把「读图」和「计算」分开计时。
用法：python scripts/analysis/time_phi.py outputs/probe_v3 --per-fam 8
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), os.environ["OPENHA_ROOT"]]
from mcvla.credit import phi as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--per-fam", type=int, default=8)
    a = ap.parse_args()
    from openagents.agents.base_agent import MineCraftAgent
    from openagents.envs.tasks.craft_item import get_available_craft_item_tasks

    craft = set(get_available_craft_item_tasks())
    mapper, tr = MineCraftAgent.init_action_mapper_and_transformer()
    by = {"mine": [], "kill": [], "craft": [], "smelt": []}
    for d in sorted(p.parent for p in Path(a.root).rglob("summary.json")):
        task = json.load(open(d / "summary.json"))["task"]
        if ":" not in task:
            continue
        f = task.split(":")[0]
        fam = {"mine_block": "mine", "kill_entity": "kill"}.get(f, "craft" if task in craft else "smelt")
        by[fam].append((d, task))
    random.seed(0)
    res = {}
    for fam, lst in by.items():
        tot_steps = t_load = t_comp = t_dec = 0.0
        for d, task in random.sample(lst, min(a.per_fam, len(lst))):
            rows = [json.loads(l) for l in open(d / "steps.jsonl")]
            target = task.split(":", 1)[1]
            t0 = time.perf_counter()
            attack = P.decode_attack(rows, mapper, tr) if fam in ("mine", "kill") else None
            t_dec += time.perf_counter() - t0
            if fam in ("craft", "smelt"):
                t0 = time.perf_counter()
                frames = {int(p.stem): np.asarray(Image.open(p).convert("RGB")) for p in (d / "frames").glob("*.jpg")}
                t_load += time.perf_counter() - t0
                recs = [r for r in P.load_recipes(os.environ["OPENHA_ROOT"], target) if (r.kind == "smelting") == (fam == "smelt")]
                t0 = time.perf_counter()
                P.components_gui(rows, target, recs, frames, fam == "smelt")
            elif fam == "mine":
                t0 = time.perf_counter()
                P.components_mine(rows, target, attack, {})
            else:
                t0 = time.perf_counter()
                P.components_kill(rows, target, attack)
            t_comp += time.perf_counter() - t0
            tot_steps += len(rows)
        res[fam] = {"steps": int(tot_steps),
                    "compute_ms_per_step": round(1000 * t_comp / tot_steps, 3),
                    "action_decode_ms_per_step": round(1000 * t_dec / tot_steps, 3),
                    "jpeg_load_ms_per_step": round(1000 * t_load / tot_steps, 3)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
