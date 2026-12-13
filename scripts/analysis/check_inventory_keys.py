"""回归检查：GUI 里程碑与背包槽位键的类型无关。

离线探测的 info 经过 JSON 化（背包键是字符串 "0".."35"），在线环境直接用 MineStudio 的 info（键是整数）。
修复前，gui_parser.IconBank.harvest 只认字符串键：在线一个图标模板都学不到，craft / smelt 的里程碑只剩 {0, 1}。
这里对探测轨迹分别用字符串键、整数键计算里程碑，要求逐步完全相同。
用法（远端）：PYTHONPATH=src python scripts/analysis/check_inventory_keys.py [每个任务取几局，默认 2]
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from mcvla.credit import phi as P

TASKS = [("craft_item_terracotta", True), ("craft_item_brick", True), ("craft_item_cooked_cod", True),
         ("craft_item_yellow_wool", False), ("craft_item_chest", False), ("craft_item_bowl", False)]


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    ok, n = True, 0
    for task, smelt in TASKS:
        for d in sorted(glob.glob(f"outputs/probe_v3/w*/rep*/{task}"))[:k]:
            d = Path(d)
            rows = [json.loads(line) for line in open(d / "steps.jsonl")]
            frames = {int(p.stem): np.asarray(Image.open(p).convert("RGB")) for p in (d / "frames").glob("*.jpg")}
            target = task.split("_", 2)[2]
            recs = [r for r in P.load_recipes(os.environ["OPENHA_ROOT"], target) if (r.kind == "smelting") == smelt]
            fam = "smelt" if smelt else "craft"
            as_int = [dict(r, inventory={int(q): v for q, v in (r["inventory"] or {}).items()}) for r in rows]
            m_str = P.milestones(fam, P.components_gui(rows, target, recs, frames, smelt))
            m_int = P.milestones(fam, P.components_gui(as_int, target, recs, frames, smelt))
            same = bool(np.array_equal(m_str, m_int))
            ok &= same
            n += 1
            print(f"[{'PASS' if same else 'FAIL'}] {d.parent.parent.name}/{d.parent.name}/{task}: "
                  f"milestones {sorted(set(int(x) for x in m_str))} (str) vs {sorted(set(int(x) for x in m_int))} (int)")
    print(f"{'ALL PASS' if ok else 'SOME CHECKS FAILED'} ({n} trajectories)")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
