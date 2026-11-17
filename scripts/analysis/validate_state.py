"""在探测轨迹上验证状态提取工具。

1) 射线：每次 mine_block[X] 增加时，前 1~3 步的准星目标应当是 X。
2) 生物：武器 use_item 增加（且同一步没有挖方块）视为命中，统计命中时与目标的距离，检验 mobs 坐标单位。
3) GUI：info 里有物品的背包槽，画面上应当非空（检验布局坐标）；合成格解析序列、产物格何时出现。

用法：python scripts/analysis/validate_state.py outputs/probe_v2 > outputs/probe_v2/validate.txt
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mcvla.state import gui_parser as gp  # noqa: E402
from mcvla.state.raycast import nearest_target, raycast, voxel_map  # noqa: E402


def load(d):
    return [json.loads(l) for l in open(d / "steps.jsonl")]


def diff_stats(prev, cur, key):
    a, b = (prev.get(key) or {}), (cur.get(key) or {})
    return {k: b[k] - a.get(k, 0) for k in b if b[k] - a.get(k, 0) > 0}


def check_mine(d, rows, report):
    target = d.name.split("_", 2)[-1]
    events, ok = 0, 0
    trace = []
    last_vmap = {}
    hits = {}
    for r in rows:
        if r.get("voxels") is not None:
            last_vmap = voxel_map(r["voxels"])
        h = raycast(r["player_pos"], last_vmap) if last_vmap else None
        hits[r["step"]] = h
    for i in range(1, len(rows)):
        mined = diff_stats(rows[i - 1]["stats_nonzero"], rows[i]["stats_nonzero"], "mine_block")
        for blk in mined:
            events += 1
            prev_hits = [hits.get(rows[i]["step"] - k) for k in (1, 2, 3)]
            got = [h.block for h in prev_hits if h]
            match = blk in got
            ok += int(match)
            trace.append(f"    step {rows[i]['step']}: mined {blk}; raycast t-1..t-3 = {got} -> {'OK' if match else 'MISS'}")
    nt = [nearest_target(r["player_pos"], voxel_map(r["voxels"]), {target}) for r in rows if r.get("voxels")]
    seen = sum(x is not None for x in nt)
    report.append(f"  [ray] mine events {ok}/{events} matched; target {target} within voxel box on {seen}/{len(nt)} steps")
    report.extend(trace[:8])


def check_kill(d, rows, report):
    target = d.name.split("_", 2)[-1]
    weapon_hits, dists = 0, []
    for i in range(1, len(rows)):
        used = diff_stats(rows[i - 1]["stats_nonzero"], rows[i]["stats_nonzero"], "use_item")
        mined = diff_stats(rows[i - 1]["stats_nonzero"], rows[i]["stats_nonzero"], "mine_block")
        if used and not mined:
            weapon_hits += 1
            mobs = [m for m in (rows[i - 1]["mobs"] or []) if target in m.get("name", "").lower()]
            if mobs:
                dists.append(min(math.sqrt(m["x"] ** 2 + m["y"] ** 2 + m["z"] ** 2) for m in mobs))
    killed = rows[-1]["stats_nonzero"].get("kill_entity", {})
    all_d = [min(math.sqrt(m["x"] ** 2 + m["y"] ** 2 + m["z"] ** 2) for m in r["mobs"] if target in m.get("name", "").lower())
             for r in rows if r["mobs"] and any(target in m.get("name", "").lower() for m in r["mobs"])]
    report.append(f"  [mob] hits(use_item w/o mining)={weapon_hits}, killed={killed}, "
                  f"dist at hit={np.round(dists, 2).tolist()}, dist over episode min/med/max="
                  f"{(round(min(all_d), 2), round(float(np.median(all_d)), 2), round(max(all_d), 2)) if all_d else None}")


def check_gui(d, rows, report, layout):
    bank = gp.IconBank()
    frames = {int(p.stem): p for p in (d / "frames").glob("*.jpg")}
    ok = tot = 0
    seq = []
    craft_step = None
    for i, r in enumerate(rows):
        if i and diff_stats(rows[i - 1]["stats_nonzero"], r["stats_nonzero"], "craft_item") and craft_step is None:
            craft_step = r["step"]
        if not r["isGuiOpen"] or r["step"] not in frames:
            continue
        img = np.asarray(Image.open(frames[r["step"]]).convert("RGB"))
        inv = r["inventory"]
        a, b = gp.inventory_visible_check(img, inv)
        ok, tot = ok + a, tot + b
        bank.harvest(img, inv)
        parsed = gp.parse(img, layout, bank)
        key = json.dumps({k: v for k, v in parsed.items() if k != "arrow_progress"})
        if not seq or seq[-1][1] != key:
            seq.append((r["step"], key, parsed.get("arrow_progress")))
    report.append(f"  [gui] layout={layout} inventory-slot visibility agreement {ok}/{tot} "
                  f"({ok / max(tot, 1):.3f}); craft event at step {craft_step}; templates={sorted(bank.bank)}")
    for s, k, arrow in seq[:25]:
        report.append(f"    step {s}: {k}" + (f" arrow={arrow:.2f}" if arrow is not None else ""))


def main(root):
    root = Path(root)
    report = []
    for d in sorted(p.parent for p in root.rglob("steps.jsonl")):
        rows = load(d)
        summ = json.load(open(d / "summary.json")) if (d / "summary.json").exists() else {}
        cfg = json.load(open(d / "task_config.json"))
        report.append(f"== {d.relative_to(root)}  success={summ.get('success')} steps={summ.get('steps')}")
        name = d.name
        try:
            if name.startswith("mine_block"):
                check_mine(d, rows, report)
            elif name.startswith("kill_entity"):
                check_kill(d, rows, report)
            else:
                # 熔炼任务在探测时单独放在 smelt 目录；需要工作台的合成任务会把 0 号槽设为禁用
                forbidden = cfg.get("callback", {}).get("init_inventory", {}).get("forbidden_slots", [])
                layout = "furnace" if "smelt" in d.parts else ("crafting_table" if 0 in forbidden else "inventory")
                check_gui(d, rows, report, layout)
        except Exception as e:  # noqa: BLE001
            report.append(f"  ERROR {e!r}")
    print("\n".join(report))


if __name__ == "__main__":
    main(sys.argv[1])
