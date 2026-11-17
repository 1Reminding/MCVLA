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


def abs_cells(r, vmap):
    fx, fy, fz = (math.floor(r["player_pos"][k]) for k in ("x", "y", "z"))
    return {(x + fx, y + fy, z + fz): b for (x, y, z), b in vmap.items()}


def check_mine(d, rows, report):
    """破坏时刻 = 上一步准星命中的方块在这一步从 voxels 消失；再看 mine_block 统计晚了几步。"""
    target = d.name.split("_", 2)[-1]
    breaks = []  # (step, block)
    prev = None
    for r in rows:
        if r.get("voxels") is None:
            prev = None
            continue
        vmap = voxel_map(r["voxels"])
        cur = {"abs": abs_cells(r, vmap), "hit": raycast(r["player_pos"], vmap), "pos": r["player_pos"]}
        if prev and prev["hit"]:
            fx, fy, fz = (math.floor(prev["pos"][k]) for k in ("x", "y", "z"))
            c = prev["hit"].cell
            a = (c[0] + fx, c[1] + fy, c[2] + fz)
            if cur["abs"].get(a) != prev["hit"].block:
                breaks.append((r["step"], prev["hit"].block))
        prev = cur
    stat_events = []
    for i in range(1, len(rows)):
        for blk in diff_stats(rows[i - 1]["stats_nonzero"], rows[i]["stats_nonzero"], "mine_block"):
            stat_events.append((rows[i]["step"], blk))
    matched, lags = 0, []
    for s, blk in stat_events:
        cands = [bs for bs, bb in breaks if bb == blk and 0 <= s - bs <= 15]
        if cands:
            matched += 1
            lags.append(s - max(cands))
    report.append(f"  [ray] stat mine events {matched}/{len(stat_events)} explained by a raycast-target disappearing "
                  f"(lag steps {lags}); raycast breaks={breaks[:6]}{'...' if len(breaks) > 6 else ''}")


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


def check_gui(d, rows, report):
    bank = gp.IconBank()
    frames = {int(p.stem): p for p in (d / "frames").glob("*.jpg")}
    ok = tot = 0
    flag_disagree = n_frames = 0
    layouts = Counter()
    seq = []
    craft_step = None
    for i, r in enumerate(rows):
        if i and craft_step is None and diff_stats(rows[i - 1]["stats_nonzero"], r["stats_nonzero"], "craft_item"):
            craft_step = r["step"]
        if r["step"] not in frames:
            continue
        img = np.asarray(Image.open(frames[r["step"]]).convert("RGB"))
        parsed = gp.parse(img, bank, r["inventory"])
        n_frames += 1
        flag_disagree += int((parsed is not None) != bool(r["isGuiOpen"]))
        if parsed is None:
            key = "NO_GUI"
        else:
            layouts[(parsed["layout"], parsed["recipe_book"])] += 1
            o = gp.origin(img, parsed["recipe_book"])
            a, b = gp.inventory_visible_check(img, r["inventory"], o)
            ok, tot = ok + a, tot + b
            key = json.dumps({k: v for k, v in parsed.items() if k not in ("arrow_progress", "score")})
        if not seq or seq[-1][1] != key:
            seq.append((r["step"], key))
    report.append(f"  [gui] layouts={dict(layouts)} slot agreement {ok}/{tot} ({ok / max(tot, 1):.3f}); "
                  f"isGuiOpen vs image disagree {flag_disagree}/{n_frames}; craft event step {craft_step}; "
                  f"templates={sorted(bank.bank)}")
    for s, k in seq[:30]:
        report.append(f"    step {s}: {k}")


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
                check_gui(d, rows, report)
        except Exception as e:  # noqa: BLE001
            report.append(f"  ERROR {e!r}")
    print("\n".join(report))


if __name__ == "__main__":
    main(sys.argv[1])
