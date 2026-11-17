"""各任务族的阶段机与进度势函数 Φ ∈ [0, 1]（设计见 docs/credit_design_v1_20261117.md）。

输入是一条轨迹的逐步记录（probe_info.py 的 steps.jsonl 格式）+ 逐步画面（GUI 任务）。
输出每一步的 Φ 和离散阶段编号 phase（用于切片段）。

时间对齐：MineStudio 的统计事件比真实发生晚 EVENT_LAG 步，这里统一前移。
"""
from __future__ import annotations

import glob
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from mcvla.state import gui_parser as gp
from mcvla.state.raycast import REACH, nearest_target, raycast, voxel_map

EVENT_LAG = 4
PRE_DONE_CAP = 0.95  # 未完成时 Φ 的上限，Φ=1 只留给真正完成
GUI_SMOOTH = 5


def median_filter(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])
D_MAX = 9.0  # voxels 观测范围（水平 ±6）内的最远距离

# ---------------------------------------------------------------- 游戏常量
MOB_HP = {"sheep": 8, "cow": 10, "pig": 10, "chicken": 4, "rabbit": 3, "wolf": 8, "bee": 10, "cat": 10,
          "ocelot": 10, "fox": 10, "horse": 22, "donkey": 22, "mule": 22, "llama": 22, "polar_bear": 30,
          "panda": 20, "turtle": 30, "zombie": 20, "husk": 20, "drowned": 20, "skeleton": 20, "stray": 20,
          "spider": 16, "cave_spider": 12, "creeper": 20, "witch": 26, "enderman": 40, "slime": 16,
          "blaze": 20, "pillager": 24, "vindicator": 24, "piglin": 16, "zombified_piglin": 20,
          "hoglin": 40, "phantom": 20, "squid": 10, "cod": 3, "salmon": 3, "villager": 20, "iron_golem": 100}
WEAPON_DMG = {"wooden_sword": 4, "golden_sword": 4, "stone_sword": 5, "iron_sword": 6, "diamond_sword": 7,
              "netherite_sword": 8, "wooden_axe": 7, "golden_axe": 7, "stone_axe": 9, "iron_axe": 9,
              "diamond_axe": 9, "netherite_axe": 10}
FUELS_EXACT = {"coal", "charcoal", "coal_block", "stick", "lava_bucket", "blaze_rod", "bamboo", "dried_kelp_block"}
FUEL_SUFFIX = ("_planks", "_log", "_wood", "_slab", "_stairs", "_fence", "_sapling", "_boat")


def is_fuel(item: str) -> bool:
    return item in FUELS_EXACT or item.endswith(FUEL_SUFFIX)


def strip_ns(x: str) -> str:
    return x.split(":", 1)[-1]


def tag_match(tag: str, item: str) -> bool:
    """配方 tag 的近似解析（OpenHA 资产里没有 tag 表）。"""
    t = strip_ns(tag)
    special = {"coals": {"coal", "charcoal"},
               "stone_crafting_materials": {"cobblestone", "blackstone"},
               "stone_tool_materials": {"cobblestone", "blackstone"},
               "soul_fire_base_blocks": {"soul_sand", "soul_soil"}}
    if t in special:
        return item in special[t]
    if t == "logs" or t == "logs_that_burn":
        return item.endswith(("_log", "_wood", "_stem", "_hyphae"))
    if t == "wooden_slabs":
        return item.endswith("_slab") and not any(s in item for s in ("stone", "brick", "quartz", "sandstone", "purpur", "prismarine", "blackstone"))
    singular = t[:-1] if t.endswith("s") else t
    return item == singular or item.endswith("_" + singular) or item.endswith("_" + t)


def ing_ok(spec, item: str) -> bool:
    if item in ("empty", "unknown"):
        return False
    specs = spec if isinstance(spec, list) else [spec]
    for s in specs:
        if "item" in s and strip_ns(s["item"]) == item:
            return True
        if "tag" in s and tag_match(s["tag"], item):
            return True
    return False


# ---------------------------------------------------------------- 配方
@dataclass
class Recipe:
    kind: str  # shaped / shapeless / smelting
    cells: list = field(default_factory=list)  # shaped: [(r, c, spec)]
    h: int = 0
    w: int = 0
    ingredients: list = field(default_factory=list)  # shapeless / smelting
    cook: int = 200


def load_recipes(openha_root: str, target: str) -> list[Recipe]:
    d = os.path.join(openha_root, "openagents/assets/recipes")
    out = []
    for f in glob.glob(os.path.join(d, "*.json")):
        try:
            j = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        res = j.get("result")
        res = strip_ns(res if isinstance(res, str) else (res or {}).get("item", ""))
        if res != target:
            continue
        typ = strip_ns(j.get("type", ""))
        if typ == "crafting_shaped":
            pat = j["pattern"]
            cells = [(r, c, j["key"][ch]) for r, row in enumerate(pat) for c, ch in enumerate(row) if ch != " "]
            out.append(Recipe("shaped", cells=cells, h=len(pat), w=max(len(p) for p in pat)))
        elif typ == "crafting_shapeless":
            out.append(Recipe("shapeless", ingredients=j["ingredients"]))
        elif typ == "smelting":
            out.append(Recipe("smelting", ingredients=[j["ingredient"]], cook=j.get("cookingtime", 200)))
    return out


def grid_progress(grid: list[str], shape: tuple[int, int], recipes: list[Recipe]) -> float:
    """合成格进度：max over 配方与平移 of (放对的格数 − 放错/多余的物品数) / 配方格数，截断到 [0,1]。"""
    H, W = shape
    filled = [(i // W, i % W, g) for i, g in enumerate(grid) if g not in ("empty",)]
    best = 0.0
    for rec in recipes:
        if rec.kind == "shaped":
            if rec.h > H or rec.w > W:
                continue
            n = len(rec.cells)
            for dr in range(H - rec.h + 1):
                for dc in range(W - rec.w + 1):
                    want = {(r + dr, c + dc): spec for r, c, spec in rec.cells}
                    correct = sum(1 for (r, c), spec in want.items() if ing_ok(spec, grid[r * W + c]))
                    wrong = sum(1 for r, c, g in filled if (r, c) not in want or not ing_ok(want[(r, c)], g))
                    wrong -= sum(1 for r, c, g in filled if g == "unknown")  # 未知图标不计错
                    best = max(best, (correct - max(wrong, 0)) / n)
        elif rec.kind == "shapeless":
            pool = [g for _, _, g in filled]
            used, correct = set(), 0
            for spec in rec.ingredients:
                for i, g in enumerate(pool):
                    if i not in used and ing_ok(spec, g):
                        used.add(i); correct += 1; break
            wrong = sum(1 for i, g in enumerate(pool) if i not in used and g != "unknown")
            best = max(best, (correct - wrong) / max(len(rec.ingredients), 1))
    return float(min(1.0, max(0.0, best)))


# ---------------------------------------------------------------- 公共工具
def stat_series(rows, key: str, names: set[str] | None = None) -> np.ndarray:
    """累计统计量（按名字求和），前移 EVENT_LAG 步对齐到真实发生时刻。"""
    v = []
    for r in rows:
        d = (r["stats_nonzero"].get(key) or {})
        v.append(sum(val for k, val in d.items() if names is None or k in names))
    v = np.array(v, dtype=float)
    if EVENT_LAG:
        v = np.concatenate([v[EVENT_LAG:], np.repeat(v[-1:], EVENT_LAG)])
    return v


def done_mask(series: np.ndarray) -> np.ndarray:
    hit = np.where(series > series[0])[0]
    m = np.zeros(len(series), dtype=bool)
    if len(hit):
        m[hit[0]:] = True
    return m


def decode_attack(rows, mapper, transformer) -> np.ndarray:
    from openagents.agents.base_agent import MineCraftAgent

    out = []
    for r in rows:
        a = r["agent_action"]
        if not isinstance(a, dict):
            out.append(False)
            continue
        e = MineCraftAgent.agent_action_to_env_action(
            action={k: np.array(v) for k, v in a.items()}, action_mapper=mapper, action_transformer=transformer)
        out.append(bool(np.asarray(e.get("attack", 0)).any()))
    return np.array(out)


# ---------------------------------------------------------------- 各任务族：先算分量，再按权重组合
# 每个 components_* 返回 dict：分量数组（长度 T）、done（布尔数组）、phase（离散阶段）、diag（诊断量）
DEFAULT_WEIGHTS = {
    "mine": {"seen": 0.1, "approach": 0.3, "aim": 0.1, "prog": 0.5},
    "kill": {"hit": 0.9, "health": 0.1},
    "craft": {"station": 0.2, "grid": 0.6, "res": 0.2},
    "smelt": {"station": 0.2, "inp": 0.25, "fuel": 0.25, "arrow": 0.2, "res": 0.1},
}


def combine(fam: str, comp: dict, weights: dict | None = None) -> np.ndarray:
    w = (weights or DEFAULT_WEIGHTS)[fam]
    tot = sum(w.values()) or 1.0
    phi = sum(w[k] * comp[k] for k in w) / tot
    if fam in ("craft", "smelt"):
        # 单帧解析噪声（光标遮挡、悬停高亮）会让 Φ 跳动：5 帧滑动中值去掉孤立跳变
        phi = median_filter(phi, GUI_SMOOTH)
    phi = phi * PRE_DONE_CAP
    phi[comp["done"]] = 1.0
    return phi


def components_mine(rows, target: str, attack: np.ndarray, t_break: dict) -> dict:
    targets = {target}
    T = len(rows)
    c = {k: np.zeros(T) for k in ("seen", "approach", "aim", "prog")}
    phase = np.zeros(T, dtype=int)
    counter, cur_cell, vmap = 0, None, {}
    prev_cell, prev_counter = None, 0
    broke_at = None
    break_counts, interrupted = [], []
    tb = t_break.get(target, 20.0)
    for i, r in enumerate(rows):
        if r.get("voxels") is not None:
            vmap = voxel_map(r["voxels"])
        pos = r["player_pos"]
        fx, fy, fz = (math.floor(pos[k]) for k in ("x", "y", "z"))
        hit = raycast(pos, vmap) if vmap else None
        nt = nearest_target(pos, vmap, targets) if vmap else None
        aim = hit is not None and hit.block in targets
        cell = (hit.cell[0] + fx, hit.cell[1] + fy, hit.cell[2] + fz) if aim else None
        # 检测真实破坏：上一步攻击中的目标方块这一步消失
        broke_now = False
        if i and prev_cell is not None:
            rel = (prev_cell[0] - fx, prev_cell[1] - fy, prev_cell[2] - fz)
            in_box = abs(rel[0]) <= 7 and abs(rel[1]) <= 3 and abs(rel[2]) <= 7
            if in_box and vmap.get(rel) not in targets:
                broke_now = True
                if broke_at is None:
                    broke_at = i
                break_counts.append(prev_counter)
        # 破坏进度：对同一方块持续攻击才累积，中断或换方块就清零（MC 机制）
        if aim and attack[i]:
            if cell != cur_cell and counter > 0 and not broke_now:
                interrupted.append(counter)
            counter = counter + 1 if cell == cur_cell else 1
            cur_cell = cell
        else:
            if counter > 0 and not broke_now:
                interrupted.append(counter)
            counter, cur_cell = 0, None
        prev_cell, prev_counter = (cell if aim and attack[i] else None), counter
        seen = nt is not None
        c["seen"][i] = seen
        c["approach"][i] = min(1.0, max(0.0, (D_MAX - nt[0]) / (D_MAX - REACH))) if seen else 0.0
        c["aim"][i] = aim
        c["prog"][i] = min(1.0, counter / tb)
        phase[i] = 3 if aim else (2 if seen and nt[0] <= REACH else (1 if seen else 0))
    done = done_mask(stat_series(rows, "mine_block", targets))
    if broke_at is not None and done.any() and broke_at < int(np.argmax(done)):
        done[broke_at:] = True
    phase[done] = 9
    # 挖错方块：mine_block 统计里非目标方块的增量
    wrong = 0
    for i in range(1, T):
        a = rows[i - 1]["stats_nonzero"].get("mine_block") or {}
        b = rows[i]["stats_nonzero"].get("mine_block") or {}
        wrong += sum(max(0, b[k] - a.get(k, 0)) for k in b if k not in targets)
    pre = ~done
    c.update(done=done, phase=phase, diag={
        "break_counts": break_counts,
        "attack_bursts_interrupted": sum(1 for x in interrupted if x >= 2),
        "wasted_attack_steps": int(sum(x for x in interrupted if x >= 2)),
        "wrong_block_breaks": int(wrong),
        "frac_target_unseen": float((c["seen"][pre] == 0).mean()) if pre.any() else 0.0,
    })
    return c


def components_kill(rows, target: str) -> dict:
    T = len(rows)
    weapon = (rows[0].get("equipped_items") or {}).get("mainhand", {}).get("type", "air")
    dmg = WEAPON_DMG.get(weapon, 1)
    need = math.ceil(MOB_HP.get(target, 20) / dmg)
    use = stat_series(rows, "use_item")
    mine = stat_series(rows, "mine_block")
    hits = np.zeros(T)
    for i in range(1, T):
        hits[i] = hits[i - 1] + (use[i] > use[i - 1] and not mine[i] > mine[i - 1])
    health = np.array([float(r["health"] or 0) for r in rows])
    if EVENT_LAG:
        health = np.concatenate([health[EVENT_LAG:], np.repeat(health[-1:], EVENT_LAG)])
    done = done_mask(stat_series(rows, "kill_entity", {target}))
    phase = hits.astype(int)
    phase[done] = 99
    first_hit = int(np.argmax(hits > 0)) if hits[-1] > 0 else None
    return {"hit": np.minimum(1.0, hits / need), "health": health / 20.0, "done": done, "phase": phase,
            "diag": {"weapon": weapon, "need_hits": need, "hits": int(hits[-1]),
                     "health_lost": float(20 - health.min()),
                     "first_hit_step": first_hit,
                     "hits_ge_need_but_alive": bool(hits[-1] >= need and not done.any())}}


def components_gui(rows, target: str, recipes: list, frames: dict, is_smelt: bool) -> dict:
    """frames: step -> RGB ndarray（缺失的步沿用上一次解析）。"""
    T = len(rows)
    bank = gp.IconBank()
    keys = ("station", "inp", "fuel", "arrow", "res") if is_smelt else ("station", "grid", "res")
    c = {k: np.zeros(T) for k in keys}
    gui_open, wrong_station, recipe_book = np.zeros(T, bool), np.zeros(T, bool), np.zeros(T, bool)
    phase = np.zeros(T, dtype=int)
    needs_3x3 = any(r.kind == "shaped" and (r.h > 2 or r.w > 2) for r in recipes) or \
        any(r.kind == "shapeless" and len(r.ingredients) > 4 for r in recipes)
    last = None
    for i, r in enumerate(rows):
        img = frames.get(r["step"])
        if img is not None:
            last = gp.parse(img, bank, r["inventory"])
        elif not r["isGuiOpen"]:
            last = None
        p = last
        if p is None:
            continue
        gui_open[i] = True
        recipe_book[i] = p["recipe_book"]
        if is_smelt:
            if p["layout"] != "furnace":
                wrong_station[i] = True
                continue
            ing = recipes[0].ingredients[0] if recipes else {}
            inp = ing_ok(ing, p.get("input", "empty"))
            fuel = p.get("fuel", "empty")
            fuel_ok = fuel not in ("empty", "unknown") and is_fuel(fuel)
            c["station"][i], c["inp"][i], c["fuel"][i] = 1, inp, fuel_ok
            c["arrow"][i] = p.get("arrow_progress", 0.0) if (inp and fuel_ok) else 0.0
            c["res"][i] = p["result_filled"]
            phase[i] = 1 + inp + 2 * fuel_ok + 4 * p["result_filled"]
        else:
            if p["layout"] == "furnace" or (p["layout"] == "inventory" and needs_3x3):
                wrong_station[i] = True
                continue
            g = grid_progress(p["grid"], p["grid_shape"], [x for x in recipes if x.kind != "smelting"])
            c["station"][i], c["grid"][i] = 1, g
            c["res"][i] = p["result_filled"] and g > 0
            phase[i] = 1 + int(round(g * 10)) + 20 * c["res"][i]
    done = done_mask(stat_series(rows, "craft_item", {target}))
    phase[done] = 99
    pre = ~done
    n_pre = max(int(pre.sum()), 1)
    diag = {"frac_no_gui": float((~gui_open & pre).sum() / n_pre),
            "frac_wrong_station": float((wrong_station & pre).sum() / n_pre),
            "frac_recipe_book": float((recipe_book & pre).sum() / n_pre)}
    if is_smelt:
        ok = c["inp"].astype(bool) & c["fuel"].astype(bool)
        diag["first_loaded_step"] = int(np.argmax(ok)) if ok.any() else None
        diag["steps_result_ready_before_done"] = int((c["res"].astype(bool) & pre).sum())
    else:
        sm = median_filter(c["grid"], GUI_SMOOTH)
        diag["steps_grid_complete_before_done"] = int(((sm >= 0.999) & pre).sum())
        diag["grid_regressions"] = int(sum(1 for i in range(1, T) if pre[i] and sm[i] < sm[i - 1] - 0.05))
        diag["max_grid"] = float(sm[pre].max()) if pre.any() else 1.0
    c.update(done=done, phase=phase, diag=diag)
    return c


# ---------------------------------------------------------------- 片段
def segments(phase: np.ndarray, chunk: int = 4, max_len: int = 20) -> list[tuple[int, int]]:
    """片段边界对齐到动作块（4 步）；阶段编号变化或长度达到 max_len 时切开。返回 [start, end) 列表。"""
    T = len(phase)
    segs, s = [], 0
    for e in range(chunk, T + chunk, chunk):
        e = min(e, T)
        if e >= T or phase[e - 1] != phase[min(e, T - 1)] or e - s >= max_len:
            segs.append((s, e))
            s = e
        if e >= T:
            break
    if s < T:
        segs.append((s, T))
    return segs
