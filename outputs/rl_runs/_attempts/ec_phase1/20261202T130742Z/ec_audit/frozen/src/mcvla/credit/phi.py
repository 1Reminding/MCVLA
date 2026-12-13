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
from mcvla.state.raycast import REACH, eye_origin, raycast, view_dir, visible_target, voxel_map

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
        lag = min(EVENT_LAG, len(v))
        v = np.concatenate([v[lag:], np.repeat(v[-1:], lag)])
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
# v2：负权重项（wrong）表示「在错误的工作站里做了错误的操作」，允许 Φ 低于 0（解决下限效应）
DEFAULT_WEIGHTS = {
    "mine": {"seen": 0.1, "approach": 0.3, "aim": 0.1, "prog": 0.5},
    "kill": {"seen": 0.05, "approach": 0.15, "aim": 0.1, "hit": 0.6, "health": 0.1},
    "craft": {"station": 0.2, "grid": 0.6, "res": 0.2, "wrong": -0.1},
    "smelt": {"station": 0.15, "inp": 0.2, "fuel": 0.2, "lit": 0.15, "arrow": 0.2, "res": 0.1, "wrong": -0.1},
}
GUI_HOLD = 8  # isGuiOpen 为真但单帧检测失败（提示框遮挡等）时，沿用上一帧解析结果的最大帧数
MOB_DMAX, MOB_REACH, MOB_AIM_DEG = 16.0, 3.0, 20.0


def combine(fam: str, comp: dict, weights: dict | None = None) -> np.ndarray:
    w = (weights or DEFAULT_WEIGHTS)[fam]
    w = {k: v for k, v in w.items() if k in comp}
    tot = sum(v for v in w.values() if v > 0) or 1.0
    phi = sum(w[k] * comp[k] for k in w) / tot
    if fam in ("craft", "smelt"):
        # 单帧解析噪声（光标遮挡、悬停高亮）会让 Φ 跳动：5 帧滑动中值去掉孤立跳变
        phi = median_filter(phi, GUI_SMOOTH)
    phi = phi * PRE_DONE_CAP
    phi[comp["done"]] = 1.0
    return phi


def block_aliases(target: str) -> set[str]:
    """任务名与 voxels 方块名不一致的情况：同一物品对应多种方块状态（墙上的火把、植物的茎等）。"""
    a = {target}
    special = {"kelp": ["kelp_plant"], "bamboo": ["bamboo_sapling"], "twisting_vines": ["twisting_vines_plant"],
               "weeping_vines": ["weeping_vines_plant"], "sugar_cane": [], "torch": ["wall_torch"],
               "redstone_torch": ["redstone_wall_torch"], "soul_torch": ["soul_wall_torch"]}
    a.update(special.get(target, []))
    for suf, wall in (("_sign", "_wall_sign"), ("_banner", "_wall_banner"), ("_head", "_wall_head"),
                      ("_skull", "_wall_skull"), ("_coral_fan", "_coral_wall_fan")):
        if target.endswith(suf):
            a.add(target[: -len(suf)] + wall)
    return a


def components_mine(rows, target: str, attack: np.ndarray, t_break: dict) -> dict:
    targets = block_aliases(target)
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
        # v2：只有视线可达、在视野内的目标才算「看得见」（墙后、地下的不算）
        nt = visible_target(pos, vmap, targets) if vmap else None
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


# 1.16 攻击速度（次/秒）→ 冷却 tick 数 = 20 / 速度。未列出的物品按空手（4.0）。
ATTACK_SPEED = {"wooden_sword": 1.6, "golden_sword": 1.6, "stone_sword": 1.6, "iron_sword": 1.6,
                "diamond_sword": 1.6, "netherite_sword": 1.6, "wooden_axe": 0.8, "stone_axe": 0.8,
                "iron_axe": 0.9, "golden_axe": 1.0, "diamond_axe": 1.0, "netherite_axe": 1.0}
SWING_MATCH_WINDOW = 6  # 命中（对齐后的统计事件）与挥击动作之间允许的步数误差


def components_kill(rows, target: str, attack: np.ndarray | None = None) -> dict:
    """战斗进度 = 累计有效伤害 / 目标血量。

    MC 1.16 攻击冷却：挥击时的伤害 = 基础伤害 × (0.2 + 0.8 p²)，p = 距上次挥击的 tick / 冷却时长（截断到 1）。
    挥击 = 攻击键的上升沿（按住不放不会重复攻击实体）。命中 = 武器 use_item 增量且同一步没有挖方块。
    不传 attack 时退化为「每次命中按满伤害」。
    """
    T = len(rows)
    weapon = (rows[0].get("equipped_items") or {}).get("mainhand", {}).get("type", "air")
    dmg = WEAPON_DMG.get(weapon, 1)
    hp = MOB_HP.get(target, 20)
    need = math.ceil(hp / dmg)
    cd = 20.0 / ATTACK_SPEED.get(weapon, 4.0)
    use = stat_series(rows, "use_item")
    mine = stat_series(rows, "mine_block")
    swings = []
    if attack is not None:
        swings = [i for i in range(T) if attack[i] and (i == 0 or not attack[i - 1])]
    hits = np.zeros(T)
    eff = np.zeros(T)
    mults = []
    for i in range(1, T):
        is_hit = use[i] > use[i - 1] and not mine[i] > mine[i - 1]
        hits[i] = hits[i - 1] + is_hit
        add = 0.0
        if is_hit:
            m = 1.0
            if swings:
                cand = [s for s in swings if i - SWING_MATCH_WINDOW <= s <= i]
                if cand:
                    s = cand[-1]
                    prev = [x for x in swings if x < s]
                    gap = s - prev[-1] if prev else s + cd  # 第一次挥击：冷却已满
                    p = min(1.0, (gap + 0.5) / cd)
                    m = 0.2 + 0.8 * p * p
            mults.append(m)
            add = dmg * m
        eff[i] = eff[i - 1] + add
    health = np.array([float(r["health"] or 0) for r in rows])
    if EVENT_LAG:
        lag = min(EVENT_LAG, len(health))
        health = np.concatenate([health[lag:], np.repeat(health[-1:], lag)])
    done = done_mask(stat_series(rows, "kill_entity", {target}))
    # v2：平滑饱和。伤害估计偏高时（例如马的血量 15–30 不定），线性截断会让后续命中看不出进展
    hit_frac = 1.0 - np.exp(-1.2 * eff / hp)
    # v2：被动生物在 info["mobs"] 里有相对坐标（敌对生物没有），用来给出接近和瞄准项
    seen, approach, aim = np.zeros(T), np.zeros(T), np.zeros(T)
    tname = target.replace("_", "")
    n_with_pos = 0
    for i, r in enumerate(rows):
        mobs = [m for m in (r.get("mobs") or []) if tname in str(m.get("name", "")).lower().replace("_", "")]
        if not mobs:
            continue
        n_with_pos += 1
        pos = r["player_pos"]
        d = view_dir(float(pos["pitch"]), float(pos["yaw"]))
        best = None
        for m in mobs:
            vx, vy, vz = float(m["x"]), float(m["y"]) + 0.5 - 1.62, float(m["z"])
            dist = math.sqrt(vx * vx + vy * vy + vz * vz) or 1e-6
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (vx * d[0] + vy * d[1] + vz * d[2]) / dist))))
            if best is None or dist < best[0]:
                best = (dist, ang)
        dist, ang = best
        seen[i] = ang <= 40.0
        approach[i] = min(1.0, max(0.0, (MOB_DMAX - dist) / (MOB_DMAX - MOB_REACH)))
        aim[i] = ang <= MOB_AIM_DEG and dist <= MOB_REACH + 2
    phase = np.floor(hit_frac * 4).astype(int)
    phase[done] = 99
    first_hit = int(np.argmax(hits > 0)) if hits[-1] > 0 else None
    if n_with_pos:
        phase = phase * 10 + (aim > 0) * 2 + (approach > 0.5)
        phase[done] = 99
    return {"hit": hit_frac, "health": health / 20.0, "seen": seen, "approach": approach, "aim": aim,
            "done": done, "phase": phase,
            "diag": {"weapon": weapon, "need_hits": need, "hits": int(hits[-1]),
                     "mean_cooldown_mult": float(np.mean(mults)) if mults else None,
                     "eff_damage_frac": float(eff[-1] / hp),
                     "health_lost": float(20 - health.min()),
                     "first_hit_step": first_hit,
                     "hits_ge_need_but_alive": bool(hits[-1] >= need and not done.any()),
                     "eff_dmg_ge_hp_but_alive": bool(eff[-1] >= hp and not done.any()),
                     "frac_steps_mob_pos": n_with_pos / max(T, 1)}}


def _inv_counts(inv) -> dict:
    out = {}
    for st in (inv or {}).values():
        t = st.get("type", "none")
        if t not in ("none", "air"):
            out[t] = out.get(t, 0) + int(st.get("quantity", 0))
    return out


def _conserve(names: list, missing: dict) -> list:
    """背包守恒：某种物品在格子里出现的格数，不能超过它离开背包的数量（每格至少 1 个）。
    超出的部分（以及幽灵预览、未知图标）一律按空格处理。"""
    budget = dict(missing)
    out = []
    for n in names:
        if n in ("empty", "ghost", "unknown"):
            out.append("empty" if n != "unknown" else "unknown")
            continue
        if budget.get(n, 0) > 0:
            budget[n] -= 1
            out.append(n)
        else:
            out.append("empty")
    return out


def components_gui(rows, target: str, recipes: list, frames: dict, is_smelt: bool) -> dict:
    """frames: step -> RGB ndarray（缺失的步沿用上一次解析）。

    v2 相对 v1 的改动：
      - 幽灵配方（配方书预览）：红底格子按空格处理；
      - 背包守恒：格子/输入槽/燃料槽里的物品必须真的离开了背包才算数，产物只在配方确实摆齐时才算；
      - GUI 检测滞回：isGuiOpen 为真但单帧检测失败（提示框遮挡等）时，沿用上一帧结果最多 GUI_HOLD 帧；
      - 熔炼增加「熔炉在烧」（火焰图标）；
      - 错误工作站里放了物品 → wrong=1（负权重，允许 Φ 低于 0）。
    """
    T = len(rows)
    bank = gp.IconBank()
    keys = ("station", "inp", "fuel", "lit", "arrow", "res", "wrong") if is_smelt else ("station", "grid", "res", "wrong")
    c = {k: np.zeros(T) for k in keys}
    gui_open, wrong_station, recipe_book = np.zeros(T, bool), np.zeros(T, bool), np.zeros(T, bool)
    phase = np.zeros(T, dtype=int)
    needs_3x3 = any(r.kind == "shaped" and (r.h > 2 or r.w > 2) for r in recipes) or \
        any(r.kind == "shapeless" and len(r.ingredients) > 4 for r in recipes)
    last, hold = None, 0
    base = {}  # 每种物品在背包里出现过的最大数量（基准）
    n_ghost = 0
    for i, r in enumerate(rows):
        inv = _inv_counts(r["inventory"])
        for k, v in inv.items():
            base[k] = max(base.get(k, 0), v)
        missing = {k: base[k] - inv.get(k, 0) for k in base if base[k] - inv.get(k, 0) > 0}
        img = frames.get(r["step"])
        if img is not None:
            p_now = gp.parse(img, bank, r["inventory"])
            if p_now is not None:
                last, hold = p_now, 0
            elif r["isGuiOpen"] and last is not None and hold < GUI_HOLD:
                hold += 1
            else:
                last, hold = None, 0
        elif not r["isGuiOpen"]:
            last, hold = None, 0
        p = last
        if p is None:
            continue
        gui_open[i] = True
        recipe_book[i] = p["recipe_book"]
        if is_smelt:
            if p["layout"] != "furnace":
                wrong_station[i] = True
                grid = _conserve(p.get("grid", []), missing)
                c["wrong"][i] = any(g not in ("empty", "unknown") for g in grid)
                continue
            ing = recipes[0].ingredients[0] if recipes else {}
            inp_name, fuel_name = _conserve([p.get("input", "empty"), p.get("fuel", "empty")], missing)
            inp = ing_ok(ing, inp_name)
            fuel_ok = fuel_name not in ("empty", "unknown") and is_fuel(fuel_name)
            lit = bool(p.get("lit")) and inp
            c["station"][i], c["inp"][i], c["fuel"][i], c["lit"][i] = 1, inp, fuel_ok, lit
            c["arrow"][i] = p.get("arrow_progress", 0.0) if inp and (fuel_ok or lit) else 0.0
            c["res"][i] = p["result_filled"] and (inp or c["res"][i - 1] > 0 if i else inp)
            if c["res"][i]:
                c["arrow"][i] = 1.0  # 产物出现后箭头会归零开始烤下一份，这里视为已完成，避免假倒退
            phase[i] = 1 + inp + 2 * fuel_ok + 4 * lit + 8 * c["res"][i]
        else:
            n_ghost += sum(g == "ghost" for g in p.get("grid", []))
            if p["layout"] == "furnace" or (p["layout"] == "inventory" and needs_3x3):
                wrong_station[i] = True
                grid = _conserve(p.get("grid", []), missing)
                c["wrong"][i] = any(g not in ("empty", "unknown") for g in grid)
                continue
            grid = _conserve(p["grid"], missing)
            g = grid_progress(grid, p["grid_shape"], [x for x in recipes if x.kind != "smelting"])
            c["station"][i], c["grid"][i] = 1, g
            # 产物只在配方确实摆齐（守恒后进度满）时才算：排除幽灵预览产物
            c["res"][i] = p["result_filled"] and g >= 0.999
            phase[i] = 1 + int(round(g * 10)) + 20 * c["res"][i]
    done = done_mask(stat_series(rows, "craft_item", {target}))
    phase[done] = 99
    pre = ~done
    n_pre = max(int(pre.sum()), 1)
    diag = {"frac_no_gui": float((~gui_open & pre).sum() / n_pre),
            "frac_wrong_station": float((wrong_station & pre).sum() / n_pre),
            "frac_recipe_book": float((recipe_book & pre).sum() / n_pre),
            "ghost_slot_frames": int(n_ghost)}
    if is_smelt:
        ok = c["inp"].astype(bool) & c["fuel"].astype(bool)
        diag["first_loaded_step"] = int(np.argmax(ok)) if ok.any() else None
        diag["steps_result_ready_before_done"] = int((c["res"].astype(bool) & pre).sum())
        diag["frac_lit"] = float(c["lit"][pre].mean()) if pre.any() else 0.0
    else:
        sm = median_filter(c["grid"], GUI_SMOOTH)
        diag["steps_grid_complete_before_done"] = int(((sm >= 0.999) & pre).sum())
        diag["grid_regressions"] = int(sum(1 for i in range(1, T) if pre[i] and sm[i] < sm[i - 1] - 0.05))
        diag["max_grid"] = float(sm[pre].max()) if pre.any() else 1.0
    # 逐步的界面状态（任务图谱用；不在 DEFAULT_WEIGHTS 里，不影响 Φ）：界面是否解析到、是否开着配方书、是否在错误工作台
    c.update(done=done, phase=phase, diag=diag,
             gui=gui_open.astype(float), rb=recipe_book.astype(float), ws=wrong_station.astype(float))
    return c


# ---------------------------------------------------------------- 里程碑（v3 信用分配用的状态抽象）
# 里程碑只用来给状态分组，不当奖励用：每个里程碑值多少，由结果在训练中在线标定（见 rl/advantage.py）。
# 所以这里不需要权重，也不要求编号有序；只要求「由智能体造成、可验证、同一里程碑内的状态成功率相近」。
#   mine ：0 看不见目标  1 看得见、够不着  2 够得着、没对准  3 对准、破坏进度 < 1/2  4 破坏进度 ≥ 1/2
#   kill ：0 未造成伤害  1 有效伤害 < 1/2 血量  2 < 1 倍血量  3 已够击杀但未死（冷却/判定）
#          不用距离、角度：生物自己会动，被击退也会改变距离，这些变化不全是智能体造成的
#   craft：0 无界面  1 正确工作站、格子空  2 配方 < 1/2  3 配方 ≥ 1/2  4 配方齐（产物可取）
#   smelt：0 无界面  1 熔炉、未放对  2 只放了原料  3 只放了燃料  4 原料+燃料，箭头 < 1/2  5 箭头 ≥ 1/2  6 产物可取
#   两个 GUI 族：7 = 错误工作站里放了东西
#   全部：9 = 完成
MS_DONE = 9
MS_WRONG = 7


def milestones(fam: str, comp: dict) -> np.ndarray:
    """逐步里程碑编号（长度 T）。comp 是 components_* 的输出。"""
    done = np.asarray(comp["done"], dtype=bool)
    T = len(done)
    m = np.zeros(T, dtype=int)
    if fam == "mine":
        ph = np.asarray(comp["phase"])
        m = np.where(ph >= 3, 3, np.clip(ph, 0, 2))
        m = np.where((ph == 3) & (np.asarray(comp["prog"]) >= 0.5), 4, m)
    elif fam == "kill":
        # hit = 1 − exp(−1.2·x)，x = 有效伤害 / 血量：x = 1/2 → 0.451，x = 1 → 0.699
        h = np.asarray(comp["hit"])
        m = np.select([h >= 0.699, h >= 0.451, h > 1e-9], [3, 2, 1], 0)
    elif fam == "craft":
        st, g, res = (np.asarray(comp[k]) for k in ("station", "grid", "res"))
        m = np.select([res > 0, g >= 0.999, g >= 0.5, g > 1e-9, st > 0], [4, 4, 3, 2, 1], 0)
        m = np.where(np.asarray(comp["wrong"]) > 0, MS_WRONG, m)
    elif fam == "smelt":
        st, inp, fuel, lit, arrow, res = (np.asarray(comp[k]) for k in ("station", "inp", "fuel", "lit", "arrow", "res"))
        loaded = (inp > 0) & ((fuel > 0) | (lit > 0))
        m = np.select([res > 0, loaded & (arrow >= 0.5), loaded, inp > 0, fuel > 0, st > 0], [6, 5, 4, 2, 3, 1], 0)
        m = np.where(np.asarray(comp["wrong"]) > 0, MS_WRONG, m)
    m = np.asarray(m, dtype=int)
    m[done] = MS_DONE
    return m


def debounce(m: np.ndarray) -> np.ndarray:
    """去掉只持续一个采样点的跳变（GUI 单帧误检、准星擦过目标）：m[k-1] == m[k+1] != m[k] 时取 m[k-1]。
    完成标记不动。"""
    m = np.asarray(m).copy()
    for k in range(1, len(m) - 1):
        if m[k - 1] == m[k + 1] != m[k] and m[k] != MS_DONE:
            m[k] = m[k - 1]
    return m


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
