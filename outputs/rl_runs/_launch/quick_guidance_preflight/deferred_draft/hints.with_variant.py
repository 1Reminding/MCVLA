"""训练时的特权提示（只在训练 / 诊断时用；标准评测不带提示）。

由 OpenHA 的任务配置（初始背包、是否自动打开工作台 / 熔炉）和配方文件自动生成，不需要人工标注：
  合成（需要工作台）：环境开局已打开工作台 → 不要关；配方摆法；用配方书点目标配方；成品出现后 shift 点击取走
  合成（不需要工作台）：按 E 打开背包，用 2x2 合成格；配方；取走成品
  熔炼：环境开局已打开熔炉 → 不要关；原料放上格、燃料放下格；等箭头满；取走成品
对应任务图谱里看到的失败方式：选错配方、摆满不取、关掉工作台 / 熔炉去开背包（docs/task_atlas_20261122.md）。
挖掘 / 击杀的提示需要逐步的方位信息，暂不做。
"""
from __future__ import annotations

import os
from collections import Counter

ROW_NAMES = {1: ["row"], 2: ["top row", "bottom row"], 3: ["top row", "middle row", "bottom row"]}


def _pretty(name: str) -> str:
    return name.split(":")[-1].replace("_", " ")


def _resolve(spec, inv_types: list[str]) -> str:
    """配方里的一格 → 背包里实际有的物品名（tag 按名字后缀匹配背包物品，匹配不到就写 any <tag>）。"""
    if isinstance(spec, list):
        for s in spec:
            r = _resolve(s, inv_types)
            if not r.startswith("any "):
                return r
        return _resolve(spec[0], inv_types) if spec else "item"
    if isinstance(spec, dict) and "item" in spec:
        return _pretty(spec["item"])
    if isinstance(spec, dict) and "tag" in spec:
        stem = spec["tag"].split(":")[-1]
        for t in inv_types:
            if t == stem or t.endswith("_" + stem) or t.endswith("_" + stem.rstrip("s")) or stem.rstrip("s") in t:
                return _pretty(t)
        return "any " + _pretty(stem)
    return "item"


def _recipe_text(rec, inv_types: list[str]) -> str:
    if rec.kind == "shaped":
        grid = {(r, c): _resolve(s, inv_types) for r, c, s in rec.cells}
        rows = []
        for r in range(rec.h):
            cells = [grid.get((r, c), "empty") for c in range(rec.w)]
            rows.append(f"{ROW_NAMES.get(rec.h, ['row'] * rec.h)[r]}: " + ", ".join(cells))
        return "; ".join(rows)
    if rec.kind == "shapeless":
        cnt = Counter(_resolve(s, inv_types) for s in rec.ingredients)
        return "any arrangement of " + ", ".join(f"{n} {k}" for k, n in cnt.items())
    return ""


def ingredients_available(task_name: str) -> bool | None:
    """初始背包是否覆盖配方原料（OpenHA 有些任务配置与配方不符，例如合成橡木板却只给橡木板）。None = 不适用。"""
    from openagents.envs.tasks.craft_item import craft_item_spawn_dict as C
    from openagents.envs.tasks.smelt_item import smelt_item_spawn_dict as S

    from mcvla.credit import phi as P

    target = task_name.split(":", 1)[-1]
    cfg = C.get(task_name) or S.get(task_name)
    if cfg is None:
        return None
    inv = [x["type"] for x in cfg.get("init_inventory", [])]
    kinds = ("shaped", "shapeless") if task_name in C else ("smelting",)
    recs = [r for r in P.load_recipes(os.environ["OPENHA_ROOT"], target) if r.kind in kinds]
    if not recs:
        return False
    for r in recs:
        specs = [s for _, _, s in r.cells] if r.kind == "shaped" else r.ingredients
        names = {_resolve(s, inv) for s in specs}
        if all(n.replace(" ", "_") in inv for n in names):
            return True
    return False


def _legacy_task_hint(task_name: str) -> str:
    """返回一句英文提示；不认识的任务（挖掘、击杀等）返回空字符串。"""
    from openagents.envs.tasks.craft_item import craft_item_spawn_dict as C
    from openagents.envs.tasks.smelt_item import smelt_item_spawn_dict as S

    from mcvla.credit import phi as P

    target = task_name.split(":", 1)[-1]
    item = _pretty(target)
    root = os.environ["OPENHA_ROOT"]
    if task_name in C:  # 任务生成器优先匹配合成配置（与 sample_tasks.py 一致）
        cfg = C[task_name]
        inv = [x["type"] for x in cfg.get("init_inventory", [])]
        recs = [r for r in P.load_recipes(root, target) if r.kind in ("shaped", "shapeless")]
        if cfg.get("need_crafting_table"):
            recs = sorted(recs, key=lambda r: 0 if r.kind == "shaped" else 1)
            head = "The crafting table is already open; do not close it."
        else:
            recs = [r for r in recs if r.kind == "shapeless" and len(r.ingredients) <= 4 or
                    r.kind == "shaped" and r.h <= 2 and r.w <= 2] or recs
            head = "Press E to open your inventory and use its 2x2 crafting grid; no crafting table is needed."
        recipe = f" Recipe for {item}: {_recipe_text(recs[0], inv)}." if recs else ""
        return (f"Hint: {head}{recipe} You can open the recipe book (green book left of the grid) and click the "
                f"{item} recipe to fill the grid. When {item} appears in the result slot on the right, "
                f"shift-click it to take it.")
    if task_name in S:
        cfg = S[task_name]
        inv = [x["type"] for x in cfg.get("init_inventory", [])]
        recs = [r for r in P.load_recipes(root, target) if r.kind == "smelting"]
        inp = _resolve(recs[0].ingredients[0], inv) if recs else "the input item"
        fuels = [t for t in inv if t in ("coal", "charcoal") or t.endswith(("_planks", "_log"))]
        fuel = _pretty(fuels[0]) if fuels else "coal"
        return (f"Hint: The furnace is already open; do not close it and do not open your inventory. Put {inp} in "
                f"the top slot and {fuel} in the bottom fuel slot, wait until the arrow is full, then shift-click "
                f"the {item} in the output slot to take it.")
    return ""


def task_hint(task_name: str) -> str:
    """Legacy by default; opt-in conditional instructions for short diagnostics."""
    variant = os.environ.get("MCVLA_HINT_VARIANT", "legacy") or "legacy"
    if variant not in ("legacy", "conditional_v1"):
        raise ValueError(f"Unknown MCVLA_HINT_VARIANT: {variant}")
    legacy = _legacy_task_hint(task_name)
    if variant == "legacy":
        return legacy
    from mcvla.rl.task_guidance import conditional_hint

    return conditional_hint(task_name, legacy)
