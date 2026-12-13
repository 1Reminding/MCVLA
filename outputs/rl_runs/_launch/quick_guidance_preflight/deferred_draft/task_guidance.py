"""Conditional instruction candidates for training/diagnostics only.

The policy decides which condition applies from its normal observation. This is
not a state detector, an action override, or a learned router. Standard no-hint
evaluation never calls these instructions into the policy prompt.
"""
from __future__ import annotations

import re


def conditional_hint(task_name: str, legacy_hint: str = "") -> str:
    target = task_name.split(":", 1)[-1].replace("_", " ")
    if task_name.startswith("mine_block:"):
        return (
            f"Hint: Find {target} before trying to break it. If it is not visible, "
            "turn to search and move to obtain a clear view. Equip a suitable supplied tool if available. "
            f"When {target} is visible, move within reach and center the crosshair on that block. "
            "Keep the crosshair on the same block and hold attack across consecutive actions until it breaks. "
            "If the aim slips or the target is obscured, reacquire it before continuing."
        )
    if task_name.startswith("kill_entity:"):
        return (
            f"Hint: Locate and keep track of the {target}. If it is out of view, turn and search "
            "before attacking. Equip a supplied weapon if available. With a melee weapon, face the target "
            "and move within reach before attacking; follow and re-aim if it moves away. "
            "With a ranged weapon, aim at the target before firing. "
            "If the target leaves your view, find it again instead of repeatedly attacking empty space."
        )
    if not legacy_hint:
        return ""
    if "furnace" in legacy_hint.lower():
        match = re.search(r"Put (.*?) in the top slot and (.*?) in the bottom fuel slot", legacy_hint)
        if match is None:
            raise ValueError("Cannot recover the existing smelting ingredients")
        item, fuel = match.groups()
        return (
            f"Hint: Inspect the furnace screen. If {target} is in the output slot, shift-click it "
            "to take it before rearranging anything. If the furnace screen is closed, reopen the furnace. "
            f"If input is missing, put {item} in the top slot; if fuel is missing, put {fuel} in the bottom slot. "
            "Once the furnace is processing, leave its input and fuel in place and wait. "
            f"When {target} appears, take it from the output slot."
        )
    if not task_name.startswith("craft_item:"):
        return ""
    recipe = ""
    if " Recipe for " in legacy_hint:
        recipe = "Recipe for " + legacy_hint.split(" Recipe for ", 1)[1].split(" You can open", 1)[0]
    station = (
        "Use a crafting table for this recipe. If its interface is already open, keep using it."
        if "crafting table is already open" in legacy_hint
        else "This recipe fits the inventory 2x2 grid. If no crafting grid is open, press E."
    )
    return (
        f"Hint: First inspect the current screen. If {target} is already in the crafting output slot, "
        f"shift-click it to take it before changing ingredients. {station} {recipe} "
        f"Use the matching {target} recipe-book entry if available, or place the required ingredients. "
        "If the grid contains conflicting ingredients, correct them before retrying. "
        "After the output appears, take it instead of closing the interface."
    )
