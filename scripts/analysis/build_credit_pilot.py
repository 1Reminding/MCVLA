#!/usr/bin/env python3
"""Build a deterministic, static-only credit pilot from the existing clean pool.

No policy outcomes, trajectories, environment, GPUs, or third-party Python packages
are read. The old validation and fixed test lists are always excluded.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "third_party/GROW/third_party/OpenHA/openagents/assets"
SEED = 20261129
TRAIN_QUOTAS = {"mine": 24, "kill": 18, "craft2x2": 22, "craft3x3": 22, "smelt": 10}
DEV_ANCHORS = {
    "mine": ["dirt", "crying_obsidian", "spruce_log", "cobweb", "kelp",
             "stone_pressure_plate"],
    "kill": ["bee", "dolphin", "parrot", "rabbit", "stray", "zombie_villager"],
    "craft2x2": ["torch", "tnt_minecart", "bone_meal", "iron_trapdoor"],
    "craft3x3": ["golden_pickaxe", "cauldron", "detector_rail", "black_concrete_powder"],
    "smelt": ["brown_glazed_terracotta", "cooked_rabbit", "quartz",
              "smooth_red_sandstone"],
}
TARGET_NAME_REVIEW = {
    "sand_slab": "Suspected noncanonical target ID; do not silently rewrite to sandstone_slab.",
    "cracked_stone_bricks_stairs": "Target ID and block existence require actual version registry verification.",
    "mossy_stone_bricks_stairs": "Suspected pluralization mismatch; verify against the actual block registry.",
}
PASSIVE = set("bat cat chicken cod cow donkey dolphin fox horse mooshroom ocelot "
              "parrot pig rabbit salmon sheep skeleton_horse squid tropical_fish "
              "turtle villager".split())
CONDITIONAL = set("bee enderman iron_golem llama polar_bear pufferfish wolf".split())
RANGED = set("skeleton stray pillager ghast witch guardian evoker wither".split())
AIRBORNE = set("bat bee ghast parrot phantom vex wither".split())
COLORS = ("light_blue light_gray white orange magenta yellow lime pink gray cyan "
          "purple blue brown green red black").split()
WOODS = "dark_oak acacia birch jungle oak spruce crimson warped".split()


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bare(name):
    return name.removeprefix("minecraft:")


def quantity_min(value, stack_size):
    if isinstance(value, int):
        return value
    candidates = set(range(1, stack_size + 1))
    if value == "random":
        return 1
    for condition in value.split(","):
        match = re.fullmatch(r"\s*([<>]=?|==)\s*(\d+)\s*", condition)
        if not match:
            raise ValueError("Unsupported quantity: " + repr(value))
        operator, text = match.groups()
        n = int(text)
        predicates = {"<": lambda x: x < n, "<=": lambda x: x <= n,
                      ">": lambda x: x > n, ">=": lambda x: x >= n,
                      "==": lambda x: x == n}
        candidates = {x for x in candidates if predicates[operator](x)}
    # The callback also falls back to 1 for an empty intersection.
    return min(candidates) if candidates else 1


def template_name(name):
    # Soft de-duplication only; this does not assert equivalent task difficulty.
    for word in COLORS + WOODS:
        name = re.sub(r"(^|_)" + word + r"(?=_|$)", r"\1VARIANT", name)
    return name


def material_family(name):
    if "ore" in name or "obsidian" in name or name in {"gold_block", "iron_block"}:
        return "ore_or_hard_mineral"
    if any(x in name for x in ("log", "wood", "door", "fence", "crafting_table",
                              "bee_nest", "stem", "hyphae")):
        return "wood_or_wooden_structure"
    if any(x in name for x in ("leaves", "flower", "tulip", "orchid", "allium",
                              "bluet", "fern", "grass", "bush", "wheat", "carrot",
                              "cocoa", "kelp", "cane", "lilac", "poppy", "oxeye",
                              "sea_pickle", "lily", "bamboo", "vine")):
        return "plant_or_crop"
    if any(x in name for x in ("dirt", "clay", "sand", "snow", "farmland")):
        return "soil_sand_snow"
    if any(x in name for x in ("glass", "wool", "carpet", "bed", "cobweb")):
        return "fragile_or_fiber"
    return "stone_or_constructed"


def make_recipe_auditor(tags, items):
    recipes = defaultdict(list)
    recipe_paths = sorted((ASSETS / "recipes").glob("*.json"))
    for path in recipe_paths:
        recipe = read(path)
        result = recipe.get("result")
        if isinstance(result, dict):
            result = result.get("item")
        if isinstance(result, str):
            recipes[bare(result)].append((path, recipe))

    def options(spec, unresolved):
        if isinstance(spec, list):
            return set().union(*(options(s, unresolved) for s in spec))
        if "item" in spec:
            return {bare(spec["item"])}
        if "tag" in spec:
            key = spec["tag"]
            if key not in tags:
                unresolved.add(key)
                return set()
            return {bare(x) for x in tags[key]}
        raise ValueError("Unsupported ingredient: " + repr(spec))

    def available(specs, inventory):
        # Exact multiset matching: repeated recipe units consume distinct stock.
        ordered = sorted(specs, key=lambda xs: (len(xs), sorted(xs)))
        stock = dict(inventory)

        def assign(index):
            if index == len(ordered):
                return True
            for item in sorted(ordered[index]):
                if stock.get(item, 0) > 0:
                    stock[item] -= 1
                    if assign(index + 1):
                        return True
                    stock[item] += 1
            return False
        return assign(0)

    def audit(config, family):
        inventory = Counter()
        unresolved_inventory = []
        for entry in config["init_inventory"]:
            name = bare(entry["type"])
            if name not in items:
                unresolved_inventory.append(name)
                continue
            inventory[name] += quantity_min(entry["quantity"], items[name]["stackSize"])
        compatible, rejected = [], []
        unresolved_all = set()
        for path, recipe in recipes[bare(config["goal"])]:
            kind = bare(recipe["type"])
            if family == "smelt" and kind != "smelting":
                continue
            if family != "smelt" and kind not in {"crafting_shaped", "crafting_shapeless"}:
                continue
            height = width = 0
            if kind == "crafting_shaped":
                pattern = recipe["pattern"]
                height, width = len(pattern), max(map(len, pattern))
                specs = [recipe["key"][char] for row in pattern for char in row if char != " "]
            elif kind == "crafting_shapeless":
                specs = recipe["ingredients"]
            else:
                specs = [recipe["ingredient"]]
            unresolved = set()
            units = [options(spec, unresolved) for spec in specs]
            fits = family != "craft2x2" or (height <= 2 and width <= 2 and len(units) <= 4)
            stock_matches = not unresolved_inventory and available(units, inventory)
            record = {
                "path": str(path.relative_to(ROOT)), "kind": kind,
                "ingredient_units": len(units), "height": height, "width": width,
                "ingredient_option_sets": [sorted(unit) for unit in units],
                "uses_material_tag": any("tag" in json.dumps(spec) for spec in specs),
                "unresolved_tags": sorted(unresolved), "fits_configured_grid": fits,
                "minimum_stock_matches": stock_matches,
            }
            if "cookingtime" in recipe:
                record["cooking_ticks"] = recipe["cookingtime"]
            (compatible if fits and stock_matches and not unresolved else rejected).append(record)
            unresolved_all.update(unresolved)
        status = "direct_recipe_verified" if compatible else (
            "unresolved_material_tag" if unresolved_all else "minimum_inventory_no_direct_recipe")
        if unresolved_inventory:
            status = "unresolved_inventory_item"
        return {
            "status": status, "minimum_inventory": dict(sorted(inventory.items())),
            "unresolved_inventory_items": unresolved_inventory,
            "unresolved_tags": sorted(unresolved_all),
            "compatible_recipes": compatible, "rejected_recipes": rejected,
            "scope": "One direct recipe from minimum initial stock; no runtime reachability proof.",
        }
    return audit, recipe_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "configs/credit_pilot_v1")
    args = parser.parse_args()
    paths = {name: ROOT / "configs" / file for name, file in {
        "pool": "clean_train_pool_tasks.json", "test": "clean_test_tasks.json",
        "old_val": "clean_val_tasks.json", "atlas": "atlas_meta.json"}.items()}
    paths.update({name: ASSETS / "spawns" / (name + ".json") for name in
                  ("mine_block", "kill_entity", "craft_item", "smelt_item")})
    paths["tags"] = ASSETS / "tag_items.json"
    paths["items"] = ASSETS / "mc_constants.1.16.json"
    data = {name: read(path) for name, path in paths.items()}
    source_hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths.values()}
    pool, locked_test, locked_val = data["pool"], data["test"], data["old_val"]
    candidates = sorted(set(pool) - set(locked_test) - set(locked_val))
    items = {x["type"]: x for x in data["items"]["items"]}
    audit, recipe_paths = make_recipe_auditor(data["tags"], items)
    recipe_hash = hashlib.sha256()
    for path in recipe_paths:
        recipe_hash.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    records = {}
    for task in candidates:
        prefix, name = task.split(":", 1)
        if prefix == "mine_block":
            source, family = "mine_block", "mine"
        elif prefix == "kill_entity":
            source, family = "kill_entity", "kill"
        elif task in data["craft_item"]:
            source = "craft_item"
            family = "craft3x3" if data[source][task]["need_crafting_table"] else "craft2x2"
        elif task in data["smelt_item"]:
            source, family = "smelt_item", "smelt"
        else:
            raise ValueError("Unknown candidate: " + task)
        assert data["atlas"]["category"][task] == family, task
        config = data[source][task]
        labels = {"family/" + family}
        record = {"task": task, "family": family, "source": source,
                  "template": family + ":" + template_name(name), "spawn_config": config,
                  "static_status": "runtime_not_verified"}
        if family == "mine":
            labels.update({"control/search_aim_break", "material/" + material_family(name)})
            # Difficulty zero removes empty strings but retains the literal air option.
            zero_tools = sorted(set(config["tool"]) - {""})
            record["zero_difficulty_tool_options"] = zero_tools
            for tool in zero_tools or ["air"]:
                labels.add("available_tool/" + ("hand" if tool == "air" else tool.rsplit("_", 1)[-1]))
                if "_" in tool:
                    labels.add("tool_material/" + tool.split("_", 1)[0])
            if name in TARGET_NAME_REVIEW:
                record["static_status"] = "target_name_review_required"
                record["review_reason"] = TARGET_NAME_REVIEW[name]
            physical = {k: items.get(name, {}).get(k) for k in
                        ("hardness", "woodenMaterial", "glassyMaterial", "blocksMovement")}
            record["block_constants"] = physical
            hardness = physical["hardness"]
            labels.add("hardness/" + ("unknown" if hardness is None else
                       "instant" if hardness <= 0 else "soft" if hardness < 1 else
                       "ordinary" if hardness <= 5 else "very_hard"))
            if name in {"kelp", "sea_pickle"}:
                labels.add("target/water_associated_block")
            if any(x in name for x in ("door", "bed", "tall_grass", "lilac")):
                labels.add("geometry/multipart_or_tall")
            if any(x in name for x in ("torch", "rail", "pane", "pressure_plate", "carpet")):
                labels.add("geometry/thin_or_attached")
        elif family == "kill":
            labels.update({"control/target_tracking", "control/attack_timing", "weapon/melee_only"})
            labels.add("target/" + ("passive" if name in PASSIVE else
                       "conditional_or_defensive" if name in CONDITIONAL else "hostile"))
            labels.add("threat/" + ("ranged_or_area" if name in RANGED else "contact_or_none"))
            if name in AIRBORNE:
                labels.add("target/airborne")
            if "water" in config.get("label", []):
                labels.add("spawn/water_label")
            if name == "wither":
                labels.add("target/boss")
            if config.get("commands"):
                labels.add("spawn/commands")
        else:
            record["recipe_audit"] = result = audit(config, family)
            record["static_status"] = result["status"]
            labels.add("control/output_collection")
            for recipe in result["compatible_recipes"]:
                labels.add("recipe/" + recipe["kind"])
                count = recipe["ingredient_units"]
                labels.add("ingredient_units/" + ("1" if count == 1 else "2_to_4" if count <= 4 else "5_to_9"))
                if recipe["uses_material_tag"]:
                    labels.add("recipe/tag_substitution")
            if len(result["compatible_recipes"]) > 1:
                labels.add("recipe/multiple_compatible")
            if family == "smelt":
                labels.update({"control/thermal_wait", "fuel/coal_in_official_config"})
                inputs = set(result["minimum_inventory"]) - {"coal"}
                record["smelt_inputs"] = sorted(inputs)
                kind = "food" if items.get(name, {}).get("useAction") == "EAT" else (
                    "decorative_terracotta" if "glazed_terracotta" in name else
                    "wood" if name == "charcoal" else "plant_or_fruit" if
                    name == "popped_chorus_fruit" else "mineral_or_block")
                labels.add("smelt_input/" + kind)
            else:
                labels.add("control/recipe_book_or_manual")
                labels.add("workspace/" + ("table_config" if family == "craft3x3" else "2x2_capable_config"))
        record["tags"] = sorted(labels)
        records[task] = record

    quarantined = {t for t, r in records.items() if r["static_status"] not in
                   {"runtime_not_verified", "direct_recipe_verified"}}
    dev = []
    for family, names in DEV_ANCHORS.items():
        prefix = {"mine": "mine_block", "kill": "kill_entity"}.get(family, "craft_item")
        for name in names:
            task = prefix + ":" + name
            assert task in records and task not in quarantined, task
            assert records[task]["family"] == family, task
            dev.append(task)
    assert len(dev) == len(set(dev)) == 24
    rng = random.Random(SEED)
    tie = {task: rng.random() for task in candidates}
    train = []
    for family, quota in TRAIN_QUOTAS.items():
        eligible = [t for t in candidates if records[t]["family"] == family
                    and t not in set(dev) | quarantined]
        frequencies = Counter(tag for t in eligible for tag in records[t]["tags"])
        covered, templates = Counter(), Counter()
        for _ in range(quota):
            def score(task):
                coverage = sum((1 + 1 / frequencies[tag]) / (1 + covered[tag]) ** 2
                               for tag in records[task]["tags"])
                return (coverage - 1.5 * templates[records[task]["template"]], tie[task], task)
            chosen = max(eligible, key=score)
            eligible.remove(chosen)
            train.append(chosen)
            covered.update(records[chosen]["tags"])
            templates[records[chosen]["template"]] += 1
    train, dev = sorted(train), sorted(dev)
    assert len(train) == len(set(train)) == 96
    assert not (set(train) & set(dev))
    assert not ((set(train) | set(dev)) & (set(locked_test) | set(locked_val)))
    assert not ((set(train) | set(dev)) & quarantined)
    for task, record in records.items():
        record["split"] = ("train" if task in train else "dev" if task in dev else
                           "static_review" if task in quarantined else "unused_candidate")
    def family_counts(tasks):
        return dict(sorted(Counter(records[t]["family"] for t in tasks).items()))
    def coverage(tasks):
        return dict(sorted(Counter(tag for t in tasks for tag in records[t]["tags"]).items()))
    eligible = sorted(set(candidates) - quarantined)
    coverage_eligible, coverage_train, coverage_dev = map(coverage, (eligible, train, dev))
    review = [{"task": t, "status": records[t]["static_status"],
               "recipe_audit": records[t].get("recipe_audit"),
               "reason": records[t].get("review_reason")} for t in sorted(quarantined)]
    runtime_review = [{"task": t, "split": r["split"],
                       "issue": "Target absent from item constants; item table is not a complete block registry.",
                       "quarantined": t in quarantined}
                      for t, r in records.items() if r.get("block_constants", {}).get("hardness", 0) is None]
    report = {
        "schema_version": 1, "seed": SEED,
        "source_sha256": source_hashes, "recipes_sha256": recipe_hash.hexdigest(),
        "script_sha256": digest(Path(__file__)),
        "counts": {"source_pool_entries": len(pool), "source_pool_unique": len(set(pool)),
                   "candidate_unique_after_locked_exclusion": len(candidates),
                   "static_review": len(quarantined), "train": len(train), "dev": len(dev),
                   "locked_test": len(locked_test), "locked_old_val": len(locked_val)},
        "family_counts": {"candidate": family_counts(candidates), "eligible": family_counts(eligible),
                          "train": family_counts(train), "dev": family_counts(dev)},
        "multi_label_coverage": {"eligible": coverage_eligible, "train": coverage_train,
                                "dev": coverage_dev},
        "eligible_tags_absent_from_train": sorted(set(coverage_eligible) - set(coverage_train)),
        "eligible_tags_absent_from_dev": sorted(set(coverage_eligible) - set(coverage_dev)),
        "template_counts": {"train_unique": len({records[t]["template"] for t in train}),
                            "dev_unique": len({records[t]["template"] for t in dev}),
                            "train_repeats": dict(sorted((k, v) for k, v in Counter(
                                records[t]["template"] for t in train).items() if v > 1))},
        "static_review_tasks": sorted(quarantined),
        "selection_rules": [
            "Read only task/spawn/recipe/item/tag metadata; never policy performance or trajectories.",
            "Deduplicate the weighted pool; exclude all fixed-test and old-validation task IDs.",
            "Reserve explicit semantic dev anchors, then fill family quotas using seeded diminishing tag coverage.",
            "Soft-penalize color and wood template repeats; do not equate their difficulty.",
            "Require one exact, quantity-aware, configured-grid-compatible direct recipe from minimum initial inventory.",
            "Unresolved tags, unmatched direct recipes, and three explicitly listed suspected target IDs remain visible in static_review_cases.",
            "Missing item constants alone do not exclude a block: crops, wall torches and potted blocks may be legitimate.",
            "Training samples should be uniform over the selected 96 unique task IDs, not old pool multiplicity.",
        ],
        "scope_and_limits": [
            "Static direct-recipe feasibility is not runtime success or full reachability.",
            "Mine material/geometry and combat behavior tags are explicit semantic mappings; not instrumented episode facts.",
            "Available tools are zero-difficulty spawn options (empty string removed, air means hand), not proof of selecting a correct tool or obtaining a drop.",
            "Mine success is target mine_block event; kill success is target kill event; pickup is not their success criterion.",
            "All selected official smelting tasks initialize coal; no alternative-fuel competence can be claimed.",
            "Combat ranged_or_area means an enemy threat; the configured player weapons are melee.",
            "Recipe alternatives are legal ingredient sets; current initial stock supplies only configured concrete resources.",
            "Recipe book/manual control and 2x2/3x3 are capabilities, not evidence both routes are exercised.",
            "Craft and smelt tasks initialize inputs, so these are not end-to-end survival or long resource acquisition chains.",
            "No true GUI grid/cursor/furnace-slot state or same-state restore API is established by this manifest.",
            "Task-ID isolation is enforced; official model pretraining exposure is unknown and old project checkpoints may have seen new dev IDs.",
            "Fixed test and old validation are copied for identity locking only; their scores must not guide training selection.",
            "The label set is overlapping, not a partition; rare boss and thermal tasks may have train-only coverage.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = {"train_tasks.json": train, "dev_tasks.json": dev,
              "locked_test_tasks.json": locked_test, "locked_old_val_tasks.json": locked_val,
              "task_manifest.json": list(records.values()), "static_review_cases.json": review,
              "runtime_review_cases.json": runtime_review,
              "selection_report.json": report}
    for filename, value in output.items():
        (args.output_dir / filename).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                                         sort_keys=True) + "\n")
    assert all(digest(paths[name]) == source_hashes[str(paths[name].relative_to(ROOT))]
               for name in paths)
    print(json.dumps({"output_dir": str(args.output_dir), "counts": report["counts"],
                      "family_counts": report["family_counts"],
                      "missing_train_tags": report["eligible_tags_absent_from_train"],
                      "static_review": [(x["task"], x["status"]) for x in review]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
