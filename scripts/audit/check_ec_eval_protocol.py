#!/usr/bin/env python3
"""Build/check EC's pinned OpenHA compatibility manifest; stdlib and CPU only.

This prepares an evaluation schedule, not a runnable evaluation launcher. In
particular a task-name keyed result dictionary would lose ten official records.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPENHA = ROOT / "third_party/GROW/third_party/OpenHA"
COMMIT = "606efc69e945bd02c700e584136bcc105d22f122"
SEED_BASE = 1_200_000_019
INFERENCE_SEED_BASE = 2_000_000_019
EPISODES = 3
MANIFEST = ROOT / "configs/ec_openha_all_manifest.json"
META = ROOT / "configs/ec_openha_all_meta.json"
PROTOCOL = ROOT / "configs/ec_baseline_protocol.json"
SPAWN_HASHES = {
    "mine_block": "a6b6e330d4d3b0d48e5d575459608e28945adbd7",
    "kill_entity": "3990d8a5835f90a78f218114f2b13da38b6c0958",
    "smelt_item": "1579684adbc1d8e1996d15f2b5b05c68b976a159",
    "craft_item": "143e0bfdfd6963f2c990c29faacd6bf03c4cfa04",
    "interact_block": "44d6c2cdb9a3da9f3d159015a3ea812df7d96403",
}
TASK_HASHES = {
    "mine_block": "fcc09b0b73100b1cdc822bc4d0b14aa91d91dabf",
    "kill_entity": "e4c3abdf7e6158d42d269662181b7ab533dcb7ff",
    "smelt_item": "566ce746011589a3a2c268ca794d0f66024868a7",
    "craft_item": "8883a034732c79b70e02ab05d6ed233676888b9f",
    "task_manager": "b7f800ce124da80913178f440f77a6a92fbca7c8",
}
KNOWN_ISSUES = {
    "mine_block:wheat": "Known infeasible; removed from EC training, retained in official All.",
    "mine_block:sand_stone": "Previously flagged infeasible; retain official record and report separately.",
    "craft_item:oak_planks": "Previously flagged infeasible; retain official record and report separately.",
}


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_blob(path, expected):
    data = path.read_bytes()
    actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if actual != expected:
        raise ValueError(f"Pinned source mismatch: {path}: {actual} != {expected}")


def build():
    spawns = {}
    for family, expected in SPAWN_HASHES.items():
        path = OPENHA / f"openagents/assets/spawns/{family}.json"
        verify_blob(path, expected)
        spawns[family] = load(path)
    for family, expected in TASK_HASHES.items():
        verify_blob(OPENHA / f"openagents/envs/tasks/{family}.py", expected)
    train_path = ROOT / "configs/objective_probe_train_pool_tasks.json"
    train = set(load(train_path))
    assert len(train) == 506 and "mine_block:wheat" not in train
    splits = {
        name: set(load(ROOT / f"configs/{filename}"))
        for name, filename in {
            "clean_test": "clean_test_tasks.json",
            "clean_eval_trained": "clean_eval_trained_tasks.json",
            "clean_val": "clean_val_tasks.json",
        }.items()
    }
    entries = []
    occurrence = Counter()
    # Match task_manager.get_available_tasks insertion order, then remove interact.
    for source_family in ("mine_block", "kill_entity", "smelt_item", "craft_item"):
        for source_index, (task, source_config) in enumerate(spawns[source_family].items()):
            if source_family == "kill_entity" and "normal" not in source_config.get("label", []):
                continue
            dispatch = "craft_item" if task in spawns["craft_item"] else source_family
            actual_config = spawns[dispatch][task]
            assert len(actual_config["seeds"]) == 1, task
            category = {
                "mine_block": "mine", "kill_entity": "kill", "smelt_item": "smelt",
                "craft_item": "craft3x3" if actual_config.get("need_crafting_table") else "craft2x2",
            }[dispatch]
            i = len(entries)
            record_id = f"openha606efc6_{i:04d}"
            entry = {
                "record_id": record_id,
                "official_index_without_interact": i,
                "task_name": task,
                "source_family": source_family,
                "source_index": source_index,
                "source_spawn_file": f"openagents/assets/spawns/{source_family}.json",
                "source_spawn_git_blob": SPAWN_HASHES[source_family],
                "source_spawn_entry_sha256": digest(source_config),
                "duplicate_name_occurrence": occurrence[task],
                "actual_dispatch_family": dispatch,
                "actual_spawn_entry_sha256": digest(actual_config),
                "report_category": category,
                "report_group": "gui" if dispatch in ("craft_item", "smelt_item") else {"mine_block": "collection", "kill_entity": "combat"}[dispatch],
                "craft_smelt_name_collision": task in spawns["craft_item"] and task in spawns["smelt_item"],
                "world_seed": actual_config["seeds"][0]["seed"],
                "spawn_position": actual_config["seeds"][0]["position"],
                "seen_in_current_rl_pool": task in train,
                "existing_split_membership": [name for name, tasks in splits.items() if task in tasks],
                "known_issue": KNOWN_ISSUES.get(task),
                "episodes": [{"trial_id": f"{record_id}_r{r}", "repeat_index": r, "reset_seed": SEED_BASE + EPISODES * i + r, "inference_seed": INFERENCE_SEED_BASE + EPISODES * i + r} for r in range(EPISODES)],
            }
            entries.append(entry)
            occurrence[task] += 1
    counts = Counter(e["task_name"] for e in entries)
    trials = [trial for e in entries for trial in e["episodes"]]
    assert len(entries) == 798 and len(counts) == 788 and len(trials) == 2394
    assert Counter(counts.values()) == {1: 778, 2: 10}
    assert len({t["trial_id"] for t in trials}) == len({t["reset_seed"] for t in trials}) == 2394
    assert Counter(e["source_family"] for e in entries) == {"mine_block": 153, "kill_entity": 49, "smelt_item": 45, "craft_item": 551}
    assert Counter(e["actual_dispatch_family"] for e in entries) == {"mine_block": 153, "kill_entity": 49, "smelt_item": 35, "craft_item": 561}
    manifest = {
        "schema_version": 1,
        "protocol_name": "openha_all_606efc6_without_interact_798_compat",
        "repository": "https://github.com/CraftJarvis/OpenHA",
        "source_commit": COMMIT,
        "source_verification": "Pinned spawn and task source Git blob hashes verified against upstream commit; local repository HEAD need not match.",
        "spawn_git_blobs": SPAWN_HASHES,
        "task_git_blobs": TASK_HASHES,
        "episodes_per_record": EPISODES,
        "maximum_environment_steps": 600,
        "difficulty": "zero",
        "seed_policy": {
            "base": SEED_BASE,
            "formula": "base + 3 * official_index_without_interact + repeat_index",
            "inference_base": INFERENCE_SEED_BASE,
            "inference_formula": "inference_base + 3 * official_index_without_interact + repeat_index",
            "meaning": "Reset/configuration RNG seed; world seed and spawn are fixed by task.",
            "same_across_models": True,
            "pythonhashseed": "0",
            "requirements": [
                "Seed Python, NumPy and environment reset separately before each trial.",
                "Keep policy/inference RNG independent of environment RNG; set and log inference seed.",
                "Persist and compare actual initial task configs across models, including inventory, descriptions and summon parameters.",
                "Retries retain the same trial_id/reset_seed; log retries and do not silently increase seed.",
            ],
        },
        "duplicate_policy": "Preserve all 798 enumerator records and original craft-first dispatch; ten names have two records and six episodes each. Never aggregate by task_name before recording trials.",
        "split_policy": "Seen means membership in our 506-task EC RL pool; it makes no claim about public models' pretraining exposure.",
        "training_pool": {"path": str(train_path.relative_to(ROOT)), "sha256": sha256(train_path), "unique_tasks": len(train)},
        "entries_sha256": digest(entries),
        "entries": entries,
    }
    def subset_count(predicate):
        selected = [e for e in entries if predicate(e)]
        return {"records": len(selected), "unique_task_names": len({e["task_name"] for e in selected}), "scheduled_episodes": len(selected) * EPISODES}
    meta = {
        "source_commit": COMMIT,
        "records": len(entries),
        "unique_task_names": len(counts),
        "scheduled_episodes_per_model": len(trials),
        "four_public_baselines_scheduled_episodes": len(trials) * 4,
        "source_family_counts": dict(Counter(e["source_family"] for e in entries)),
        "actual_dispatch_counts": dict(Counter(e["actual_dispatch_family"] for e in entries)),
        "report_category_counts": dict(Counter(e["report_category"] for e in entries)),
        "report_group_counts": dict(Counter(e["report_group"] for e in entries)),
        "seen": subset_count(lambda e: e["seen_in_current_rl_pool"]),
        "unseen": subset_count(lambda e: not e["seen_in_current_rl_pool"]),
        "duplicate_names": {name: {"records": count, "episodes": count * EPISODES} for name, count in counts.items() if count > 1},
        "retained_known_issue_records": [e["record_id"] for e in entries if e["known_issue"]],
        "manifest_entries_sha256": digest(entries),
        "aggregation": {
            "primary": "Compatibility score: mean of 798 record-level success fractions, each using 3 episodes.",
            "diagnostic": "Also report the 788-name unweighted result, explicitly labeled secondary; do not replace compatibility score.",
            "confidence_intervals": "Paired bootstrap clustered by task_name; retain duplicate record weights within each cluster. Do not treat 2394 trials as independent tasks.",
            "pass_at_8": "Not estimable from 3 episodes; this suite supplies success rate/pass@1 and optional pass@3, not the clean 8-repeat experiment metric.",
        },
        "runtime_estimate": "2394/2200 = 1.0882 times one previous 275-task x 8-episode evaluation only if inference and rollout cost match. OpenHA/Jarvis/CrossAgent history and action rates differ; measure the 5x2 smoke before estimating full GPU hours.",
    }
    return manifest, meta


def check_models(protocol):
    results = []
    for model in protocol["baselines"]:
        path = ROOT / model["local_path"]
        index = load(path / "model.safetensors.index.json")
        shards = sorted(set(index["weight_map"].values()))
        assert len(shards) == 4, model["id"]
        tensor_names = set()
        for shard in shards:
            file = path / shard
            with file.open("rb") as handle:
                header_len = int.from_bytes(handle.read(8), "little")
                assert 0 < header_len < 100_000_000
                header = json.loads(handle.read(header_len))
            tensors = {key: value for key, value in header.items() if key != "__metadata__"}
            assert max(v["data_offsets"][1] for v in tensors.values()) + 8 + header_len == file.stat().st_size
            assert all(index["weight_map"].get(key) == shard for key in tensors)
            tensor_names.update(tensors)
        assert tensor_names == set(index["weight_map"])
        for name, expected in model["local_metadata_sha256"].items():
            assert sha256(path / name) == expected, (model["id"], name)
        results.append({"id": model["id"], "shards": len(shards), "tensors": len(tensor_names), "payload_hash_verified": False})
    return results


def check_protocol(manifest):
    protocol = load(PROTOCOL)
    assert protocol["manifest_entries_sha256"] == manifest["entries_sha256"]
    records = {entry["record_id"]: entry for entry in manifest["entries"]}
    smoke = protocol["smoke"]
    assert len(smoke["tasks"]) == 5 and smoke["total_episodes"] == 40
    assert len({entry["report_category"] for entry in smoke["tasks"]}) == 5
    trial_ids, reset_seeds, inference_seeds = [], [], []
    for entry in smoke["tasks"]:
        assert records[entry["record_id"]]["task_name"] == entry["task_name"]
        assert len(entry["episodes"]) == 2
        for episode in entry["episodes"]:
            trial_ids.append(episode["trial_id"])
            reset_seeds.append(episode["reset_seed"])
            inference_seeds.append(episode["inference_seed"])
    assert len(set(trial_ids)) == len(set(reset_seeds)) == len(set(inference_seeds)) == 10
    formal = [episode for entry in manifest["entries"] for episode in entry["episodes"]]
    assert set(reset_seeds).isdisjoint(ep["reset_seed"] for ep in formal)
    assert set(inference_seeds).isdisjoint(ep["inference_seed"] for ep in formal)
    for model in protocol["baselines"]:
        for source in model["sources"]:
            assert sha256(ROOT / source["local_path"]) == source["sha256"], source["local_path"]
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the two deterministic manifest files.")
    parser.add_argument("--check-models", action="store_true", help="Read model metadata and safetensors headers only (no CUDA, no weight loading).")
    args = parser.parse_args()
    manifest, meta = build()
    if args.write:
        for path, data in ((MANIFEST, manifest), (META, meta)):
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    else:
        assert load(MANIFEST) == manifest, "Manifest differs from pinned deterministic build."
        assert load(META) == meta, "Meta differs from pinned deterministic build."
    result = {"status": "pass", "records": meta["records"], "unique_task_names": meta["unique_task_names"], "scheduled_episodes": meta["scheduled_episodes_per_model"], "seen": meta["seen"], "unseen": meta["unseen"], "entries_sha256": manifest["entries_sha256"]}
    # --write only generates the manifest; protocol hashes must be deliberately updated.
    if not args.write:
        protocol = check_protocol(manifest)
        result["baseline_source_checks"] = "pass"
        result["gpu_smoke_status"] = protocol["smoke"]["status"]
    if args.check_models:
        result["model_header_checks"] = check_models(load(PROTOCOL))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
