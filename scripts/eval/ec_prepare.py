"""Compile the locked OpenHA All/smoke suite into a CPU-only worker plan.

Example: python scripts/eval/ec_prepare.py --suite full --out /path/to/plan.json
This command never imports a model, starts an environment, or launches workers.
The output explicitly records the remaining runtime acceptance requirements.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from ec_adapters import adapter_spec

ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def compile_plan(manifest, protocol, suite="full", model_ids=None):
    require(digest(manifest["entries"]) == manifest["entries_sha256"] ==
            protocol["manifest_entries_sha256"], "Manifest content/hash mismatch")
    entries = {entry["record_id"]: entry for entry in manifest["entries"]}
    require(len(entries) == len(manifest["entries"]) == 798, "Official record identity changed")
    require(len({e["task_name"] for e in entries.values()}) == 788, "Official task names changed")
    models = {model["id"]: model for model in protocol["baselines"]}
    selected = list(models) if model_ids is None else model_ids
    require(selected and len(set(selected)) == len(selected) and set(selected) <= set(models),
            "Model IDs must be unique audited public baselines")
    for model_id in selected:
        for source in models[model_id]["sources"]:
            actual = hashlib.sha256((ROOT / source["local_path"]).read_bytes()).hexdigest()
            require(actual == source["sha256"], f"Official source changed: {source['local_path']}")
    catalog = {f"{name}/{group}": adapter_spec(models[name], group)
               for name in selected for group in ("collection", "combat", "gui")}
    input_entries = manifest["entries"] if suite == "full" else protocol["smoke"]["tasks"]
    rows = []
    for name in selected:
        for requested in input_entries:
            entry = entries[requested["record_id"]]
            require(requested["task_name"] == entry["task_name"], "Smoke record/task mismatch")
            for repeat, episode in enumerate(requested["episodes"]):
                rows.append({
                    "result_key": f"{name}/{episode['trial_id']}", "model_id": name,
                    "adapter_id": f"{name}/{entry['report_group']}",
                    "record_id": entry["record_id"], "trial_id": episode["trial_id"],
                    "repeat_index": episode.get("repeat_index", repeat),
                    "task_name": entry["task_name"], "report_group": entry["report_group"],
                    "report_category": entry["report_category"],
                    "seen_in_current_rl_pool": entry["seen_in_current_rl_pool"],
                    "actual_dispatch_family": entry["actual_dispatch_family"],
                    "actual_spawn_entry_sha256": entry["actual_spawn_entry_sha256"],
                    "world_seed": entry["world_seed"], "spawn_position": entry["spawn_position"],
                    "reset_seed": episode["reset_seed"], "inference_seed": episode["inference_seed"],
                    "maximum_environment_steps": manifest["maximum_environment_steps"],
                    "difficulty": manifest["difficulty"], "known_issue": entry["known_issue"],
                })
    expected = 2394 if suite == "full" else 10
    require(len(rows) == expected * len(selected), "Wrong trial count")
    require(len({r["result_key"] for r in rows}) == len(rows), "Trial result keys collide")
    signatures = []
    for name in selected:
        own = [r for r in rows if r["model_id"] == name]
        require(len({r["reset_seed"] for r in own}) == expected, "Reset seeds collide")
        signatures.append([(r["trial_id"], r["reset_seed"], r["inference_seed"]) for r in own])
    require(all(signature == signatures[0] for signature in signatures), "Models are not paired")
    return {
        "schema_version": 1, "status": "CPU plan accepted; runtime adapters and GPU smoke pending",
        "runtime_ready": False, "suite": suite, "manifest_entries_sha256": manifest["entries_sha256"],
        "protocol_sha256": digest(protocol), "plan_rows_sha256": digest(rows),
        "models": selected, "episodes_per_model": expected, "scheduled_episodes": len(rows),
        "records_per_model": len(input_entries), "same_reset_and_inference_seeds": True,
        "groups_per_model": dict(Counter(r["report_group"] for r in rows if r["model_id"] == selected[0])),
        "adapters": catalog,
        "worker_contract": {
            "isolation": "A process owns exactly one official adapter namespace. GROW and original JarvisVLA "
                         "must not share jarvisvla imports. Build/reset environment before policy RNG use.",
            "environment": "Load official craft-first task config at reset_seed; check actual spawn-entry hash; "
                           "persist full effective initial config and its hash. Model-side instruction choice "
                           "and sampling must not consume the environment RNG stream.",
            "inference_seed": "Pass the recorded seed to the actual sampling backend and record every request seed; "
                              "agree a deterministic per-request schedule before GPU smoke.",
            "step_budget": "600 actual environment action steps, identical warm-up semantics across models; "
                           "log warm-up and action steps separately. No post-success rendering steps in metric.",
            "retries": "Keep trial_id and both seeds on infrastructure retries. Log every attempt; one final "
                       "completed result per trial. Incomplete trials prevent full-score reporting.",
            "required_result_fields": ["result_key", "model_id", "record_id", "trial_id", "repeat_index",
                                       "reset_seed", "inference_seed", "effective_initial_config_sha256",
                                       "attempt", "status", "success", "environment_action_steps",
                                       "warmup_steps", "inference_calls", "wall_seconds", "prompt_audit_path"],
            "aggregation": "Full suite: mean of 798 record-level means, each with 3 repeats. Cluster paired "
                           "bootstrap by task_name while retaining record weights. Report collection/gui/combat "
                           "and EC-pool seen/unseen. Three repeats cannot estimate pass@8.",
        },
        "trials": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/ec_openha_all_manifest.json")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/ec_baseline_protocol.json")
    parser.add_argument("--suite", choices=("full", "smoke"), default="full")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compile_plan(read(args.manifest), read(args.protocol), args.suite, args.models)
    result["disk_free_GiB"] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"adapters", "trials", "worker_contract"}}, indent=2))


if __name__ == "__main__":
    main()
