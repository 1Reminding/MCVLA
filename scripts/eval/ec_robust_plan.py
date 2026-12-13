"""Pre-register a paired OpenHA difficulty study without editing the zero suite."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

import ec_all as ec
import run_ec_all_extension as base

ROOT, require, sha, write = ec.ROOT, ec.require, ec.sha, ec.write
OUT = ROOT / "outputs/eval/ec_robust_20261213"
PRE = OUT / "preparation"
MODELS = {name: base.models_through("ecL")[name] for name in ("GROW", "e4", "e4b", "ec0", "ec1", "ecL")}
MAIN = list(MODELS)[:5]
PILOT = ["GROW", "e4"]
GROUPS = ("collection", "gui", "combat")
QUOTAS = dict(zip(GROUPS, (17, 17, 16)))
STRAT_SEED = 20261213


def read(path):
    return json.loads(path.read_text())


def original_receipt(name):
    return (base.BASE/"control"/f"{name}_checkpoint.json" if name in ec.MODELS
            else base.control(name)/"checkpoint.json")


def checkpoint(name, full=False):
    path = MODELS[name]
    base.check_model(path)
    receipt = read(original_receipt(name))
    require(receipt["model"] == name and Path(receipt["path"]).resolve() == path.resolve(), name)
    files = receipt["files"]
    shards = set(read(path/"model.safetensors.index.json")["weight_map"].values())
    require(shards == {k for k in files if k.endswith(".safetensors")} and
            shards == {p.name for p in path.glob("*.safetensors")}, f"Shard set differs for {name}")
    require({"tokenizer.json", "config.json", "model.safetensors.index.json", "preprocessor_config.json",
             "generation_config.json", "tokenizer_config.json"} <= set(files), name)
    metadata = {}
    for file, info in files.items():
        p = path/file
        stat = p.stat()
        require(stat.st_size == info["bytes"], f"Size mismatch {p}")
        if full or file not in shards:
            require(sha(p) == info["sha256"], f"Checksum differs from zero All {p}")
        metadata[file] = [stat.st_size, stat.st_mtime_ns, info["sha256"]]
    return dict(path=str(path), receipt_sha256=sha(original_receipt(name)), files=metadata,
                weights=ec.signature([files[k]["sha256"] for k in sorted(shards)]))


def verify_models():
    require(not (PRE/"models.json").exists(), "Preserve model receipt")
    completed = read(ROOT/"outputs/rl_runs/_launch/ec_remaining_20261210/complete.json")
    require(completed["phase"] == "ecL_eor_complete" and completed["ecL_update"] == 250
            and completed["eor_update"] == 150, "Prior queue not complete")
    base.frozen_check()
    with ThreadPoolExecutor(max_workers=3) as pool:
        models = dict(zip(MODELS, pool.map(lambda m: checkpoint(m, full=True), MODELS)))
    require(len({m["weights"] for m in models.values()}) == len(MODELS), "Duplicate weights")
    require(len({m["files"]["tokenizer.json"][2] for m in models.values()}) == 1, "Tokenizer mismatch")
    write(PRE/"models.json", dict(utc=ec.stamp(), verified_against_zero_sha256=True, models=models))
    print({k: v["weights"] for k,v in models.items()})


if __name__ == "__main__" and sys.argv[1:] == ["models"]:
    verify_models()
    sys.exit(0)


def pilot_records(trials):
    """Nearly equal allocation for a three-domain macro. Never condition on scores."""
    chosen = []
    for group, quota in QUOTAS.items():
        first = {}
        for t in trials[::3]:
            if t["report_group"] == group:
                first.setdefault(t["task_name"], t["official_index_without_interact"])
        order = sorted(first, key=lambda name: ec.signature([STRAT_SEED, group, name]))
        chosen.extend(first[name] for name in order[:quota])
    require(len(chosen) == len(set(chosen)) == 50, "Pilot coverage")
    return sorted(chosen, key=lambda i: ec.signature([STRAT_SEED, "order", i]))


def compile_trials(zero, suite):
    import numpy as np
    from mcvla.rl.paired_init import jsonable, signature, requested_summary
    from openagents.envs.tasks.task_manager import gen_task_config
    pilot = suite == "pilot"
    level = "hard" if pilot else suite
    rows = []
    changed = Counter()
    for index in (pilot_records(zero) if pilot else range(798)):
        for old in zero[3*index:3*index+3]:
            t = dict(old, trial_index=len(rows), difficulty=level)
            if pilot:
                # No overlap with formal reset or inference streams, even at 600 calls.
                t.update(trial_id="pilot_"+old["trial_id"], reset_seed=1210000019+len(rows),
                         inference_seed=2010000019+len(rows))
            random.seed(t["reset_seed"])
            np.random.seed(t["reset_seed"] % 2**32)
            c = gen_task_config(t["task_name"], difficulty=level)
            cb = c["callback"]
            inv = cb["init_inventory"]
            require(inv["inventory_distraction_level"] == level, "Wrong difficulty")
            require(c["task_name"] == t["task_name"] and c["maximum_steps"] == 600, "Wrong task/budget")
            ref = old["expected_initial_config"]
            require(c["rewards"] == ref["rewards"], "Changed success rule")
            if not pilot:
                require(c["seed"] == old["world_seed"] and cb["commands"] == ref["callback"]["commands"]
                        and c["init_actions"] == ref["init_actions"] and cb.get("mobs") == ref["callback"].get("mobs"),
                        "Changed starting world, position, GUI or mob")
            else:
                t.update(world_seed=c["seed"], spawn_position=[float(x) for x in cb["commands"][0].split()[2:]])
            t.update(expected_task_config_sha256=signature(c), expected_initial_config=jsonable(c),
                     expected_init_summary=requested_summary(c), warmup_steps=len(c["init_actions"])+1)
            require(t["expected_task_config_sha256"] != old["expected_task_config_sha256"], "Unchanged difficulty")
            items = inv["init_inventory"]
            if t["report_group"] != "gui":
                changed["world_trials"] += 1
                changed["no_initial_tool"] += int(not items)
                changed["nonzero_tool_slot"] += int(bool(items and items[0]["slot"] != 0))
                changed["tool_inventory_changed_vs_zero"] += int(items != ref["callback"]["init_inventory"]["init_inventory"])
            rows.append(t)
    n = 150 if pilot else 2394
    require(len(rows) == n and all(len({t[key] for t in rows}) == n for key in
            ("reset_seed", "inference_seed", "trial_id", "trial_index")), "Wrong trial budget")
    require(len({t["task_name"] for t in rows}) == (50 if pilot else 788), "Task name count")
    counts = Counter(t["report_group"] for t in rows[::3])
    require(counts == (QUOTAS if pilot else dict(zip(GROUPS, [153,596,49]))), "Group counts")
    return dict(suite=suite, difficulty=level, original_manifest_sha256=sha(ec.MANIFEST),
                zero_plan_sha256=sha(ec.AUDIT/"plan.json"), records_by_group=dict(counts),
                models=PILOT if pilot else list(MODELS), changes=changed,
                episodes_per_model=n, repeats=3, trials_sha256=ec.signature(rows), trials=rows)


def replay(plan):
    import numpy as np
    from scripts.eval.ec_robust_env import install
    from mcvla.rl.paired_init import signature
    from openagents.envs.callbacks import InitInventoryCallback
    from openagents.envs.tasks import task_manager
    level = plan["difficulty"]
    install(level)
    cb = InitInventoryCallback([], inventory_distraction_level=level)
    require(list(cb.inventory_distraction_level) == list(range(16,36) if level == "hard" else range(7,16)),
            "Unexpected installed inventory callback")
    for t in plan["trials"]:
        random.seed(t["reset_seed"])
        np.random.seed(t["reset_seed"] % 2**32)
        config = task_manager.gen_task_config(t["task_name"], difficulty="zero")
        require(signature(config) == t["expected_task_config_sha256"], "Child dispatch mismatch")
    print("fresh child replay passed", plan["suite"], len(plan["trials"]), flush=True)


def prepare():
    import subprocess
    require(os.environ["PYTHONHASHSEED"] == "0", "Set PYTHONHASHSEED=0 before startup")
    require(not (PRE/"plans.json").exists(), "Preserve accepted plans")
    require(read(PRE/"models.json")["verified_against_zero_sha256"], "Check models first")
    plan = base.frozen_check()
    zero = plan["trials"]
    require(plan["manifest_sha256"] == sha(ec.MANIFEST), "Manifest digest")
    for old, t in zip(zero, ec.flatten(read(ec.MANIFEST))):
        require(all(old[k] == v for k, v in t.items()), "Original trial mapping mismatch")
    os.chdir(ec.OPENHA)
    files = [ec.MANIFEST, PRE/"models.json", ec.AUDIT/"plan.json",
             ROOT/"outputs/rl_runs/_launch/ec_remaining_20261210/complete.json",
             *[original_receipt(m) for m in MODELS]]
    summaries = {}
    for suite in ("pilot","hard","middle"):
        data = compile_trials(zero, suite)
        f = PRE/f"{suite}.json"
        write(f, data)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "replay", suite], check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES":""})
        summaries[suite] = {k:v for k,v in data.items() if k != "trials"}
        files.append(f)
    write(PRE/"plans.json", dict(utc=ec.stamp(), suites=summaries, fresh_dispatch_replay=4938,
          stratification_seed=STRAT_SEED, quotas=QUOTAS, models_150=MAIN[1:], base="GROW", supplemental_250="ecL",
          decision="middle iff GROW and e4 both strictly below 1/5 on common-valid pilot three-group macro, otherwise hard",
          formal_pairing="zero trial IDs, reset seeds, inference streams, worlds, commands, success conditions",
          recipe={k:plan[k] for k in ("workers","environments_per_worker","tensor_parallel_size","sampling",
             "request_seed_formula","whole_episode_retry_limit","invalid_rule","max_model_len","image_limit",
             "model_history","action_chunk_len","maximum_environment_steps","python_hash_seed")},
          files={str(f.relative_to(ROOT)):sha(f) for f in files}))
    print(json.dumps(summaries))


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1] == "replay":
        replay(read(PRE/f"{sys.argv[2]}.json"))
    else:
        raise SystemExit("models | prepare | replay SUITE")
