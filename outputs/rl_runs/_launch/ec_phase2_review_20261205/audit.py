"""CPU-only phase-2 review; no training, environment launch, or frozen-file writes."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import random
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts/rl"))
from analyze_ckpt import episode_records, invalid_episode, FAMS
from analyze_clean import evaluation_exclusions, weighted_cluster_ci

meta = json.loads((ROOT / "configs/atlas_meta.json").read_text())
cat, pool = meta["category"], meta["pool_sizes"]
tasks_by_split = {
    "unseen": set(json.loads((ROOT / "configs/clean_test_tasks.json").read_text())),
    "trained": set(json.loads((ROOT / "configs/clean_eval_trained_tasks.json").read_text())),
}
train_pool = json.loads((ROOT / "configs/ec_train_pool_tasks.json").read_text())
assert len(train_pool) == 752 and len(set(train_pool)) == 506
assert not set(train_pool) & tasks_by_split["unseen"]
assert tasks_by_split["trained"] - set(train_pool) == {"mine_block:wheat"}
names = ["", "e4", "ec0"]
excluded, exclusion_report = evaluation_exclusions(names)
raw = {}
raw_counts = {}
for name in names:
    suffix = f"_{name}" if name else ""
    rows = {}
    raw_counts[name or "GROW"] = 0
    for tag in ("atlas", "etr", "r4probe2"):
        for chunk, row in episode_records(tag + suffix):
            raw_counts[name or "GROW"] += 1
            task = row["task"]
            if task not in set.union(*tasks_by_split.values()):
                continue
            if tag == "r4probe2" and cat[task] != "smelt":
                continue
            if invalid_episode(row) or (task, int(row["seed"])) in excluded:
                continue
            key = (tag, chunk, int(row["env_id"]))
            assert key not in rows, (name, "duplicate evaluation slot", key)
            rows[key] = row
    raw[name or "GROW"] = rows
assert not excluded, "Review expected phase-1's complete paired cohort"
assert all(len(rows) == 2200 for rows in raw.values())
assert all(set(rows) == set(raw["e4"]) for rows in raw.values())
for key in raw["e4"]:
    base = raw["e4"][key]
    for name, rows in raw.items():
        row = rows[key]
        assert (base["task"], base["seed"]) == (row["task"], row["seed"]), (name, key)
    assert base["task_config_sha256"] == raw["ec0"][key]["task_config_sha256"]


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def passk(wins, n, k):
    return 1.0 - (math.comb(n - wins, k) / math.comb(n, k) if n - wins >= k else 0.0)


def stats(rows):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    assert all(len(v) == 8 and len({r["seed"] for r in v}) == 8 for v in by_task.values())
    rates = [mean(r["won"] > .5 for r in rr) for rr in by_task.values()]
    return {
        "tasks": len(by_task), "episodes": len(rows),
        "asr_task_mean": mean(rates), "asr_task_std_ddof0": float(np.std(rates, ddof=0)),
        "successful_episode_mean_environment_steps": mean(r["steps"] for r in rows if r["won"] > .5),
        "all_episode_mean_environment_steps": mean(r["steps"] for r in rows),
        "FT_task_mean": mean(p > 0 for p in rates), "all8_success_task_fraction": mean(p == 1 for p in rates),
        "pass_at_k_task_mean": {str(k): mean(passk(sum(r["won"] > .5 for r in rr), len(rr), k) for rr in by_task.values()) for k in range(1, 9)},
    }


result = {
    "observed_utc": datetime.now(timezone.utc).isoformat(),
    "disk_free_TiB": shutil.disk_usage(ROOT).free / 2**40,
    "training_started": False,
    "exclusions": exclusion_report,
    "raw_evaluation_counts": raw_counts,
    "paired_scored_slots": 2200,
    "old_trained_split_task_absent_current_pool": ["mine_block:wheat"],
    "metrics": {}, "schedules": {},
}
columns = {"Embodied": {"mine"}, "GUI": {"craft3x3", "craft2x2", "smelt"}, "Combat": {"kill"}}
table = []
for name, all_rows in raw.items():
    result["metrics"][name] = {}
    for split, tasks in tasks_by_split.items():
        rows = [r for r in all_rows.values() if r["task"] in tasks]
        family = {f: stats([r for r in rows if cat[r["task"]] == f]) for f in FAMS}
        cols = {col: stats([r for r in rows if cat[r["task"]] in fams]) for col, fams in columns.items()}
        weighted = sum(pool[f] * family[f]["asr_task_mean"] for f in FAMS) / sum(pool.values())
        budget = {}
        for b in (100, 200, 300, 400, 600):
            budget[str(b)] = sum(pool[f] * mean(r["won"] > .5 and r["steps"] <= b for r in rows if cat[r["task"]] == f) for f in FAMS) / sum(pool.values())
        # Exact integral of the empirical completion-time CDF / 600, not a 10-step rectangle approximation.
        auc = sum(pool[f] * mean(max(0, 600-r["steps"])/600 if r["won"] > .5 else 0 for r in rows if cat[r["task"]] == f) for f in FAMS) / sum(pool.values())
        old_gui_weighted = sum(pool[f] * family[f]["asr_task_mean"] for f in columns["GUI"]) / sum(pool[f] for f in columns["GUI"])
        record = {"columns": cols, "macro_three_columns": mean(v["asr_task_mean"] for v in cols.values()),
                  "benchmark_weighted_development_score": weighted,
                  "old_GUI_subfamily_weighted_score": old_gui_weighted,
                  "success_within_budget_benchmark_weighted": budget,
                  "normalized_AUC_0_600_exact_benchmark_weighted": auc}
        result["metrics"][name][split] = record
        for col, values in cols.items():
            table.append(dict(model=name, split=split, category=col, **{k:v for k,v in values.items() if not isinstance(v,dict)}))

phase1 = json.loads((ROOT / "outputs/rl_runs/_launch/ec_audit/phase1_summary.json").read_text())
result["main_result_recheck"] = {}
for split, tasks in tasks_by_split.items():
    packed = {name: {k:(r["task"],cat[r["task"]],float(r["won"] > .5)) for k,r in raw[name].items() if r["task"] in tasks} for name in ("e4", "ec0")}
    delta = result["metrics"]["ec0"][split]["benchmark_weighted_development_score"] - result["metrics"]["e4"][split]["benchmark_weighted_development_score"]
    assert abs(100*delta - phase1[split+"_gain_pp"]) < 1e-9
    result["main_result_recheck"][split] = {"gain_pp": 100*delta, "task_cluster_ci95_pp": [100*x for x in weighted_cluster_ci(packed["e4"], packed["ec0"], pool)]}

old_schedule = json.loads((ROOT / "outputs/rl_runs/_launch/ec_audit/paired_schedule.json").read_text())
all_schedules = {}
for seq in (0, 1):
    shuffled = train_pool.copy()
    random.Random(seq).shuffle(shuffled)
    schedule = [dict(round=r, env_id=e, task=shuffled[(r*8+e//8) % len(shuffled)], seed=r*100003+e//8+seq*1000003) for r in range(240) for e in range(64)]
    if seq == 0:
        assert schedule[:9600] == old_schedule
    all_schedules[seq] = schedule
    result["schedules"][str(seq)] = {"iterations_150": 150, "episodes_150": len(schedule[:9600]),
        "unique_tasks_150": len({r["task"] for r in schedule[:9600]}),
        "family_episodes_150": dict(Counter(cat[r["task"]] for r in schedule[:9600])),
        "episodes_240": len(schedule),
        "schedule_sha256_150": hashlib.sha256(json.dumps(schedule[:9600], sort_keys=True).encode()).hexdigest()}
    with (OUT / f"preview_train_seq{seq}_240.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "env_id", "task", "seed"])
        writer.writeheader(); writer.writerows(schedule)
assert not {r['seed'] for r in all_schedules[0]} & {r['seed'] for r in all_schedules[1]}

cost = phase1["allocated_GPU_hours"]
train_cost = {arm:sum(v for k,v in values.items() if k != "evaluation") for arm,values in cost.items()}
with (ROOT / "outputs/rl_runs/_launch/ec_audit/diagnostics/training_steps.csv").open() as f:
    steps = list(csv.DictReader(f))
last25 = [float(r["step_seconds"]) for r in steps if r["arm"] == "e4" and int(r["global_step"]) > 125]
assert len(last25) == 25
result["cost"] = {"phase1_training_and_diagnostics_GPU_hours": train_cost,
    "EC_extra_GPU_hours": train_cost["ec0"]-train_cost["e4"],
    "e4_last25_mean_update_seconds": mean(last25),
    "21_updates_estimated_GPU_hours_before_resume_overhead": mean(last25)*21*8/3600,
    "phase2_table_estimated_8GPU_wall_hours": sum([31,11,10,7,26,27,16,6]),
    "phase2_table_estimated_GPU_hours_if_all_8_reserved": sum([31,11,10,7,26,27,16,6])*8}
result["scale"] = {
    "ec1_new_RL_episodes": 150*64, "e4b_new_RL_episodes": 150*64,
    "e4r_new_collection_episodes": 506*8, "e4r_total_training_interactions_including_parent": 150*64+506*8,
    "e4c_additional_RL_episodes_at_171": 21*64, "ecL_additional_RL_episodes_at_240": 90*64,
    "e4L_additional_RL_episodes_after_171": 69*64,
    "phase2_new_training_or_collection_episodes": 150*64*2+506*8+90*64*2,
    "six_new_development_models_scored_episodes": 6*275*8,
    "six_new_development_models_executed_episodes_with_current_frozen_runner": 6*2392,
    "OpenHA_All_episodes_per_model_if_798_records": 798*3,
    "OpenHA_All_episodes_per_model_if_811_records": 811*3,
    "EC_extension_proposed_updates_per_segment": [25,25,25,15],
    "EC_extension_proposed_global_checkpoints": [175,200,225,240],
}
with (OUT / "corrected_paper_preview.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
(OUT / "review.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
print(json.dumps({"main":result["main_result_recheck"], "cost":result["cost"], "scale":result["scale"], "schedules":result["schedules"], "unseen_columns":{n:result["metrics"][n]["unseen"] for n in ("e4","ec0")}}, ensure_ascii=False, indent=2))
