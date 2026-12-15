#!/usr/bin/env python3
"""Verify the completed Hard, Mini and first MineDojo-300 comparisons offline."""
from collections import defaultdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

EVAL = Path(__file__).resolve().parents[1] / "outputs/eval"
HARD = EVAL / "ec_robust_20261213"
MINI = EVAL / "ec_mcu_mini_20261213"
ORIGINAL = EVAL / "ec_minedojo300_20261213"
RESUMED = EVAL / "ec_minedojo300_20261214r1"
SIX = ["GROW", "e4", "e4b", "ec0", "ec1", "ecL"]
THREE = ["GROW", "ec1", "ecL"]


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_grow_recovery():
    """The first 496 trials are part of the 900, never additional observations."""
    receipt = read(RESUMED / "recovery.json")
    check(digest(RESUMED / "recovery.json") == read(RESUMED / "process.json")["receipt"],
          "MineDojo recovery receipt")
    retained = 0
    replayed = set()
    for rank in range(8):
        rel = Path(f"minedojo300/GROW/worker{rank}/results.jsonl")
        first = (ORIGINAL / rel).read_bytes()
        rest = (RESUMED / "remainder" / rel).read_bytes()
        check(first + rest == (RESUMED / rel).read_bytes(), rel)
        check(len(first.splitlines()) == receipt["skips"][rank], (rank, "retained"))
        retained += len(first.splitlines())
        replayed.update(json.loads(line)["trial_id"] for line in rest.splitlines())
    check(retained == receipt["retained"] == 496 and len(replayed) == 404, "GROW split")
    check(replayed == set(receipt["remainder_ids"]), "GROW remainder")
    interrupted = {r["trial_id"] for r in receipt["interrupted"]}
    check(len(interrupted) == 40 and interrupted <= replayed, "GROW interrupted trials")


def trials_for(folder, suite, model, expected, plan_hash, limit):
    done = read(folder / "complete.json")
    check(done["phase"] == "model_complete" and done["model"] == model
          and done["completed"] == done["scheduled"] == len(expected)
          and done["accepted_first_batch"] and len(done["children"]) == 8
          and all(code == 0 for code in done["children"].values()), folder)
    trials = {}
    fields = ["record_id", "trial_index", "repeat_index", "reset_seed",
              "inference_seed", "report_group"]
    if suite == "minedojo300":
        fields.append("world_seed")
    for rank in range(8):
        worker = folder / f"worker{rank}"
        proof = read(worker / "complete.json")
        check(proof["worker"] == rank and proof.get("model_id", proof.get("model")) == model
              and proof["plan_sha256"] == plan_hash, worker)
        check(digest(worker / "initializations.jsonl") == proof["init_sha256"], worker)
        raw = (worker / "results.jsonl").read_bytes()
        check(sha256(raw).hexdigest() == proof["results_sha256"], worker / "results.jsonl")
        lines = raw.splitlines()
        check(len(lines) == proof["episodes"], (worker, "count"))
        for line in lines:
            row = json.loads(line)
            key = row["trial_id"]
            check(key not in trials and key in expected, (worker, key))
            spec = expected[key]
            check(row["suite"] == suite and row["model_id"] == model
                  and row["task"] == spec["task_name"] and row["trial_index"] % 8 == rank
                  and all(row[k] == spec[k] for k in fields), (model, key, "pairing"))
            check(row["status"] in ("complete", "invalid") and type(row["success"]) is bool
                  and 0 <= row["environment_action_steps"] <= limit, (model, key, "outcome"))
            trials[key] = (row["status"], row["success"])
    check(trials.keys() == expected.keys(), (model, "trial IDs"))
    check(sum(status == "invalid" for status, _ in trials.values()) == done["invalid"],
          (model, "invalid count"))
    return trials


def verify(root, suite, plan_path, models, groups, repeats, limit, invalid_count, report_hash):
    plan = read(plan_path)
    done = read(root / "complete.json")
    report_path = root / suite / "analysis.json"
    check(digest(report_path) == report_hash, report_path)
    report = read(report_path)
    check(done == read(root / "status.json") and done["models"] == models == list(plan["models"]),
          (suite, "completion"))
    payload = json.dumps(plan["trials"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    check(sha256(payload.encode()).hexdigest() == plan["trials_sha256"], plan_path)
    specs = {t["trial_id"]: t for t in plan["trials"]}
    n = sum(groups.values()) * repeats
    check(len(specs) == len(plan["trials"]) == report["scheduled"] == n
          and done["formal"] == n * len(models), (suite, "count"))
    keys = {(t["record_id"], t["repeat_index"]) for t in specs.values()}
    check(len(keys) == n and all(0 <= r < repeats for _, r in keys), (suite, "repeats"))
    plan_hash = digest(plan_path)
    data = {m: trials_for(root / suite / m, suite, m, specs, plan_hash, limit) for m in models}
    invalid = {k for rows in data.values() for k, (status, _) in rows.items() if status == "invalid"}
    check(invalid == set(report["invalid"]["trial_ids"]) and len(invalid) == invalid_count
          and report["retained_per_model"] == n - len(invalid), (suite, "exclusion mask"))

    scores = {}
    print(f"{suite}: {len(models) * n:,} episodes, {n-len(invalid):,}/{n:,} paired per model")
    for model, rows in data.items():
        records = {g: defaultdict(list) for g in groups}
        for key, (_, success) in rows.items():
            if key not in invalid:
                spec = specs[key]
                records[spec["report_group"]][spec["record_id"]].append(success)
        ref = report["models"][model]
        by_group = {}
        for g, count in groups.items():
            check(len(records[g]) == count, (model, g, "record count"))
            by_group[g] = mean(mean(values) for values in records[g].values())
            check(isclose(by_group[g], ref["groups"][g]["ASR"], rel_tol=0, abs_tol=1e-12),
                  (model, g, "ASR"))
        # Hard uses three equal groups. Mini and MineDojo use equal task weights.
        if suite == "hard":
            score = mean(by_group.values())
            target = ref["macro_ASR"]
        else:
            score = mean(mean(v) for group in records.values() for v in group.values())
            target = ref["overall"]["ASR"]
        check(isclose(score, target, rel_tol=0, abs_tol=1e-12), (model, suite, "ASR"))
        scores[model] = score
        print(f"  {model:<5} {score:.4%}")
    if suite == "hard":
        rl = mean((scores["e4"], scores["e4b"]))
        ec = mean((scores["ec0"], scores["ec1"]))
        for name, score in (("RL150", rl), ("EC150", ec)):
            check(isclose(score, report["models"][name]["macro_ASR"], abs_tol=1e-12), name)
        diff = 100 * (ec - rl)
        check(isclose(diff, report["EC150_minus_RL150"]["pp"], abs_tol=1e-12), "Hard delta")
        print(f"  RL150 {rl:.4%}, EC150 {ec:.4%}, difference {diff:+.4f} pp")
    else:
        for m in models[1:]:
            print(f"  {m} vs GROW {100 * (scores[m] - scores['GROW']):+.4f} pp")


def main():
    verify(HARD, "hard", HARD / "preparation/hard.json", SIX,
           {"collection": 153, "gui": 596, "combat": 49}, 3, 600, 3,
           read(MINI / "handoff.json")["previous"]["analysis_sha256"])
    verify(MINI, "mini", MINI / "preparation/plan.json", THREE,
           {"collection": 10, "gui": 10, "combat": 10}, 10, 600, 0,
           read(MINI / "complete.json")["analysis_sha256"])
    check_grow_recovery()
    verify(RESUMED, "minedojo300", ORIGINAL / "preparation/plan.json", THREE,
           {"combat": 200, "harvest": 100}, 3, 1000, 0,
           read(RESUMED / "complete.json")["analysis_sha256"])


if __name__ == "__main__":
    main()
