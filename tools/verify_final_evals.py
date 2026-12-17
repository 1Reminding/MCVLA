#!/usr/bin/env python3
"""Recompute the final point estimates from archived records, without model dependencies."""
import csv
import json
import re
from collections import Counter, defaultdict
from math import isclose
from statistics import mean

from verify_extended_evals import (
    EVAL, HARD, MINI, ORIGINAL, RESUMED, SIX, THREE, check, check_grow_recovery,
    digest, read, trials_for,
)
from verify_openha_all import GROUPS, SOURCE, read_trials

OUT = EVAL.parent
EVIDENCE = OUT / "analysis/ec_evidence_20261217"
EXTRA = ["e4", "e4b", "ec0"]
MINI_EXTRA = EVAL / "ec_mcu_mini_extra_20261215"
DOJO_EXTRA = EVAL / "ec_minedojo300_extra_20261215r1"
RESUME = EVAL / "ec_paper_resume_20261217"
EXT = SOURCE / "extensions/e4L"


def close(actual, expected, label):
    check(isclose(actual, float(expected), abs_tol=1e-8, rel_tol=0), (label, actual, expected))


def add_means(scores):
    scores["RL150"] = mean((scores["e4"], scores["e4b"]))
    scores["EC150"] = mean((scores["ec0"], scores["ec1"]))


def development():
    config = OUT.parent / "configs"
    meta = read(config / "atlas_meta.json")
    family, weights = meta["category"], meta["pool_sizes"]
    splits = {"unseen": set(read(config / "clean_test_tasks.json")),
              "trained": set(read(config / "clean_eval_trained_tasks.json"))}
    tasks = splits["unseen"] | splits["trained"]
    check([len(s) for s in splits.values()] == [137, 138] and len(tasks) == 275, "dev splits")
    runs = OUT / "rl_runs"
    report = read(runs / "_launch/ec_remaining_20261210/final/paper_metrics.json")
    all_rows, excluded = {}, set()
    paths = sorted(runs.glob("eval_*/episodes.jsonl"))
    for name in report["models"]:
        pattern = re.compile(rf"eval_.+_s\d+_(atlas|etr|r4probe2)_{re.escape(name)}_c\d+")
        rows = {}
        for path in paths:
            tag = pattern.fullmatch(path.parent.name)
            if not tag:
                continue
            with path.open(encoding="utf-8") as f:
                for row in map(json.loads, f):
                    if row.get("split") != "val" or row["task"] not in tasks:
                        continue
                    task = row["task"]
                    if tag[1] == "r4probe2" and family[task] != "smelt":
                        continue
                    key = (task, int(row["seed"]))
                    check(key not in rows, (name, "duplicate", key))
                    if row.get("eval_invalid") or row.get("infra_error") or row.get("terminal_reason") == "infra_error":
                        excluded.add(key)
                    rows[key] = row["won"] > 0.5
        check(Counter(t for t, _ in rows) == {t: 8 for t in tasks}, (name, "dev trials"))
        all_rows[name] = rows
    check(all(d.keys() == all_rows["e4"].keys() for d in all_rows.values()), "dev seeds")
    check(excluded == set(map(tuple, report["exclusions"]["excluded_task_seed_pairs"])), "dev mask")
    results = []
    for split, subset in splits.items():
        scores = {}
        for name, rows in all_rows.items():
            wins = defaultdict(list)
            for key, success in rows.items():
                if key not in excluded and key[0] in subset:
                    wins[key[0]].append(success)
            check(wins.keys() == subset, (split, name, "task coverage"))
            # First average per task, then use the published five-family weights.
            rates = defaultdict(list)
            for task, values in wins.items():
                rates[family[task]].append(mean(values))
            score = sum(w * mean(rates[g]) for g, w in weights.items()) / sum(weights.values())
            close(score, report["models"][name][split]["benchmark_weighted"]["ASR"], (name, split))
            scores["e4bF" if name == "ebf" else name] = score
        add_means(scores)
        results.append(scores)
    return results


def score(data, specs, groups, report, macro, dropped):
    bad = {key for rows in data.values() for key, (state, _) in rows.items() if state == "invalid"}
    mask = report["exclusions" if "exclusions" in report else "invalid"]
    check(len(bad) == dropped and bad == set(mask["trial_ids"]), "shared exclusion mask")
    if "retained_per_model" in report:
        check(len(specs) - dropped == report["retained_per_model"], "paired cohort size")
    scores = {}
    for model, rows in data.items():
        check(rows.keys() == specs.keys(), (model, "schedule"))
        records = {g: defaultdict(list) for g in groups}
        for key, (_, success) in rows.items():
            if key not in bad:
                spec = specs[key]
                records[spec["report_group"]][spec["record_id"]].append(success)
        rates = []
        for group, n in groups.items():
            check(len(records[group]) == n, (model, group, "record count"))
            value = mean(mean(v) for v in records[group].values())
            close(value, report["models"][model]["groups"][group]["ASR"], (model, group))
            rates.append(value)
        # All weights groups equally. Mini and MineDojo weight individual tasks equally.
        scores[model] = mean(rates) if macro else sum(
            n * rate for n, rate in zip(groups.values(), rates)) / sum(groups.values())
    if set(SIX) <= data.keys():
        add_means(scores)
    for model, value in scores.items():
        ref = report["models"][model]
        close(value, ref["macro_ASR"] if macro else ref["overall"]["ASR"], model)
    return scores


def supplement(suite, first, extra, original_plan, groups, repeats, limit):
    plan = read(original_plan)
    second = extra / "preparation/plan.json"
    check(plan["models"] == THREE and read(second) == dict(plan, models=EXTRA), (suite, "plan drift"))
    specs = {t["trial_id"]: t for t in plan["trials"]}
    count = sum(groups.values()) * repeats
    check(len(specs) == len(plan["trials"]) == count, (suite, "trial count"))
    data = {}
    for root, models, path in [(first, THREE, original_plan), (extra, EXTRA, second)]:
        done = read(root / "complete.json")
        check(done == read(root / "status.json") and done["models"] == models
              and done["formal"] == count * 3 and done["phase"].endswith("_complete"), root)
        check(done["analysis_sha256"] == digest(root / suite / "analysis.json"), root)
        for model in models:
            data[model] = trials_for(root / suite / model, suite, model, specs, digest(path), limit)
    report = read(extra / suite / "analysis.json")
    check(report["formal"] == done["combined"] == count * 6, (suite, "combined"))
    scores = score(data, specs, groups, report, False, 0)
    for pair, values in report["comparisons"].items():
        left, right = pair.split("-")
        close(100 * (scores[left] - scores[right]), values["overall"]["delta_pp"], pair)
    return scores


def all_scores():
    plan = SOURCE / "preparation/plan.json"
    specs = {t["trial_id"]: t for t in read(plan)["trials"]}
    done = read(EXT / "complete.json")
    check(done == read(EXT / "status.json") and done["completed"] == len(specs) == 2394
          and list(done["children"].values()) == [0] * 8 and done["accepted_first_batch"], "e4L")
    check(digest(plan) == done["plan_sha256"] and digest(EXT / "analysis.json") == done["analysis_sha256"],
          "e4L plan/report hash")
    data = {}
    for model in SIX + ["e4L"]:
        for rank in range(8):
            folder = SOURCE / model / f"worker{rank}"
            proof = read(folder / "complete.json")
            check(proof["model_id"] == model and proof["worker"] == rank
                  and proof["plan_sha256"] == done["plan_sha256"]
                  and digest(folder / "results.jsonl") == proof["results_sha256"], folder)
        rows = read_trials(model)
        for key, row in rows.items():
            spec = specs[key]
            check(row["task"] == spec["task_name"] and all(row[k] == spec[k] for k in
                  ("record_id", "repeat_index", "reset_seed", "inference_seed", "report_group")),
                  (model, key, "seed or task mismatch"))
        data[model] = {k: (r["status"], r["success"]) for k, r in rows.items()}
    report = read(EXT / "analysis.json")
    seven = score(data, specs, GROUPS, report["seven_model_supplement"], True, 1)
    four = score({m: data[m] for m in ("e4", "ec0", "e4L", "ecL")}, specs, GROUPS, report, True, 0)
    advantage = 100 * (four["ecL"] - four["e4L"])
    change = advantage - 100 * (four["ec0"] - four["e4"])
    contrasts = report["contrasts"]["macro"]
    close(advantage, contrasts["ecL-e4L"]["delta_pp"], "250 updates")
    close(change, contrasts["difference_in_differences"]["delta_pp"], "change in advantage")
    print(f"Sequence 0, 2,394 paired trials: EC250 - RL250 {advantage:+.4f} pp, change {change:+.4f} pp")
    return seven


def main():
    resume = read(MINI_EXTRA / "resume.json")
    check(resume["retained"] == ["e4", "e4b"] and resume["new"] == ["ec0"]
          and resume["archived_error"] == digest(MINI_EXTRA / "failure.json"), "Mini handoff")
    end = read(RESUME / "complete.json")
    check(end["phase"] == "complete" and end["previously_completed"] + end["resumed"]
          == end["scheduled"] == 3294, "resume total")
    for name, root in (("mini", MINI_EXTRA), ("all_e4L", EXT)):
        check(read(RESUME / f"{name}_done.json")["completion"] == read(root / "complete.json"), name)
    results = {}
    results["dev137"], results["train138"] = development()
    results["zero"] = all_scores()
    plan = HARD / "preparation/hard.json"
    specs = {t["trial_id"]: t for t in read(plan)["trials"]}
    hard = {m: trials_for(HARD / "hard" / m, "hard", m, specs, digest(plan), 600) for m in SIX}
    results["hard"] = score(hard, specs, GROUPS, read(HARD / "hard/analysis.json"), True, 3)
    results["mini"] = supplement("mini", MINI, MINI_EXTRA, MINI / "preparation/plan.json",
                                 {"collection": 10, "gui": 10, "combat": 10}, 10, 600)
    check_grow_recovery()
    results["MineDojo"] = supplement("minedojo300", RESUMED, DOJO_EXTRA, ORIGINAL / "preparation/plan.json",
                                     {"combat": 200, "harvest": 100}, 3, 1000)

    with (EVIDENCE / "scores.csv").open(encoding="utf-8", newline="") as f:
        published = {(k, r["model"]): v for r in csv.DictReader(f) for k, v in r.items()
                     if k != "model" and v}
    actual = {(k, m): 100 * v for k, scores in results.items() for m, v in scores.items()}
    check(actual.keys() == published.keys(), "score matrix coverage")
    for key, value in actual.items():
        close(value, published[key], key)
    with (EVIDENCE / "primary.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 5 and {r["suite"] for r in rows} == results.keys() - {"train138"}, "primary rows")
    for row in rows:
        name = row["suite"]
        s = results[name]
        rl, ec = s["RL150"], s["EC150"]
        for key, val in [("RL", rl), ("EC", ec), ("seq0", s["ec0"] - s["e4"]),
                         ("seq1", s["ec1"] - s["e4b"]), ("delta", ec - rl)]:
            close(100 * val, row[key], (name, key))
        print(f"{name:9} RL150 {rl:.4%}   EC150 {ec:.4%}   difference {(ec-rl)*100:+.4f} pp")
    print(f"Verified {len(actual)} scores and all five point-estimate comparisons.")


if __name__ == "__main__":
    main()
