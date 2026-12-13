"""Offline check. Run with Python -I -B, with data from the pinned public git revisions."""
import ast
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if not __debug__:
    raise ValueError("Assertions must be enabled.")
here = Path(__file__).resolve().parent
root = here.parents[2]
cache = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
dest.mkdir(parents=True, exist_ok=True)


def emit(name, rows):
    with (dest / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


sources = json.loads((here / "sources.json").read_text())
for repo, source in sources.items():
    for f, sha in source["files_sha256"].items():
        assert digest(cache / repo / f) == sha, (repo, f)
wam = cache / "yunncheng/GameWAM"
code = (wam / "experiments/minecraft/utils/task_sets.py").read_text()
mini = next(ast.literal_eval(x.value) for x in ast.parse(code).body
            if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)
            and x.targets[0].id == "MINI_TASKS")
op = root / "third_party/GROW/third_party/OpenHA"
g = cache / "THUSI-Lab/GameScaling/evaluation/openha_minecraft"
task_list = Path("CrossAgent/STRL/data_processor/utils/task_list.json")
assert digest(op / task_list) == digest(g / task_list)
scaling = json.loads((g / task_list).read_text())
cm = json.loads((root / "configs/ec_openha_all_manifest.json").read_text())
pool_path = root / cm["training_pool"]["path"]
assert digest(pool_path) == cm["training_pool"]["sha256"]
pool = set(json.loads(pool_path.read_text()))
assert len(pool) == 506
by_name = defaultdict(list)
for entry in cm["entries"]:
    by_name[entry["task_name"]].append(entry)
script = json.loads((cache / "AssetTool-Labs/script2play-inference/benchmarks/openha/suites/all801.json").read_text())
extra = set(script["tasks"]) - set(by_name)
assert len(set(by_name)) == 788 and len(cm["entries"]) == 798
assert len(set(script["tasks"])) == 801 and len(extra) == 13
assert extra == set(json.loads((op / "openagents/assets/spawns/interact_block.json").read_text()))

aliases = {"smelt_item:" + x: "craft_item:" + x for x in ("netherite_scrap", "cooked_salmon", "cooked_cod")}
mapped = [aliases.get(t, t) for t in mini]
assert len(mini) == len(scaling) == len(set(mapped)) == 30
assert set(mapped) == set(scaling)
selected = {}
crosswalk = []
for t, name in zip(mini, mapped):
    entry, = by_name[name]
    family = t.split(":")[0]
    assert entry["actual_dispatch_family"] == family
    assert (name in pool) == entry["seen_in_current_rl_pool"]
    f = Path("assets/spawns") / (family + ".json")
    original = json.loads((wam / "src/gamewam/envs/minecraft" / f).read_text())[t]
    target = json.loads((op / "openagents" / f).read_text())[name]
    assert original and original == target
    selected[entry["record_id"]] = entry
    crosswalk.append(dict(gamewam_task=t, openha_task=name, gamescaling_index_0based=scaling.index(name),
                          record_id=entry["record_id"], group=entry["report_group"], dispatch=family,
                          same_spawn_json=True, in_rl_pool=name in pool))
assert sum(x["in_rl_pool"] for x in crosswalk) == 15
emit("mini_mapping.csv", crosswalk)

models = ["GROW", "e4", "e4b", "ec0", "ec1", "ecL"]
traces = {}
for model in models:
    traces[model] = {}
    files = sorted((root / "outputs/eval/ec_phase2_all" / model).glob("worker*/results.jsonl"))
    assert len(files) == 8
    for p in files:
        with p.open() as f:
            for line in f:
                rec = json.loads(line)
                if rec["record_id"] not in selected:
                    continue
                slot = selected[rec["record_id"]]
                expected = slot["episodes"][rec["repeat_index"]]
                assert all(expected[k] == rec[k] for k in ("reset_seed", "inference_seed", "trial_id", "repeat_index"))
                assert rec["actual_dispatch_family"] == slot["actual_dispatch_family"]
                assert rec["task"] == slot["task_name"] and rec["model_id"] == model
                assert rec["status"] == "complete" and isinstance(rec["success"], bool)
                assert rec["trial_id"] not in traces[model]
                traces[model][rec["trial_id"]] = int(rec["success"])
    assert len(traces[model]) == 90
paired = [dict(task=r["task_name"], group=r["report_group"], in_rl_pool=r["seen_in_current_rl_pool"],
               **ep, **{m: traces[m][ep["trial_id"]] for m in models})
          for r in selected.values() for ep in r["episodes"]]
emit("mini_existing_all_3trials.csv", paired)
groups = {m: [m] for m in models}
groups.update(RL150=["e4", "e4b"], EC150=["ec0", "ec1"])
metrics = []
for label, ms in groups.items():
    for section in ("overall", "collection", "combat", "gui", "pool_in", "pool_out"):
        subset = [r for r in paired if section in {"overall", r["group"], "pool_in" if r["in_rl_pool"] else "pool_out"}]
        n = len(subset) * len(ms)
        hits = sum(r[m] for r in subset for m in ms)
        metrics.append(dict(label=label, section=section, hits=hits, n=n, pct=round(100 * hits / n, 4)))
emit("mini_existing_all_summary.csv", metrics)
print([r for r in metrics if r["section"] == "overall"])
print("Script2Play All801 extra names", sorted(extra))

# Use the Player-1 release only for its lightweight protocol and scoring routines.
sys.path.insert(0, str(cache / "TencentARC/Player-1"))
from player1.evaluation.minestudio.minedojo_ported import load_compiled_manifest, load_minedojo_ported_suite
from player1.evaluation.minestudio.minedojo_ported.trials import materialize_minedojo_ported_trials
from player1.evaluation.minestudio.minedojo_ported.scorer import MineDojoPortedScorer

catalog = load_compiled_manifest()
suite = load_minedojo_ported_suite("minedojo-300")
trials = materialize_minedojo_ported_trials(catalog, task_ids=suite.task_ids, trials_per_task=8)
tasks = {t.task_id: t.task for t in trials}
assert len(catalog["tasks"]) == 1581 and len(tasks) == 300
assert len(trials) == len({t.rollout_id for t in trials}) == 2400
assert Counter(t["category"] for t in tasks.values()) == {"combat": 200, "harvest": 100}
assert all(t.max_decisions == 1000 for t in trials)
assert len({(t.world_seed, t.task_rng_seed) for t in trials}) == 2400
seed_fields = ["task_id", "category", "trial_index", "world_seed", "task_rng_seed", "max_decisions"]
emit("minedojo300_trial_plan.csv", [{k: getattr(t, k) for k in seed_fields} for t in trials])


def check(task):
    goal = task["target"]
    assert goal["baseline"] == "post_initialization"
    obj = goal["objects"][0].split(":")[-1]
    qty = int(goal["gte"])

    def info(n):
        if task["category"] == "combat":
            return {"kill_entity": {obj: n}}
        return {"inventory": {"0": {"type": obj, "quantity": n}}}

    scorer = MineDojoPortedScorer(task)
    initial = 4
    assert not scorer.reset(info(initial)).success
    assert not scorer.step(info(initial)).success
    assert not scorer.step(info(initial + qty - 1)).success
    assert scorer.step(info(initial + qty)).success
    return dict(task_id=task["task_id"], category=task["category"], object_tested=obj,
                required_delta=qty, synthetic_check="passed")


checks = [check(t) for t in tasks.values()]
emit("minedojo300_mock_checks.csv", checks)
print("Synthetic score checks passed", Counter(r["category"] for r in checks))

