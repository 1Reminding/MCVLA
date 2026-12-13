"""Audit real first-batch telemetry, including whole-episode retries.

The original environment manager records the retry index after the first step.
Use the reset order and the zero-based turn to disambiguate the first request.
Never modify a worker log or include a failed attempt as an extra episode.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"eval"))
import ec_all as ec

ROOT = ec.ROOT/"outputs/eval/ec_robust_20261213"


def records(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def audit(suite, model):
    out = ROOT/suite/model
    plan = json.loads((ROOT/f"preparation/{suite}.json").read_text())
    ec.require(model in plan["models"], "Unscheduled checkpoint")
    checks, failures = {}, []
    for rank in range(8):
        folder = out/f"worker{rank}"
        expected = {t["trial_id"]:t for t in plan["trials"][rank:64:8]}
        resets = defaultdict(list)
        for r in records(folder/"initializations.jsonl"):
            if r["trial_id"] in expected:
                resets[r["trial_id"]].append(r["info"])
        attempts = defaultdict(list)
        for r in records(folder/"infra_attempts.jsonl"):
            attempts[r["seed"]].append(r)
        counts = defaultdict(list)
        for req in records(folder/"requests.jsonl"):
            tid = req["trial_id"]
            if tid not in expected:
                break
            if req["turn"]==0:
                counts[tid].append(0)
            t = expected[tid]
            ec.require(req["turn"]==counts[tid][-1] and req["sampling_seed"]==ec.request_seed(t,req["turn"]),
                       "Unexpected model-call sequence")
            ec.require(req["image_size"]==[640,360] and 0<len(req["output_token_ids"])<=1024, "I/O mismatch")
            counts[tid][-1] += 1
        for r in records(folder/"results.jsonl"):
            tid = r["trial_id"]
            if tid not in expected:
                break
            t = expected[tid]
            info = r["final_info"]
            ec.terminal_accept(t,info)
            history = attempts[t["reset_seed"]]
            ec.require(len(resets[tid])==r["attempt_count"]==1+len(history)<=2, "Retry ledger mismatch")
            observed = []
            for reset in resets[tid]:
                ec.init_accept(t,reset)
                if not reset.get("infra_error"):
                    observed.append(reset["initial_state_sha256"])
            ec.require(len(observed)==len(counts[tid]), "Missing or extra request stream")
            if r["status"]=="complete":
                ec.require(r["inference_calls"]==counts[tid][-1], "Terminal request count")
                ec.require(0<r["environment_action_steps"]<=4*r["inference_calls"], "Action budget")
            if history:
                failures.append(dict(rank=rank, trial_id=tid, reset_seed=t["reset_seed"], task=t["task_name"],
                    before_retry_steps=history[0]["steps"], rebuilt=history[0].get("worker_rebuilt"),
                    observed_state_hashes=observed, calls_by_valid_reset=counts[tid], final=r["status"]))
            ec.require(tid not in checks and r["model_id"]==model, "Output pairing error")
            checks[tid] = dict(terminal=info["terminal_reason"], steps=r["environment_action_steps"],
                               calls=sum(counts[tid]), invalid_actions=r["invalid_action_calls"])
    ec.require(len(checks)==64, f"First batch pending ({len(checks)}/64)")
    receipt = dict(utc=ec.stamp(), suite=suite, model=model, checked=len(checks), retries=failures,
                   requests=sum(x["calls"] for x in checks.values()),
                   invalid_actions_final_attempt=sum(x["invalid_actions"] for x in checks.values()),
                   terminal=Counter(x["terminal"] for x in checks.values()),
                   time_limit_steps=sorted({x["steps"] for x in checks.values() if x["terminal"]=="time_limit"}))
    print(json.dumps(receipt,indent=2))
    target = out/"first_batch_audit.json"
    if not target.exists():
        ec.write(target,receipt)
    else:
        prior = json.loads(target.read_text())
        ec.require(dict(receipt,utc=prior["utc"])==prior, "Existing receipt differs")


if __name__=="__main__":
    audit(*sys.argv[1:])
