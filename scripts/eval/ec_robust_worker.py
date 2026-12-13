"""Dedicated actor and acceptance checks for OpenHA difficulty evaluation."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import ec_all as ec
from ec_robust_plan import OUT, PRE, ROOT, MODELS, checkpoint, read, require, sha, write


def load(suite):
    require(suite in ("pilot","hard","middle"), "Invalid suite")
    receipt = read(PRE/"acceptance.json")
    require(receipt["accepted"] and os.environ["PYTHONHASHSEED"] == "0", "CPU acceptance")
    for path, digest in receipt["files"].items():
        require(sha(ROOT/path) == digest, f"Frozen file changed {path}")
    data = read(PRE/f"{suite}.json")
    require(data["suite"] == suite and data["trials_sha256"] == ec.signature(data["trials"]), "Plan changed")
    if suite != "pilot":
        decision = read(OUT/"decision.json")
        require(decision["selected"] == suite and decision["trial_digest"] == data["trials_sha256"]
                and decision["pilot_report"] == sha(OUT/"pilot"/"analysis.json"), "Difficulty not selected")
    return data


def verify_initial(t, info):
    ec.init_accept(t, info)
    if info.get("infra_error"):
        return None
    require(info["requested_init_summary"] == t["expected_init_summary"], "Reset summary mismatch")
    level = t["difficulty"]
    inv = info["requested_init_summary"]["inventory_spec"]
    require(inv["inventory_distraction_level"] == level, "Wrong applied difficulty")
    require(info["task_description"] == t["task_name"].replace(":"," ").replace("_"," "), "Unexpected hint")
    state = info["initial_state"]
    require(ec.signature(state) == info["initial_state_sha256"], "Bad observed state digest")
    slots = state["inventory"]
    filled = {i:v["type"] for i,v in slots.items() if v["type"] not in ("none", "air") and v["quantity"]>0}
    # The callback populates distraction slots before GUI opening and the warmup.
    # Distinguish a rejected configuration from an observed Java-side variation.
    tool = inv["init_inventory"] if t["report_group"] != "gui" else []
    return dict(occupied=len(filled), observed_distraction_lower_bound=len(filled)-len(inv["init_inventory"]),
                tool_slot=tool[0]["slot"] if tool else None,
                tool_matches=filled.get(str(tool[0]["slot"])) == tool[0]["type"] if tool else None,
                inventory_sha256=ec.signature(slots), level=level)


def worker(suite, model, rank):
    plan = load(suite)
    require(model in plan["models"] and 0 <= rank < ec.N_WORKERS, "Wrong worker assignment")
    require(os.environ["CUDA_VISIBLE_DEVICES"] == str(rank), "CUDA rank mismatch")
    require(checkpoint(model) == read(PRE/"models.json")["models"][model], "Checkpoint drift")
    folder = OUT/suite/model/f"worker{rank}"
    folder.mkdir(exist_ok=False)
    tag = f"rob_{suite}_{model}_{rank}"
    os.environ.update(MCVLA_ROBUST_LEVEL=plan["difficulty"], MCVLA_PAIRED_INIT="1",
        MCVLA_STRICT_EPISODE_BUDGET="1", MCVLA_INFRA_POLICY="exclude_group",
        MCVLA_HINT="", MCVLA_HISTORY="", MCVLA_DUMP_DIR="", MCVLA_SCHED="", MCVLA_SCHED_HINT="",
        MCVLA_FAULT_INJECTION_FILE="", MCVLA_INFRA_ATTEMPT_LOG=str(folder/"infra_attempts.jsonl"),
        GROW_MODEL=str(MODELS[model]), GROW_TOKENIZER=str(MODELS["GROW"]), MCVLA_RUN_TAG=tag,
        RAY_TMPDIR=f"/tmp/{tag}",
        JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=2 -XX:ParallelGCThreads=2 -XX:ConcGCThreads=1 -XX:CICompilerCount=2",
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", LP_NUM_THREADS="2")
    Path(os.environ["RAY_TMPDIR"]).mkdir(parents=True, exist_ok=True)
    os.chdir(ec.OPENHA)
    from mcvla.rl.grow_env import GrowMultiProcessEnv, grow_projection, _jsonable
    from mcvla.rl.grow_manager import GrowEnvironmentManager
    from ec_robust_env import worker_class
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from vllm import LLM
    proc = worker_class()

    class Assigned(GrowMultiProcessEnv):
        def __init__(self):
            self.env_num, self.group_n, self.is_train, self.sched = ec.N_ENVS, 1, False, None
            self.env_round, self.env_seed, self.env_reset_kwargs, self.assigned = {}, {}, {}, {}
            self._workers = []
            try:
                for slot in range(ec.N_ENVS):
                    self._workers.append(proc(slot))
            except BaseException:
                self.close()
                raise

        def reset_single(self, slot, env_kwargs=None):
            t = self.assigned[slot]
            return super().reset_single(slot, dict(task_name=t["task_name"], seed=t["reset_seed"], max_steps=600))

    selected = plan["trials"][rank::ec.N_WORKERS]
    tokenizer = AutoTokenizer.from_pretrained(MODELS[model], trust_remote_code=True)
    options = dict(model=str(MODELS[model]), tensor_parallel_size=1, trust_remote_code=True,
                   gpu_memory_utilization=.8, max_model_len=32768, enable_prefix_caching=False,
                   limit_mm_per_prompt={"image":1}, enforce_eager=True)
    engine = LLM(**options)
    write(folder/"engine.json", dict(model=model, options=options, utc=ec.stamp(), pid=os.getpid(),
          gpu=rank, suite=suite, level=plan["difficulty"], digest=plan["trials_sha256"]))
    envs = Assigned()
    try:
        manager = GrowEnvironmentManager(envs, grow_projection, OmegaConf.create({}))
        with (folder/"requests.jsonl").open("x") as requests, (folder/"initializations.jsonl").open("x") as initial:
            def record_initial(slot, t, info):
                obs = verify_initial(t, info)
                initial.write(json.dumps(_jsonable(dict(trial_id=t["trial_id"], attempt=info.get("eval_retry_count",0),
                                         observed=obs, info=info)), allow_nan=False)+"\n")
                initial.flush()

            def record_request(t, info, turn, item, params, output):
                expected = ec.sampling_kwargs(t, turn)
                require(all(getattr(params,k) == v for k,v in expected.items()), "Sampling protocol mismatch")
                size = list(item["multi_modal_data"]["image"].size)
                require(size == [640,360], "Unexpected visual input")
                row = dict(trial_id=t["trial_id"], attempt=info.get("eval_retry_count",0), turn=turn,
                      sampling_seed=params.seed, prompt_sha256=ec.signature(item["prompt"]),
                      prompt_token_ids=output.prompt_token_ids, output_token_ids=output.outputs[0].token_ids,
                      output_text=output.outputs[0].text, finish_reason=output.outputs[0].finish_reason,
                      image_size=size)
                requests.write(json.dumps(row,allow_nan=False)+"\n")
                requests.flush()

            with ThreadPoolExecutor(max_workers=ec.N_ENVS) as pool, (folder/"results.jsonl").open("x") as stream:
                completed = 0
                for start in range(0, len(selected), ec.N_ENVS):
                    require(shutil.disk_usage(ROOT).free/2**30 >= 1200, "Disk below 1200 GiB")
                    trials = selected[start:start+ec.N_ENVS]
                    envs.assigned = dict(enumerate(trials))
                    rows = ec.batch(manager, engine, tokenizer, trials, pool, record_request, record_initial)
                    for row in rows:
                        stream.write(json.dumps(_jsonable(dict(model_id=model, suite=suite, **row)),allow_nan=False)+"\n")
                    stream.flush()
                    completed += len(rows)
                    write(folder/"status.json", dict(model_id=model, worker=rank, completed=completed,
                          scheduled=len(selected), utc=ec.stamp()))
    finally:
        envs.close()
    write(folder/"complete.json", dict(model_id=model, worker=rank, episodes=len(selected), utc=ec.stamp(),
          results_sha256=sha(folder/"results.jsonl"), plan_sha256=sha(PRE/f"{suite}.json"),
          init_sha256=sha(folder/"initializations.jsonl")))


if __name__ == "__main__":
    suite, model, rank = sys.argv[1:]
    try:
        worker(suite, model, int(rank))
    except BaseException:
        write(OUT/suite/model/f"failure{rank}.json", dict(utc=ec.stamp(), error=traceback.format_exc()))
        raise
