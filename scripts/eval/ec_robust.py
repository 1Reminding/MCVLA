"""Single-use, serial eight-GPU OpenHA pilot and conditional full evaluation."""
from fractions import Fraction
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from ec_robust_plan import (ROOT, OUT, PRE, MODELS, PILOT, QUOTAS, ec, base,
                           read, require, sha, write, checkpoint, pilot_records)
from ec_robust_report import select, rows_for, summarize, metrics, table
from ec_robust_worker import load, verify_initial


def preflight():
    require(os.environ["PYTHONHASHSEED"] == "0" and not (PRE/"acceptance.json").exists(), "CPU receipt")
    p = read(PRE/"plans.json")
    files = p["files"]
    for path,digest in files.items():
        require(sha(ROOT/path)==digest, f"Changed input {path}")
    zero = base.frozen_check()
    require(ec.N_WORKERS == ec.N_ENVS == 8 and ec.N_TRIALS == 2394, "Parallelism or budget drift")
    require(ec.sampling_kwargs(zero["trials"][0],0) == p["recipe"]["sampling"], "Sampling drift")
    models = read(PRE/"models.json")["models"]
    for m in MODELS:
        require(checkpoint(m)==models[m], f"Model drift {m}")
    for suite, manifest in p["suites"].items():
        plan = read(PRE/f"{suite}.json")
        trials = plan["trials"]
        pilot = suite=="pilot"
        require(len(trials) == (150 if pilot else 2394) and plan["models"] == (PILOT if pilot else list(MODELS))
                and plan["difficulty"] == ("hard" if pilot else suite), "Wrong coverage")
        require(ec.signature(trials) == manifest["trials_sha256"] == plan["trials_sha256"], "Trial hash")
        indices = pilot_records(zero["trials"]) if pilot else list(range(798))
        for i,t in enumerate(trials):
            orig = zero["trials"][indices[i//3]*3+i%3]
            require(t["record_id"] == orig["record_id"] and t["task_name"] == orig["task_name"]
                    and t["repeat_index"] == i%3 and t["trial_index"] == i, "Changed order")
            require(t["reset_seed"] == (1210000019 if pilot else 1200000019)+i
                    and t["inference_seed"] == (2010000019 if pilot else 2000000019)+i,
                    "Wrong seeds")
            require(t["expected_init_summary"]["inventory_spec"]["inventory_distraction_level"] == plan["difficulty"]
                    and ec.signature(t["expected_initial_config"]) == t["expected_task_config_sha256"], "Init drift")
        require(len(set(t["trial_id"] for t in trials)) == len(trials), "Duplicate trial")
    tests = {}
    for a,b,expected in [(19,19,"middle"),(20,19,"hard"),(19,20,"hard"),(21,21,"hard")]:
        tests[f"{a}_{b}"] = select(dict(GROW=Fraction(a,100), e4=Fraction(b,100)))
        require(tests[f"{a}_{b}"] == expected, "20% decision boundary")
    old, invalid = metrics.common_cohort({m:rows_for(base.BASE,zero,m,True) for m in MODELS})
    reproduced = {m:v["macro_ASR"] for m,v in table(old).items()}
    published = read(base.control("ecL")/"analysis.json")["models"]
    for m in MODELS:
        require(abs(reproduced[m]-published[m]["all"]["macro_ASR"]) < 1e-10, "Zero analysis mismatch")
    src = ROOT/"scripts/eval"
    assets = ec.OPENHA/"openagents/assets"
    frozen = [*src.glob("ec_robust*.py"), src/"ec_all.py",src/"run_ec_all_extension.py",
              src/"analyze_ec_all.py",ROOT/"scripts/env.sh",PRE/"plans.json",
              *[ROOT/"src/mcvla/rl"/name for name in ("grow_env.py","grow_manager.py","grow_io.py",
                                                       "paired_init.py","infra_policy.py")],
              *(ec.OPENHA/"openagents/envs/tasks").glob("*.py"),
              *(ec.OPENHA/"openagents/envs/callbacks").glob("*.py"), *assets.glob("*.json"),
              *(assets/"spawns").glob("*.json")]
    files.update({str(f.relative_to(ROOT)):sha(f) for f in frozen})
    write(PRE/"acceptance.json",dict(accepted=True,utc=ec.stamp(),files=files,decision_tests=tests,
        zero_reproduced=reproduced, zero_mask=invalid, quotas=QUOTAS, extra_episodes=0,
        planned=2*150+6*2394, first_batch_required=True))
    print("CPU acceptance passed", reproduced, tests, flush=True)


def prefix(path, limit):
    if not path.exists():
        return []
    rows = []
    with path.open() as stream:
        for _ in range(limit):
            line = stream.readline()
            if not line.endswith("\n"):
                break
            rows.append(json.loads(line))
    return rows


def check_started(path, plan, model):
    if (path/"first_batch.json").exists():
        return
    obs, done, sampled = [], [], 0
    for rank in range(8):
        w = path/f"worker{rank}"
        trials = {t["trial_id"]:t for t in plan["trials"][rank::8][:8]}
        init = prefix(w/"initializations.jsonl",8)
        req = prefix(w/"requests.jsonl",8)
        if len(init)<8 or not req:
            return
        require([i["trial_id"] for i in init] == list(trials), "First allocation drift")
        engine = read(w/"engine.json")
        require(engine["gpu"] == rank and engine["model"] == model and
                engine["options"]["model"] == str(MODELS[model]) and
                engine["digest"] == plan["trials_sha256"] and engine["level"] == plan["difficulty"],
                "Engine identity")
        for row in init:
            actual = verify_initial(trials[row["trial_id"]],row["info"])
            if actual is not None:
                obs.append(actual)
        for r in req:
            t = trials[r["trial_id"]]
            require(r["sampling_seed"] == ec.request_seed(t,r["turn"]) and r["image_size"] == [640,360]
                    and len(r["prompt_token_ids"])>0 and 0<len(r["output_token_ids"])<=1024, "Bad prompt or response")
            sampled += 1
        for r in prefix(w/"results.jsonl",8):
            ec.terminal_accept(trials[r["trial_id"]], r["final_info"])
            done.append(r)
    require(obs and max(v["occupied"] for v in obs) >= (16 if plan["difficulty"]=="hard" else 7),
            "No observed inventory perturbation")
    tools = [v for v in obs if v["tool_matches"] is not None]
    receipt = dict(utc=ec.stamp(), suite=plan["suite"], level=plan["difficulty"], model=model,
                   gpus=8, assigned=64, verified_valid_starts=len(obs), requests_checked=sampled,
                   occupied_slots=[min(v["occupied"] for v in obs),max(v["occupied"] for v in obs)],
                   tools_checked=len(tools), tools_matched=sum(v["tool_matches"] for v in tools),
                   nonzero_tools=sum(v["tool_slot"]!=0 for v in tools), completed=len(done),
                   invalid=sum(r["status"]=="invalid" for r in done), extra_episodes=0)
    if not (path/"startup.json").exists():
        write(path/"startup.json",receipt)
    if len(done)==64:
        require(any(r["status"]=="complete" for r in done),"No valid results")
        write(path/"first_batch.json",receipt)


def guard_gpus():
    for _ in range(12):
        gpu = subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
                                      "--format=csv,noheader,nounits"],text=True).splitlines()
        if len(gpu)==8 and all(int(s.split(",")[1])<500 and int(s.split(",")[2])<5 for s in gpu):
            return gpu
        time.sleep(5)
    raise RuntimeError(f"GPUs occupied {gpu}")


def run_model(suite, model):
    plan = load(suite)
    path = OUT/suite/model
    require(not path.exists() and model in plan["models"], "Refuse to overwrite existing runs")
    gpu = guard_gpus()
    require(shutil.disk_usage(ROOT).free/2**30 >= 1200, "Disk low")
    path.mkdir(parents=True)
    start = time.monotonic()
    write(path/"start.json",dict(utc=ec.stamp(),gpu=gpu,model=model,path=str(MODELS[model]),
         sha256=sha(PRE/f"{suite}.json"),episodes=plan["episodes_per_model"]))
    children = []
    try:
        for rank in range(8):
            with (path/f"worker{rank}.log").open("x") as log:
                p = subprocess.Popen([sys.executable,"-u","scripts/eval/ec_robust_worker.py",suite,model,str(rank)],
                        cwd=ROOT,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(rank)},
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children.append(p)
        while True:
            codes = {p.pid:p.poll() for p in children}
            require(not list(path.glob("failure*.json")) and all(v in (None,0) for v in codes.values()),
                    f"Worker failure {codes}")
            require(shutil.disk_usage(ROOT).free/2**30 >= 1200, "Disk low")
            check_started(path, plan,model)
            count = sum(read(p)["completed"] for p in path.glob("worker*/status.json"))
            status = dict(utc=ec.stamp(),suite=suite,model=model,completed=count,scheduled=plan["episodes_per_model"],
                children=codes,engines=len(list(path.glob("worker*/engine.json"))),phase="running",
                accepted_first_batch=(path/"first_batch.json").exists(), wall_seconds=time.monotonic()-start)
            write(OUT/"status.json",status)
            if all(v==0 for v in codes.values()):
                break
            time.sleep(10)
        require((path/"first_batch.json").is_file(), "Startup not verified")
        rows = rows_for(OUT/suite,plan,model)
        require(count==plan["episodes_per_model"]==len(rows),"Incomplete run")
        status.update(phase="model_complete",invalid=sum(r["status"]=="invalid" for r in rows.values()),
                      retries=sum(r["attempt_count"]-1 for r in rows.values()),
                      reserved_GPU_hours=status["wall_seconds"]*8/3600)
        write(path/"complete.json",status)
        print("model complete",suite,model,status,flush=True)
        return rows
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=90)
            except subprocess.TimeoutExpired:
                if p.poll() is None:
                    p.kill()
                p.wait()


def queue():
    with (base.BASE/"control/lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/"process.json").exists(), "Already launched")
        pilot = load("pilot")
        start = time.monotonic()
        write(OUT/"process.json",dict(pid=os.getpid(),utc=ec.stamp(),phase="pilot",acceptance=sha(PRE/"acceptance.json"),
              proc_start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19]))
        def stop(signum, frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            sample = {m:run_model("pilot",m) for m in PILOT}
            report = summarize("pilot",pilot,sample)
            level = report["selected"]
            decision = dict(utc=ec.stamp(), exact_macro=report["exact_macro"], selected=level,
                            pilot_report=sha(OUT/"pilot/analysis.json"),
                            trial_digest=read(PRE/"plans.json")["suites"][level]["trials_sha256"])
            write(OUT/"decision.json",decision)
            print("difficulty decision",decision,flush=True)
            plan = load(level)
            data = {m:run_model(level,m) for m in MODELS}
            summarize(level,plan,data)
            elapsed = time.monotonic()-start
            write(OUT/"complete.json",dict(utc=ec.stamp(),phase="robustness_complete",level=level,
                wall_seconds=elapsed, reserved_GPU_hours=8*elapsed/3600, planned=14664,
                pilot=300,formal=14364,models=list(MODELS),other_suites={"Mini":"skipped","Bench":"pending_configs"}))
            write(OUT/"status.json",read(OUT/"complete.json"))
        except BaseException:
            failure = dict(utc=ec.stamp(),phase="stopped",error=traceback.format_exc())
            if (OUT/"status.json").exists():
                failure["last"] = read(OUT/"status.json")
            write(OUT/"failure.json",failure)
            write(OUT/"status.json",failure)
            raise


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        preflight()
    elif sys.argv[1:] == ["run"]:
        queue()
    else:
        raise SystemExit("prepare | run")
