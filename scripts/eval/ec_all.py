"""Manifest-driven OpenHA All evaluation, isolated from EC training.

--prepare is CPU-only. --worker requires a passed ec1 continuation gate and an
accepted CPU receipt. The phase-1 Minecraft core, prompt and action decoder are
reused; no training source or training process is modified by this module.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OPENHA = ROOT/'third_party/GROW/third_party/OpenHA'
MTRL = OPENHA/'CrossAgent/MTRL'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'third_party/GROW'), str(OPENHA), str(MTRL)]
AUDIT = ROOT/'outputs/eval/ec_phase2_all/preparation'
MANIFEST = ROOT/'configs/ec_openha_all_manifest.json'
MODELS = {'GROW': ROOT/'assets/models/GROW-b7d0a0b886b8',
          'e4': ROOT/'outputs/rl_runs/e4/hf/step_150',
          'ec0': ROOT/'outputs/sft/ec0_s6'}
N_TRIALS = 2394
N_WORKERS = 8
N_ENVS = 8


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def flatten(manifest):
    entries = manifest['entries']
    require(signature(entries) == manifest['entries_sha256'], 'Manifest hash mismatch')
    require(len(entries) == 798 and len({e['task_name'] for e in entries}) == 788,
            'Wrong All scope')
    require(len({e['record_id'] for e in entries}) == 798, 'Duplicate record ID')
    require(manifest['maximum_environment_steps'] == 600, 'Wrong step budget')
    trials = []
    for index, entry in enumerate(entries):
        require(entry['official_index_without_interact'] == index, 'Changed record ordering')
        require(not entry['task_name'].startswith('interact_block:'), 'Unapproved interact task')
        require(len(entry['episodes']) == 3, 'Wrong repeat budget')
        for repeat, episode in enumerate(entry['episodes']):
            require(episode['repeat_index'] == repeat, 'Wrong repeat index')
            require(episode['reset_seed'] == 1200000019+3*index+repeat, 'Reset seed mismatch')
            require(episode['inference_seed'] == 2000000019+3*index+repeat, 'Inference seed mismatch')
            trials.append({**{k: v for k, v in entry.items() if k != 'episodes'},
                           **episode, 'trial_index': len(trials)})
    require(len(trials) == N_TRIALS and len({t['trial_id'] for t in trials}) == N_TRIALS,
            'Missing/duplicate trial IDs')
    return trials


def request_seed(trial, turn):
    require(0 <= turn < 600, 'A trial exceeded its 600-action budget')
    # Disjoint streams across trials and turns; whole-episode retries replay it.
    return int(trial['inference_seed']) + N_TRIALS*turn


def sampling_kwargs(trial, turn):
    # The locked GROW public wrapper recipe, applied identically to all 3 models.
    return dict(temperature=1.0, top_p=.99, top_k=-1, max_tokens=1024,
                skip_special_tokens=False, seed=request_seed(trial, turn))


def policy_input(tokenizer, task_text, pixels):
    from PIL import Image
    from mcvla.rl.grow_io import grow_chat
    image = Image.fromarray(pixels.astype('uint8'), 'RGB')
    prompt = tokenizer.apply_chat_template(grow_chat(task_text), tokenize=False,
                                          add_generation_prompt=True)
    prompt = prompt.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
    return {'prompt': prompt, 'multi_modal_data': {'image': image}}


def init_accept(trial, info):
    if info.get('infra_error'):
        return
    require(info.get('paired_init') is True, 'Unpaired initialization')
    require(info.get('effective_reset_seed') == trial['reset_seed'] == info.get('callback_rng_seed'),
            'Actual reset RNG differs from manifest')
    require(info.get('task_name') == trial['task_name'], 'Wrong actual task')
    require(info.get('task_config_sha256') == trial['expected_task_config_sha256'],
            f"Actual initial task config differs from CPU replay: {trial['trial_id']} "
            f"expected={trial['expected_task_config_sha256']} "
            f"actual={info.get('task_config_sha256')}")
    require(not info.get('hinted') and not info.get('done_on_death_enabled'),
            'Hint/death behavior changed')
    require(len(info.get('initial_state_sha256', '')) == 64, 'Missing observed initialization')


def terminal_accept(trial, info):
    require(info.get('terminal_protocol_version') == 2, 'Wrong environment protocol')
    require(info.get('task_name') == trial['task_name'], 'Wrong terminal task')
    require(0 <= int(info.get('step_count', -1)) <= 600, 'Invalid action-step count')
    if info.get('infra_error'):
        require(info.get('eval_invalid') and info.get('eval_retry_count') == 1,
                'Environment error was not retried exactly once')
        require(not info.get('won') and info.get('error_reason'), 'Invalid error outcome')
    else:
        init_accept(trial, info)
        require(info.get('terminal_reason') in ('success', 'time_limit'),
                'Unexpected terminal reason')
        require(bool(info['won']) == (info['terminal_reason'] == 'success'), 'Success/terminal mismatch')
        require(info['won'] or info['step_count'] == 600, 'Incomplete non-infrastructure episode')


def check_source_files():
    receipt = json.loads((ROOT/'outputs/rl_runs/_launch/ec1_audit/launch_acceptance.json').read_text())
    for name, expected in receipt['files'].items():
        require(sha(ROOT/name) == expected, f'Frozen phase-1/ec1 source changed: {name}')


def prepare():
    """Compile every exact task/reset seed with official task dispatch, no envs."""
    # Official mine tasks choose tools from list(set(...)). Python hashing must
    # be fixed before this interpreter starts, just as it is for every worker.
    require(os.environ.get('PYTHONHASHSEED') == '0',
            'Run preparation with PYTHONHASHSEED=0 to match runtime task generation')
    require(not (AUDIT/'cpu_acceptance.json').exists(), 'Preserve existing CPU receipt')
    check_source_files()
    from mcvla.rl.paired_init import jsonable, signature as config_hash, requested_summary
    from openagents.envs.tasks.task_manager import gen_task_config
    import numpy as np
    trials = flatten(json.loads(MANIFEST.read_text()))
    previous = Path.cwd()
    try:
        os.chdir(OPENHA)
        for trial in trials:
            random.seed(trial['reset_seed']); np.random.seed(trial['reset_seed'] % 2**32)
            config = gen_task_config(trial['task_name'], difficulty='zero')
            require(config['seed'] == trial['world_seed'], 'Actual world seed differs')
            trial['expected_task_config_sha256'] = config_hash(config)
            trial['expected_initial_config'] = jsonable(config)
            trial['expected_init_summary'] = requested_summary(config)
            trial['warmup_steps'] = len(config['init_actions'])+1
    finally:
        os.chdir(previous)
    # Keep model recipe explicit: All's public-wrapper 1024 output cap differs
    # from the frozen development collector's 64. Do not silently mix the suites.
    plan = dict(created_utc=stamp(), python_hash_seed=0, models={k:str(v) for k,v in MODELS.items()},
                records_per_model=798, distinct_task_names=788, episodes_per_model=N_TRIALS,
                episodes_all_models=3*N_TRIALS, interact_tasks=0, maximum_environment_steps=600,
                workers=N_WORKERS, environments_per_worker=N_ENVS, tensor_parallel_size=1,
                sampling=sampling_kwargs(trials[0],0),
                request_seed_formula='trial.inference_seed + 2394 * zero_based_model_call',
                whole_episode_retry_limit=1, invalid_rule='union of final invalid trial_ids across models',
                max_model_len=32768, image_limit=1, model_history=0, action_chunk_len=4,
                response_cap_note='1024 (locked public GROW recipe); development evaluation remains64',
                manifest_sha256=sha(MANIFEST), trials_sha256=signature(trials), trials=trials)
    write(AUDIT/'plan.json',plan)
    from check_ec_all import run_checks
    try:
        os.chdir(OPENHA)  # Official prompt assets are opened relative to this root.
        tests = run_checks(trials)
    finally:
        os.chdir(previous)
    write(AUDIT/'cpu_acceptance.json',dict(accepted=True,utc=stamp(),python_hash_seed=0,tests=tests,
          files={str(p.relative_to(ROOT)):sha(p) for p in
                 (Path(__file__).resolve(),ROOT/'scripts/eval/check_ec_all.py',AUDIT/'plan.json')},
          runtime_verified=False, GPU_environment_episodes=0,
          remaining='First real scheduled All trials must pass runtime protocol acceptance',
          disk_free_GiB=round(shutil.disk_usage(ROOT).free/2**30,1)))
    print(json.dumps({k:v for k,v in plan.items() if k!='trials'},indent=2),flush=True)


def batch(manager, engine, tokenizer, trials, pool, record_request, record_initial):
    """Exercise only valid active slots. One full reset retry, never step retry."""
    from vllm import SamplingParams
    observations, infos, calls, actions_invalid = {}, {}, {}, {}
    starts={slot:time.monotonic() for slot in range(len(trials))}

    def reset(slot):
        return manager.reset_one(slot)

    for slot, (view, info) in zip(range(len(trials)), pool.map(reset, range(len(trials)))):
        observations[slot], infos[slot] = view, info
        calls[slot], actions_invalid[slot] = 0, 0
        record_initial(slot, trials[slot], info)
        init_accept(trials[slot],info)
    active = set(range(len(trials)))
    while active:
        # Failed slots are removed before constructing ANY model request.
        for slot in list(sorted(active)):
            info = infos[slot]
            if not info.get('infra_error'):
                continue
            if info.get('eval_retry_count',0) == 0:
                observations[slot],infos[slot] = manager.retry_episode(slot)
                calls[slot], actions_invalid[slot] = 0, 0
                record_initial(slot,trials[slot],infos[slot])
                init_accept(trials[slot],infos[slot])
            if infos[slot].get('eval_invalid'):
                active.remove(slot)
        if not active:
            break
        slots = sorted(active)
        inputs = [policy_input(tokenizer, infos[s]['task_description'],
                               observations[s]['image'][0]) for s in slots]
        parameters = [SamplingParams(**sampling_kwargs(trials[s],calls[s])) for s in slots]
        outputs = engine.generate(inputs,parameters,use_tqdm=False)
        require(len(outputs)==len(slots),'Inference omitted a request')
        for slot, item, params, output in zip(slots, inputs, parameters, outputs):
            require(len(output.outputs)==1,'Unexpected sampling multiplicity')
            record_request(trials[slot], infos[slot], calls[slot], item, params, output)
            calls[slot] += 1
        def step(pair):
            slot, output = pair
            return manager.step_one(slot, output.outputs[0].text)
        for slot, result in zip(slots,pool.map(step,zip(slots,outputs))):
            view,reward,done,info=result
            observations[slot],infos[slot]=view,info
            actions_invalid[slot] += int(not bool(info.get('is_action_valid')))
            if bool(done) and not info.get('infra_error'):
                active.remove(slot)
    results=[]
    for slot, trial in enumerate(trials):
        info=infos[slot]
        terminal_accept(trial,info)
        results.append(dict(trial_id=trial['trial_id'],record_id=trial['record_id'],
            trial_index=trial['trial_index'],repeat_index=trial['repeat_index'],
            task=trial['task_name'],reset_seed=trial['reset_seed'],inference_seed=trial['inference_seed'],
            report_group=trial['report_group'],report_category=trial['report_category'],
            seen_in_current_rl_pool=trial['seen_in_current_rl_pool'],
            source_family=trial['source_family'],actual_dispatch_family=trial['actual_dispatch_family'],
            status='invalid' if info.get('eval_invalid') else 'complete',
            success=bool(info.get('won')),environment_action_steps=int(info['step_count']),
            warmup_steps_per_attempt=trial['warmup_steps'],inference_calls=calls[slot],
            invalid_action_calls=actions_invalid[slot],wall_seconds=time.monotonic()-starts[slot],
            attempt_count=1+int(info.get('eval_retry_count',0)),final_info=deepcopy(info)))
    return results


def worker(model, rank):
    """One GPU and eight MC processes. Called by the separate All launcher."""
    gate=ROOT/'outputs/rl_runs/_launch/ec1_audit/continuation_gate.json'
    require(gate.exists() and json.loads(gate.read_text())['continue'], 'ec1 continuation gate not passed')
    accepted=json.loads((AUDIT/'cpu_acceptance.json').read_text())
    require(accepted['accepted'],'CPU acceptance missing')
    for path,digest in accepted['files'].items():
        require(sha(ROOT/path)==digest,f'All prepared source changed: {path}')
    plan=json.loads((AUDIT/'plan.json').read_text())
    require(plan.get('python_hash_seed') == 0 and accepted.get('python_hash_seed') == 0,
            'CPU preparation did not fix the runtime Python hash seed')
    require(signature(plan['trials'])==plan['trials_sha256'],'All schedule changed')
    require(model in MODELS and 0<=rank<N_WORKERS,'Invalid model/rank')
    require(len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))==1
            and os.environ.get('CUDA_VISIBLE_DEVICES','')!='','Worker must own one GPU')
    require(os.environ.get('PYTHONHASHSEED')=='0','Need deterministic Python hashing')
    out=ROOT/f'outputs/eval/ec_phase2_all/{model}/worker{rank}'
    require(not out.exists(),f'Preserve existing evaluation: {out}')
    out.mkdir(parents=True)
    os.environ.update(MCVLA_PAIRED_INIT='1',MCVLA_STRICT_EPISODE_BUDGET='1',
        MCVLA_INFRA_POLICY='exclude_group',MCVLA_HINT='',MCVLA_HISTORY='',MCVLA_DUMP_DIR='',
        MCVLA_SCHED='',MCVLA_SCHED_HINT='',MCVLA_FAULT_INJECTION_FILE='',
        MCVLA_INFRA_ATTEMPT_LOG=str(out/'infra_attempts.jsonl'),
        GROW_MODEL=str(MODELS[model]),GROW_TOKENIZER=str(MODELS['GROW']),
        MCVLA_RUN_TAG=f'eca_{model}_{rank}',RAY_TMPDIR=f'/tmp/eca_{model}_{rank}',
        JAVA_TOOL_OPTIONS='-XX:ActiveProcessorCount=2 -XX:ParallelGCThreads=2 -XX:ConcGCThreads=1 -XX:CICompilerCount=2',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',LP_NUM_THREADS='2')
    Path(os.environ['RAY_TMPDIR']).mkdir(parents=True,exist_ok=True)
    os.chdir(OPENHA)
    from mcvla.rl.grow_env import GrowMultiProcessEnv,ProcWorker,grow_projection,_jsonable
    from mcvla.rl.grow_manager import GrowEnvironmentManager
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from vllm import LLM
    class AssignedEnvs(GrowMultiProcessEnv):
        def __init__(self):
            # No Ray cluster and no training model/optimizer. Core/protocol
            # functions below are the unchanged, phase-1 accepted implementations.
            self.env_num=N_ENVS; self.group_n=1; self.is_train=False; self.sched=None
            self.env_round={}; self.env_seed={}; self.env_reset_kwargs={}; self.assigned={}
            self._workers=[]
            try:
                for i in range(N_ENVS):
                    self._workers.append(ProcWorker(i))
            except BaseException:
                self.close()
                raise
        def reset_single(self,slot,env_kwargs=None):
            t=self.assigned[slot]
            return super().reset_single(slot,dict(task_name=t['task_name'],
                seed=t['reset_seed'],max_steps=600))
    tokenizer=AutoTokenizer.from_pretrained(MODELS[model],trust_remote_code=True)
    engine=LLM(model=str(MODELS[model]),tensor_parallel_size=1,trust_remote_code=True,
        gpu_memory_utilization=.8,max_model_len=32768,enable_prefix_caching=False,
        limit_mm_per_prompt={'image':1},enforce_eager=True)
    envs=AssignedEnvs()
    manager=GrowEnvironmentManager(envs,grow_projection,OmegaConf.create({}))
    selected=plan['trials'][rank::N_WORKERS]
    try:
        with (out/'requests.jsonl').open('x') as requests, (out/'initializations.jsonl').open('x') as initial:
            def record_initial(slot,trial,info):
                initial.write(json.dumps(_jsonable(dict(trial_id=trial['trial_id'],
                    attempt=info.get('eval_retry_count',0),info=info)),allow_nan=False)+'\n')
                initial.flush()
            def record_request(trial,info,turn,item,params,output):
                require(params.seed==request_seed(trial,turn),'Request seed was lost')
                row=dict(trial_id=trial['trial_id'],attempt=info.get('eval_retry_count',0),
                    turn=turn,sampling_seed=params.seed,prompt_sha256=signature(item['prompt']),
                    prompt_token_ids=output.prompt_token_ids,output_token_ids=output.outputs[0].token_ids,
                    output_text=output.outputs[0].text,finish_reason=output.outputs[0].finish_reason,
                    image_size=list(item['multi_modal_data']['image'].size))
                requests.write(json.dumps(row,allow_nan=False)+'\n'); requests.flush()
            with ThreadPoolExecutor(max_workers=N_ENVS) as pool, (out/'results.jsonl').open('x') as stream:
                completed=0
                for start in range(0,len(selected),N_ENVS):
                    require(shutil.disk_usage(ROOT).free/2**30>=1200,'Disk below1200GiB')
                    trials=selected[start:start+N_ENVS]
                    envs.assigned=dict(enumerate(trials))
                    rows=batch(manager,engine,tokenizer,trials,pool,record_request,record_initial)
                    for row in rows:
                        stream.write(json.dumps(_jsonable(dict(model_id=model,**row)),allow_nan=False)+'\n')
                    stream.flush(); completed+=len(rows)
                    write(out/'status.json',dict(model_id=model,worker=rank,completed=completed,
                        scheduled=len(selected),utc=stamp(),disk_free_GiB=shutil.disk_usage(ROOT).free/2**30))
    finally:
        envs.close()
    write(out/'complete.json',dict(model_id=model,worker=rank,episodes=len(selected),utc=stamp(),
          results_sha256=sha(out/'results.jsonl'),plan_sha256=sha(AUDIT/'plan.json')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--worker',action='store_true')
    parser.add_argument('--model',choices=tuple(MODELS))
    parser.add_argument('--rank',type=int)
    args=parser.parse_args()
    if args.prepare:
        prepare()
    else:
        def stop(signum, frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            worker(args.model,args.rank)
        except BaseException as exc:
            # A CUDA backend can keep Python alive after an uncaught exception.
            # Let the controller notice failure without waiting for process exit.
            write(ROOT/f'outputs/eval/ec_phase2_all/{args.model}/worker{args.rank}/failure.json',
                  dict(utc=stamp(),error=repr(exc)))
            raise


if __name__=='__main__':
    main()
