"""Bounded independent witch diagnostics; never changes training tasks or actions.

source scripts/env.sh; export PATH="$PWD/.venv-rl/bin:$PATH"
CUDA_VISIBLE_DEVICES='' python scripts/audit/reproduce_ec_witch.py --mode noop --out DIR
CUDA_VISIBLE_DEVICES=0 python scripts/audit/reproduce_ec_witch.py --mode grow grow-unpaired --out DIR

All modes use kill_entity:witch, reset seed 700027, default respawn semantics,
and 600 environment steps. The separate book-use mode executes one use action
then no-ops as a CPU-only causal control. Each episode has its own process and Java logdir.
GROW modes share a single local vLLM engine; all model actions remain unmodified.
The initial-state hashes audit reproducibility, not pixel/Java determinism.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from multiprocessing.connection import Client, Listener

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
TASK = 'kill_entity:witch'
sys.path.insert(0, str(ROOT/'src'))


def utc():
    return datetime.now(timezone.utc).isoformat()


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, 'tolist'):
        return jsonable(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def save(path, value):
    Path(path).write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2)+'\n')


def worker(args):
    """Only this disposable process imports/owns Minecraft; it never loads CUDA."""
    out = Path(args.out)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['MCVLA_PAIRED_INIT'] = '0' if args.worker_mode == 'grow-unpaired' else '1'
    os.environ['MCVLA_STRICT_EPISODE_BUDGET'] = '0'
    os.environ['MCVLA_INFRA_POLICY'] = ''
    os.environ['MCVLA_HINT'] = ''
    os.environ['MCVLA_HISTORY'] = ''
    os.environ['MALMO_MINECRAFT_OUTPUT_LOGDIR'] = str(out/'java')
    for key in ('MCVLA_DUMP_DIR', 'MCVLA_EPISODE_LOG', 'MCVLA_INFRA_GROUP_LOG',
                'MCVLA_INFRA_INJECT', 'MCVLA_FAULT_INJECT', 'MCVLA_FAULT_INJECTION_FILE'):
        os.environ.pop(key, None)
    os.chdir(os.environ['OPENHA_ROOT'])
    from PIL import Image
    from minestudio.simulator import MinecraftSim
    from mcvla.rl.grow_env import GrowEnvCore, _nonzero_stats
    from mcvla.rl.paired_init import signature, requested_summary, observed_summary
    conn = Client(args.address, family='AF_UNIX', authkey=bytes.fromhex(os.environ.pop('EC_DIAG_AUTH')))
    core = GrowEnvCore(0)
    state = {'phase': 'initialization', 'call': 0, 'play_step': 0, 'turn': 0, 'last_info': {}}
    frames = out/'frames'
    frames.mkdir()
    stream = (out/'steps.jsonl').open('w', buffering=1)
    original_step = MinecraftSim.step
    original_make_env = core._make_env
    def audited_make_env(config):
        requested = dict(task_config=config, task_config_sha256=signature(config),
                         requested_init_summary=requested_summary(config), reset_attempt=core.reset_attempt)
        save(out/f'requested_initialization_attempt{core.reset_attempt}.json', requested)
        state['requested'] = json.loads((out/f'requested_initialization_attempt{core.reset_attempt}.json').read_text())
        return original_make_env(config)
    core._make_env = audited_make_env

    def event(data):
        stream.write(json.dumps(jsonable(dict(utc=utc(), **data)), ensure_ascii=False)+'\n')

    def traced_step(sim, action):
        state['call'] += 1
        play = state['phase'] == 'play'
        if play:
            state['play_step'] += 1
        identity = dict(call=state['call'], phase=state['phase'], step=state['play_step'], turn=state['turn'])
        event(dict(event='step_begin', **identity, action=jsonable(action)))
        started = time.monotonic()
        try:
            result = original_step(sim, action)
            obs, reward, terminated, truncated, info = result
            state['last_info'] = info
            record = dict(event='step_end', **identity, elapsed_sec=time.monotonic()-started,
                reward=reward, terminated=terminated, truncated=truncated,
                health=info.get('health'), deaths=(info.get('custom') or {}).get('deaths'),
                isGuiOpen=bool(info.get('isGuiOpen', info.get('is_gui_open', False))),
                player_pos=info.get('player_pos'), inventory=info.get('inventory'),
                equipped_items=info.get('equipped_items'), mobs=info.get('mobs'),
                stats_nonzero=_nonzero_stats(info), error=info.get('error'))
            event(record)
            if info.get('pov') is not None:
                Image.fromarray(info['pov']).save(frames/f"{state['call']:04d}_{state['phase']}_{state['play_step']:04d}.jpg", quality=80)
            if 'error' in info:
                raise RuntimeError(f"Environment info.error: {info['error']}")
            for key, value in (('health', info.get('health')), ('deaths', (info.get('custom') or {}).get('deaths'))):
                if value is not None and not math.isfinite(float(value)):
                    raise RuntimeError(f'Nonfinite {key}: {value}')
            return result
        except Exception as exc:
            event(dict(event='step_error', **identity, elapsed_sec=time.monotonic()-started,
                       error=repr(exc), traceback=traceback.format_exc()))
            raise
    MinecraftSim.step = traced_step
    try:
        conn.send((True, 'ready'))
        while True:
            name, payload = conn.recv()
            try:
                if name == 'reset':
                    obs, info = core.reset(dict(task_name=TASK, seed=args.seed, max_steps=args.max_steps,
                                                split='diagnostic', round=7, train_seq=0, reset_jitter=0))
                    initial = observed_summary(state['last_info'], TASK)
                    init = dict(task=TASK, assigned_seed=args.seed, effective_reset_seed=core.effective_reset_seed,
                        reset_attempt=core.reset_attempt, paired_init=core.paired_init,
                        done_on_death_enabled=core.done_on_death_enabled, max_steps=core.max_steps,
                        task_config=state['requested']['task_config'], task_config_sha256=state['requested']['task_config_sha256'],
                        requested_init_summary=state['requested']['requested_init_summary'], initial_state=initial,
                        initial_state_sha256=signature(initial), core_reset_info=info)
                    save(out/'initialization.json', init)
                    assert os.environ.get('PYTHONHASHSEED') == '0', 'Protocol requires fixed Python hash seed'
                    assert core.effective_reset_seed == args.seed, 'Assigned seed changed during reset'
                    assert not core.done_on_death_enabled, 'Death terminal handler must remain disabled'
                    assert core.max_steps == 600, 'Diagnostic protocol requires 600 environment steps'
                    state['phase'] = 'play'
                    conn.send((True, (obs, info)))
                elif name == 'step':
                    state['turn'] += 1
                    if args.worker_mode == 'book-use' and state['turn'] == 1:
                        controlled = dict(core.noop)
                        controlled['use'] = 1
                        payload = dict(env_actions=[controlled], valid=True,
                                       thought='Controlled diagnostic: one use action, then only no-ops')
                    event(dict(event='model_turn', turn=state['turn'], response=payload.get('thought'),
                               action_valid=payload.get('valid'), env_actions=payload.get('env_actions'),
                               diagnostic_inference=payload.get('diagnostic_inference')))
                    conn.send((True, core.step(payload)))
                elif name == 'close':
                    core.close()
                    conn.send((True, True))
                    break
                else:
                    raise ValueError(name)
            except Exception as exc:
                conn.send((False, dict(error=repr(exc), traceback=traceback.format_exc(),
                                      phase=state['phase'], attempted_step=state['play_step'], turn=state['turn'])))
                break
    finally:
        core.close()
        stream.close()
        conn.close()


def stop_owned_processes(proc, tag):
    """Only terminate the trial's processes, including Java's separate session."""
    import psutil
    for process in psutil.process_iter(['pid']):
        try:
            if process.environ().get('MCVLA_RUN_TAG') == tag:
                process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def load_policy(args):
    os.chdir(os.environ['OPENHA_ROOT'])
    from mcvla.rl.grow_io import GrowActionDecoder
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    decoder = GrowActionDecoder(args.model)
    if args.backend == 'transformers-cpu':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('transformers-cpu requires CUDA_VISIBLE_DEVICES to be empty')
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)
        processor = AutoProcessor.from_pretrained(args.model)
        llm = Qwen2VLForConditionalGeneration.from_pretrained(args.model,
            torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation='sdpa').eval()
        if next(llm.parameters()).device.type != 'cpu':
            raise ValueError('CPU diagnostic unexpectedly loaded weights on a non-CPU device')
        return dict(backend=args.backend, llm=llm, tokenizer=tokenizer,
                    decoder=decoder, processor=processor, cpu_threads=args.cpu_threads)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=1, dtype='bfloat16', trust_remote_code=True,
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=2048,
              max_num_seqs=1, enforce_eager=True, enable_prefix_caching=False,
              limit_mm_per_prompt={'image':1})
    return dict(backend=args.backend, llm=llm, tokenizer=tokenizer, decoder=decoder, SamplingParams=SamplingParams)


def infer_policy(model, observation, seed):
    from PIL import Image
    from mcvla.rl.grow_io import GROW_SYSTEM
    image = Image.fromarray(observation)
    chat = [{'role':'system','content':GROW_SYSTEM.format(task_text='kill entity witch')},
            {'role':'user','content':[{'type':'text','text':'Your observation: '},
                                     {'type':'image','image':image}]}]
    prompt = model['tokenizer'].apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    started = time.monotonic()
    if model['backend'] == 'transformers-cpu':
        import torch
        encoded = model['processor'](text=[prompt], images=[image], return_tensors='pt')
        for key, tensor in encoded.items():
            if tensor.is_floating_point():
                encoded[key] = tensor.to(torch.bfloat16)
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = model['llm'].generate(**encoded, max_new_tokens=64, do_sample=True,
                temperature=1., top_p=.99, top_k=0, repetition_penalty=1., use_cache=True)
        token_ids = output[0, encoded['input_ids'].shape[1]:].tolist()
        raw = model['tokenizer'].decode(token_ids, skip_special_tokens=False)
        prompt_token_ids = encoded['input_ids'][0].tolist()
    else:
        params = model['SamplingParams'](temperature=1., top_p=.99, max_tokens=64,
                                         skip_special_tokens=False, seed=seed)
        result = model['llm'].generate([{'prompt':prompt, 'multi_modal_data':{'image':image}}], params, use_tqdm=False)
        token_ids = list(result[0].outputs[0].token_ids)
        raw = result[0].outputs[0].text
        prompt_token_ids = list(result[0].prompt_token_ids)
    actions, valid = model['decoder'](raw)
    audit = dict(backend=model['backend'], elapsed_sec=time.monotonic()-started,
                 prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                 prompt_tokens=len(prompt_token_ids), generated_tokens=len(token_ids),
                 token_ids=token_ids, seed=seed, cpu_threads=model.get('cpu_threads'))
    return dict(env_actions=actions, valid=valid, thought=raw, diagnostic_inference=audit)


def update_diagnosis(out):
    path = out/'diagnosis_summary.json'
    if not path.exists():
        return
    report = json.loads(path.read_text())
    trials = []
    remaining = []
    for mode in ('noop', 'grow', 'grow-unpaired'):
        for repeat in range(1, 4):
            directory = out/f'{mode}_{repeat:02d}'
            summary_path = directory/'summary.json'
            result = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            initial_path = directory/'initialization.json'
            initial = json.loads(initial_path.read_text()) if initial_path.exists() else {}
            status = result.get('status', 'unstarted')
            if status not in ('completed', 'infra_error'):
                remaining.append(directory.name)
            trials.append(dict(directory=str(directory.resolve()), status=status,
                won=result.get('won'), completed_steps=result.get('steps',0),
                attempted_step=(result.get('worker_failure') or {}).get('attempted_step'),
                initial_state_sha256=initial.get('initial_state_sha256'),
                task_config_sha256=initial.get('task_config_sha256'),
                effective_reset_seed=initial.get('effective_reset_seed'),
                done_on_death_enabled=initial.get('done_on_death_enabled'),
                policy_backend=result.get('policy_backend', 'vllm' if mode.startswith('grow') and result else None),
                cpu_threads=result.get('cpu_threads'), error=result.get('error')))
    report.update(updated_utc=utc(), fixed_protocol_trials=trials, remaining=remaining,
        formal_nine_trial_protocol_complete=not remaining,
        mixed_inference_backend_note='Initial GROW trials use vLLM; resumed trials may use Transformers CPU. Weights, prompt, sampling settings and environment-step cap match, but backend/RNG numerics differ. These are failure diagnostics, never formal performance scores.',
        disk_free_GiB=round(shutil.disk_usage(ROOT).free/2**30,1))
    completed_models = [t for t in trials if Path(t['directory']).name.startswith('grow') and t['status'] in ('completed','infra_error')]
    report['model_trials_finished'] = len(completed_models)
    if len(report.get('findings',[])) > 1:
        report['findings'][1] = f"Model diagnostic trials finished: {len(completed_models)}/6. Individual outcomes and inference backends are recorded in fixed_protocol_trials; incomplete trials remain pending."
    temporary = path.with_suffix('.json.tmp')
    save(temporary, report)
    temporary.replace(path)


def run_episode(args, mode, repeat, model):
    out = args.out/f'{mode}_{repeat+1:02d}'
    out.mkdir(parents=True, exist_ok=False)
    tag = f'ec_witch_diag_{os.getpid()}_{mode}_{repeat}'
    protocol = dict(task=TASK, assigned_seed=args.seed, max_steps=args.max_steps, mode=mode,
                    paired_init=mode!='grow-unpaired', repeat=repeat, started_utc=utc(),
                    policy_backend=args.backend if mode.startswith('grow') else None,
                    cpu_threads=args.cpu_threads if args.backend=='transformers-cpu' else None,
                    python_hash_seed='0', death_behavior='MineStudio default respawn', policy_model=args.model if mode.startswith('grow') else None,
                    policy_sampling=dict(temperature=1., top_p=.99, max_tokens=64,
                                         seed_base=args.policy_seed_base+repeat*1000),
                    run_tag=tag, source_hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (SCRIPT, ROOT/'src/mcvla/rl/grow_env.py', ROOT/'src/mcvla/rl/paired_init.py')})
    if mode in ('noop', 'book-use'):
        protocol['policy_sampling'] = None
        protocol['control_policy'] = 'one use=1 then no-ops' if mode == 'book-use' else 'no-ops only'
    save(out/'protocol.json', protocol)
    summary = dict(protocol, status='running', steps=0, turns=0, won=False)
    save(out/'summary.json', summary)
    update_diagnosis(args.out)
    started = time.monotonic()
    interrupted = False
    with tempfile.TemporaryDirectory(prefix='ec_witch_') as tmp:
        address = str(Path(tmp)/'rpc')
        key = secrets.token_bytes(16)
        listener = Listener(address, family='AF_UNIX', authkey=key)
        listener._listener._socket.settimeout(120)
        env = dict(os.environ, EC_DIAG_AUTH=key.hex(), MCVLA_RUN_TAG=tag, CUDA_VISIBLE_DEVICES='', PYTHONHASHSEED='0',
                   JAVA_TOOL_OPTIONS='-XX:ActiveProcessorCount=2 -XX:ParallelGCThreads=2 -XX:ConcGCThreads=1 -XX:CICompilerCount=2',
                   LP_NUM_THREADS='2', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        log = (out/'worker.log').open('w')
        proc = subprocess.Popen([sys.executable, str(SCRIPT), '--worker-mode', mode,
                '--address', address, '--out', str(out), '--seed', str(args.seed), '--max-steps', str(args.max_steps)],
                env=env, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        conn = None
        phase = 'environment_setup'
        try:
            conn = listener.accept()
            def receive(timeout):
                if not conn.poll(timeout):
                    raise TimeoutError(f'Diagnostic worker RPC timeout after {timeout}s')
                ok, result = conn.recv()
                if not ok:
                    summary['worker_failure'] = result
                    raise RuntimeError(result['error'])
                return result
            receive(120)
            phase = 'environment_reset'
            conn.send(('reset', None))
            observation, info = receive(args.reset_timeout)
            while True:
                phase = 'budget_check'
                if time.monotonic()-started > args.episode_timeout:
                    raise TimeoutError('Diagnostic total wall-clock budget exceeded')
                if mode in ('noop', 'book-use'):
                    payload = dict(env_actions=[], valid=True, thought=None)
                else:
                    phase = 'inference'
                    payload = infer_policy(model, observation, args.policy_seed_base+repeat*1000+summary['turns'])
                phase = 'environment_step'
                conn.send(('step', payload))
                observation, reward, done, info = receive(args.step_timeout)
                summary.update(steps=info['step_count'], turns=summary['turns']+1, won=bool(info['won']))
                if summary['turns'] % 50 == 0 or done:
                    print(json.dumps(dict(mode=mode, repeat=repeat+1, steps=summary['steps'], done=done)), flush=True)
                if done:
                    summary.update(status='completed', terminal_reason='success' if info['won'] else 'time_limit', final_info=info)
                    break
            conn.send(('close', None))
            receive(30)
        except KeyboardInterrupt:
            interrupted = True
            summary.update(status='interrupted', error='Stopped to release diagnostic resources')
        except Exception as exc:
            kind = 'infra_error' if phase.startswith('environment_') else 'diagnostic_error'
            summary.update(status=kind, failure_phase=phase, error=repr(exc), traceback=traceback.format_exc())
        finally:
            if conn is not None:
                conn.close()
            listener.close()
            stop_owned_processes(proc, tag)
            log.close()
    summary.update(ended_utc=utc(), elapsed_sec=time.monotonic()-started,
                   java_logs=[str(p.relative_to(out)) for p in sorted((out/'java').rglob('*.log'))],
                   disk_free_GiB=round(shutil.disk_usage(ROOT).free/2**30, 1))
    save(out/'summary.json', summary)
    update_diagnosis(args.out)
    print(json.dumps({key:value for key,value in summary.items() if key not in ('final_info','traceback')}, ensure_ascii=False), flush=True)
    if interrupted:
        raise KeyboardInterrupt
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', nargs='+', choices=['noop','grow','grow-unpaired','book-use'], default=['noop'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--resume', action='store_true', help='Reuse completed trial summaries; preserve and rerun interrupted trials')
    parser.add_argument('--seed', type=int, default=700027)
    parser.add_argument('--max-steps', type=int, default=600)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', default=str(ROOT/'assets/models/GROW-b7d0a0b886b8'))
    parser.add_argument('--policy-seed-base', type=int, default=900000)
    parser.add_argument('--backend', choices=['vllm','transformers-cpu'], default='vllm')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--inference-check-image', type=Path, help='Load policy and generate one action chunk without an environment')
    parser.add_argument('--gpu-memory-utilization', type=float, default=.45)
    parser.add_argument('--reset-timeout', type=float, default=600)
    parser.add_argument('--step-timeout', type=float, default=180)
    parser.add_argument('--episode-timeout', type=float, default=900)
    parser.add_argument('--worker-mode', choices=['noop','grow','grow-unpaired','book-use'], help=argparse.SUPPRESS)
    parser.add_argument('--address', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not 1 <= args.cpu_threads <= 4:
        parser.error('Independent CPU diagnostic is limited to 1-4 threads')
    if args.backend == 'transformers-cpu':
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
            os.environ[key] = str(args.cpu_threads)
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if args.inference_check_image:
        args.inference_check_image = args.inference_check_image.resolve()
    if args.max_steps != 600 or args.seed != 700027:
        parser.error('This diagnostic protocol fixes seed=700027 and max-steps=600')
    if args.worker_mode:
        worker(args)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.inference_check_image:
        import numpy as np
        from PIL import Image
        started = time.monotonic()
        policy = load_policy(args)
        loaded = time.monotonic()-started
        with Image.open(args.inference_check_image) as im:
            observation = np.asarray(im.convert('RGB'))
        result = infer_policy(policy, observation, args.policy_seed_base)
        report = dict(model=args.model, backend=args.backend, load_sec=loaded,
                      cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                      image=str(args.inference_check_image), result=result,
                      disk_free_GiB=round(shutil.disk_usage(ROOT).free/2**30,1))
        save(args.out/'inference_check.json', report)
        print(json.dumps(jsonable(report), ensure_ascii=False), flush=True)
        return
    planned = []
    results = []
    for mode in args.mode:
        for repeat in range(args.repeats):
            directory = args.out/f'{mode}_{repeat+1:02d}'
            if directory.exists():
                if not args.resume:
                    raise FileExistsError(f'{directory} exists; use --resume to preserve completed trials')
                protocol = json.loads((directory/'protocol.json').read_text())
                if any(protocol.get(key)!=value for key,value in
                       dict(task=TASK, assigned_seed=args.seed, max_steps=args.max_steps, python_hash_seed='0').items()):
                    raise ValueError(f'Refusing to mix diagnostic protocols: {directory}')
                summary_path = directory/'summary.json'
                previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
                if previous.get('status') in ('completed', 'infra_error'):
                    results.append(previous)
                    continue
                archived = directory.with_name(directory.name+'_interrupted_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
                directory.rename(archived)
            planned.append((mode, repeat))
    model = None
    if any(mode.startswith('grow') for mode, _ in planned):
        model = load_policy(args)
    for mode, repeat in planned:
        results.append(run_episode(args, mode, repeat, model))
        save(args.out/('results_'+'_'.join(args.mode)+'.json'), results)


if __name__ == '__main__':
    main()
