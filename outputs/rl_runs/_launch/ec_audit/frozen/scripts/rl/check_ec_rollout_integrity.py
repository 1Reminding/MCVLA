"""CPU fault injection against the actual patched async rollout and batcher methods.

No model, Minecraft, Ray cluster or GPU is created. Only the external workers,
thread dispatch and DataProto container are replaced with deterministic fakes.
A simulated optimizer boundary is reachable only after the real collector returns.
"""
from __future__ import annotations
import argparse
import ast
from concurrent.futures import Future
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
from queue import Queue, Empty
import sys
from types import SimpleNamespace
import threading
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MTRL = ROOT/'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL'
ROLLOUT = MTRL/'agent_system/multi_turn_rollout/rollout_loop.py'
BATCHER = MTRL/'agent_system/multi_turn_rollout/inference_batcher.py'


class Settings(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class Batch(dict):
    def __init__(self, count=1, **kw):
        super().__init__(**kw)
        self.count = count

    def __len__(self):
        return self.count


class Proto:
    def __init__(self, count=1, response='Action: noop'):
        self.batch = Batch(count, input_ids=list(range(count)), responses=response)
        self.non_tensor_batch = {}
        self.meta_info = {}

    def repeat(self, **unused):
        return self


class ImmediateExecutor:
    instances = []

    def __init__(self, **unused):
        self.shutdown_called = False
        self.__class__.instances.append(self)

    def submit(self, fn, *args):
        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as exc:
            future.set_exception(exc)
        return future

    def shutdown(self, **unused):
        self.shutdown_called = True


class FakeBatcher:
    mode = ''
    instances = []

    def __init__(self, **unused):
        self.stopped = False
        self._mcvla_error = RuntimeError('injected inference worker error') if self.mode == 'batcher' else None
        self.__class__.instances.append(self)

    def submit(self, *, env_id, **unused):
        event = threading.Event()
        if not (self.mode == 'unfinished' and env_id == 2):
            event.set()
        value = None if self.mode == 'inference' else Proto(response=object() if self.mode == 'decode' else 'Action: noop')
        return SimpleNamespace(done_event=event, result=value)

    def stop(self):
        self.stopped = True


def method(path, cls, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    method_node = next(node for node in node.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[method_node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace[name]


def collector_case(mode, strict=True):
    FakeBatcher.mode = mode
    FakeBatcher.instances.clear(); ImmediateExecutor.instances.clear()
    counts = dict(reset=0, step=0, success_evaluation=0, reward=0, advantage=0, optimizer=0)
    num_envs = 3 if mode == 'unfinished' else 1
    turns = [0]*num_envs
    class Environment:
        num_envs = num_envs_placeholder = 1
        def __init__(self):
            self.num_envs = num_envs
            self.envs = SimpleNamespace(group_n=1, shuffle_tasks=lambda:None)
        def reset_one(self, env_id):
            counts['reset'] += 1
            if mode == 'reset':
                raise TimeoutError('injected reset socket timeout')
            return {'text':'observation'}, {'error':'injected reset metadata'} if mode == 'reset_info' else {}
        def step_one(self, env_id, action):
            counts['step'] += 1
            if mode == 'step':
                raise TimeoutError('injected environment socket timeout')
            turns[env_id] += 1
            done = turns[env_id] >= (21 if mode == 'unfinished' else (45 if mode == 'healthy_many' else 1))
            info = {'error':'injected step metadata'} if mode == 'step_info' else {'is_action_valid':True}
            return {'text':'next observation'}, 1., done, info
        def success_evaluator(self, **unused):
            counts['success_evaluation'] += 1
            return {'success_rate':np.ones(num_envs)}
    config = Settings(env=Settings(rollout=Settings(n=1), max_steps=100,
                       rollout_done_wait=-1 if mode in ('unfinished','healthy_many') else 1e12,
                       disable_openha_format_penalty=True), trainer=Settings(ppl_mask_frame_ratio=0))
    actor = SimpleNamespace(workers=[None], enter_sharding_manager=lambda:None, exit_sharding_manager=lambda:None)
    owner = SimpleNamespace(config=config, tokenizer=SimpleNamespace(decode=lambda *a,**kw:'Action: noop'), preprocess_batch=lambda *a,**kw:None)
    namespace = dict(DataProto=Proto, InferenceBatcher=FakeBatcher, _Req=object,
                     torch=SimpleNamespace(Tensor=type('Tensor',(),{})),
                     to_list_of_dict=lambda out:[dict(out.non_tensor_batch)])
    fn = method(ROLLOUT, 'TrajectoryCollector', 'async_dynamic_multi_turn_loop', namespace)
    error = None
    with patch.dict(os.environ, {'MCVLA_STRICT_EPISODE_BUDGET':'1' if strict else ''}), \
            patch('concurrent.futures.ThreadPoolExecutor', ImmediateExecutor), \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            fn(owner, Proto(num_envs), actor, Environment())
            # These boundaries intentionally live after the actual rollout return.
            counts['reward'] += 1; counts['advantage'] += 1; counts['optimizer'] += 1
        except RuntimeError as exc:
            error = str(exc)
    if mode in ('healthy','healthy_many') or not strict:
        assert error is None, (mode,error)
        assert counts['optimizer'] == counts['success_evaluation'] == 1
    else:
        assert error and error.startswith('MCVLA strict rollout aborted before reward/update:'), (mode,error)
        assert counts['optimizer'] == counts['reward'] == counts['advantage'] == counts['success_evaluation'] == 0, (mode,counts)
        assert all(x.stopped for x in FakeBatcher.instances)
        assert all(x.shutdown_called for x in ImmediateExecutor.instances)
        if mode == 'reset':
            assert counts['reset'] == 1, 'The failed assigned episode was silently retried'
    return dict(mode=mode,strict=strict,counts=counts,error=error)


def batcher_case(strict):
    """Execute the real batcher thread method with a preprocessing failure."""
    fn = method(BATCHER, 'InferenceBatcher', '_loop', dict(List=list, _Req=object,time=time,Empty=Empty))
    event = threading.Event()
    req = SimpleNamespace(gen_idx=0,obs={'text':'x'},result='stale',done_event=event)
    def fail(**unused):
        raise ValueError('injected image preprocessing error')
    obj = SimpleNamespace(_stop=False,_mcvla_error=None,max_wait=.001,max_bs=1,q=Queue(),time_raw={},
                          reserved_basedata={1:None},_combine_obs_list=lambda obs:obs,preprocess_fn=fail)
    obj.q.put(req)
    legacy_breakpoints=[]
    with patch.dict(os.environ,{'MCVLA_STRICT_EPISODE_BUDGET':'1' if strict else ''}), \
            patch.dict(sys.modules,{'ray':SimpleNamespace()}), \
            patch('builtins.breakpoint',lambda:legacy_breakpoints.append(True)), \
            contextlib.redirect_stdout(io.StringIO()):
        fn(obj)
    if strict:
        assert isinstance(obj._mcvla_error,ValueError)
        assert event.is_set() and req.result is None
        assert not legacy_breakpoints
    else:
        assert obj._mcvla_error is None and not event.is_set() and legacy_breakpoints
    return dict(strict=strict,collector_error_visible=obj._mcvla_error is not None,request_unblocked=event.is_set(),legacy_breakpoint_preserved=bool(legacy_breakpoints))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default=str(ROOT/'outputs/rl_runs/_launch/ec_audit/rollout_failclosed_cpu_acceptance.json'))
    args=ap.parse_args()
    cases=[collector_case(mode) for mode in ('healthy','healthy_many','reset','reset_info','inference','decode','step','step_info','batcher','unfinished')]
    cases.extend(collector_case(mode,False) for mode in ('healthy','step','inference','step_info','unfinished'))
    batcher=[batcher_case(True),batcher_case(False)]
    report=dict(passed=True,actual_async_method_executed=True,actual_batcher_method_executed=True,
                cpu_only=True,minecraft_launched=False,gpu_used=False,collector_cases=cases,batcher_cases=batcher,
                limitation='Optimizer boundary is a sentinel after the real collector return; no model or real optimizer is instantiated.',
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROLLOUT,BATCHER)})
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,collector_cases=len(cases),batcher_cases=len(batcher),report=args.out)))


if __name__=='__main__':
    main()
