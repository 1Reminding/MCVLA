"""Single isolated Player-1 simulator per process. The caller owns GROW decoding."""
import hashlib
import json
import os
from pathlib import Path
import sys
import typing

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
RUNTIME=ROOT/'runtime/ec_minedojo300'
UPSTREAM=RUNTIME/'upstream'
sys.path.insert(0,str(UPSTREAM))
if not hasattr(typing,'Self'):
    from typing_extensions import Self
    typing.Self=Self

from player1.evaluation.minestudio.execution import (
    OfficialRuntimeConfig, close_worker_minecraft_simulators, isolated_minecraft_runtime)
from player1.evaluation.minestudio.official_eval import OfficialActionAdapter
from player1.evaluation.minestudio.minedojo_ported import load_compiled_manifest,load_minedojo_ported_suite
from player1.evaluation.minestudio.minedojo_ported.trials import materialize_minedojo_ported_trials
from player1.evaluation.minestudio.minedojo_ported.official_env import MineDojoPortedEnvironment
from player1.environments.minestudio.input_semantics import MINESTUDIO_ACTION_KEYS


def ledger(repeats=3):
    s=load_minedojo_ported_suite('minedojo-300')
    return materialize_minedojo_ported_trials(load_compiled_manifest(),task_ids=s.task_ids,trials_per_task=repeats)


class Native(OfficialActionAdapter):
    """GROW already produces MineRL action keys and native [pitch,yaw] in degrees."""
    @property
    def last_input_evidence(self):
        return None

    def to_env_action(self,action):
        v=super().to_env_action(dict(type='game_step_action',id='wait',duration_ms=50))
        for k,value in action.items():
            a=np.asarray(value)
            if k=='camera':
                if a.size!=2 or not np.isfinite(a).all():
                    raise ValueError('Bad camera')
                v[k]=a.astype(np.float32).reshape(2)
            elif k in MINESTUDIO_ACTION_KEYS:
                v[k]=int(a.item())
                if v[k] not in (0,1):
                    raise ValueError('Unexpected native key value')
            elif a.any():
                raise ValueError(f'Unsupported nonzero GROW action {k}')
        return v


def make(t,config):
    return MineDojoPortedEnvironment(t,runtime_config=config,render_size=(864,480),
        action_adapter=Native(visible_game_size=(864,480)))


def configure(slot):
    os.environ.update(MINESTUDIO_DIR=str(RUNTIME/'minecraft'),MINESTUDIO_GPU_RENDER='0',
        MINESTUDIO_MALMO_BASE_PORT=str(16000+slot*100),CUDA_VISIBLE_DEVICES='',MAX_RESETTING_ENV_COUNT='16',
        JAVA=os.environ['JAVA_HOME']+'/bin/java')
    return isolated_minecraft_runtime(OfficialRuntimeConfig(minecraft_max_resetting_envs=16,
                minecraft_max_rollouts_per_jvm=8,minecraft_start_retries=0))


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def render(step):
    from PIL import Image
    if step.image.size != (864,480):
        raise ValueError('Unexpected render size')
    return np.asarray(step.image.resize((640,360),Image.Resampling.BILINEAR),dtype=np.uint8)


def describe(t,env,step):
    from mcvla.rl.paired_init import jsonable
    details=jsonable({k:step.info.get(k) for k in ('inventory','kill_entity','player_pos','health','equipped_items')})
    img=render(step)
    return dict(rollout_id=t.rollout_id,task_id=t.task_id,world_seed=env.plan.world_seed,
        task_rng_seed=env.plan.task_rng_seed,plan_sha256=identity(env.plan.to_dict()),
        initial_state=details,initial_state_sha256=identity(details),reused=env.runtime_reused,
        initial_success=bool(step.evaluation.success),initial_tick=env.decisions,
        rgb_std=float(img.std()),image_size=list(step.image.size))


def serve(fd,slot,probe):
    from multiprocessing.connection import Connection
    import traceback
    cfg=configure(slot)
    tasks={t.rollout_id:t for t in ledger(8 if probe else 3)}
    conn=Connection(fd)
    env=None
    try:
        while True:
            try:
                op, arg = conn.recv()
            except EOFError:
                break
            if op=='close':
                break
            try:
                if op=='reset':
                    if env is not None:
                        env.close()
                    t=tasks[arg]
                    env=make(t,cfg)
                    step=env.start()
                    info=describe(t,env,step)
                    conn.send(('ok',render(step),info))
                elif op=='step':
                    if env is None or not 1<=len(arg)<=4:
                        raise ValueError('Bad action chunk')
                    for action in arg:
                        step=env.step(action)
                        if step.evaluation.success or env.decisions>=t.max_decisions or step.terminated or step.truncated:
                            break
                    result=dict(step_count=env.decisions,won=bool(step.evaluation.success),
                        terminated=bool(step.terminated),truncated=bool(step.truncated),
                        evaluation=step.evaluation.to_dict())
                    conn.send(('ok',render(step),result))
                else:
                    raise ValueError(op)
            except Exception as error:
                # A broken simulator is discarded. Never continue to step the same trial.
                code='fatal' if isinstance(error,(AssertionError,KeyError,TypeError,ValueError,ImportError,AttributeError)) else 'infra'
                conn.send((code,None,traceback.format_exc()))
                break
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            close_worker_minecraft_simulators()
            conn.close()


if __name__=='__main__':
    serve(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]=='probe')

