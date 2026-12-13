"""EC terminal protocol checks. Default uses fake simulator; --real-minecraft uses CPU rendering."""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from mcvla.rl import grow_env
FIELDS = ('terminal_protocol_version','terminal_reason','last_health','environment_terminated','environment_truncated','initial_deaths','last_deaths','done_on_death_enabled')
OUT = ROOT/'outputs/rl_runs/_launch/ec_audit/recovery_20261202'

def module(name, **kwargs):
    m=ModuleType(name);m.__dict__.update(kwargs);return m

def unit():
    results={}
    base_info={'pov':np.zeros((8,8,3),dtype=np.uint8),'health':20.,'player_pos':dict(x=1.,y=64.,z=1.,yaw=0.,pitch=0.),'inventory':{},'equipped_items':{},'mobs':[]}
    class FakeEnv:
        def __init__(self, case):self.calls=0;self.closed=False;self.case=case
        def noop_action(self):return {}
        def step(self, action):
            self.calls+=1
            info=dict(base_info);reward=0.;terminated=truncated=False
            if self.calls==3:
                if self.case in ('death','success_death'):info['health']=0.
                if self.case=='death_stat':info['custom']={'deaths':1}
                if self.case=='success_death':reward=1.
                if self.case=='terminated':terminated=True
                if self.case=='truncated':truncated=True
                if self.case=='infrastructure':info['error']='Connection timed out!';info['health']=0.;terminated=True
            return {},reward,terminated,truncated,info
        def close(self):self.closed=True
    def config(task_name,difficulty):return {'seed':123,'init_actions':[],'rewards':[],'callback':{}}
    replacements={
        'openagents.envs.tasks.craft_item':module('openagents.envs.tasks.craft_item',get_available_craft_item_tasks=lambda:[]),
        'openagents.envs.tasks.task_manager':module('openagents.envs.tasks.task_manager',gen_task_config=config)}
    with tempfile.TemporaryDirectory(prefix='ec_terminal_') as directory,patch.dict(sys.modules,replacements),patch.object(grow_env.time,'sleep'):
        for case in ('death','death_stat','success_death','terminated','truncated','time_limit','infrastructure','legacy'):
            strict=case!='legacy';fake=FakeEnv('death' if case=='legacy' else case)
            envvars={'MCVLA_STRICT_EPISODE_BUDGET':'1' if strict else '', 'MCVLA_PAIRED_INIT':'1', 'MCVLA_HINT':''}
            with patch.dict(os.environ,envvars),patch.object(grow_env,'DUMP_DIR',str(Path(directory)/case)),patch.object(grow_env,'DUMP_TRAIN_ONLY',True):
                core=grow_env.GrowEnvCore()
                with patch.object(core,'_make_env',return_value=fake):
                    core.reset(dict(task_name='kill_entity:sheep',seed=123,round=0,split='train',train_seq=0,max_steps=2 if case=='time_limit' else 600,reset_jitter=0))
                try:
                    _,reward,done,info=core.step({'env_actions':[{}]*4,'thought':'four actions','valid':True})
                except RuntimeError as exc:
                    assert case=='infrastructure' and 'infrastructure error' in str(exc)
                    assert core.step_count==1 and not (core._dump/'meta.json').exists()
                    results[case]={'rejected_before_bad_transition_recorded':True,'metadata_not_committed':True}
                    continue
                if case=='legacy':
                    assert not done and fake.calls==5 and 'terminal_reason' not in info
                    results[case]={'old_behavior_unchanged':True};continue
                expected={'success_death':'success','death_stat':'death','terminated':'environment_terminated','truncated':'environment_truncated'}.get(case,case)
                assert done and fake.calls==3 and core.step_count==2 and fake.closed,(case,info)
                assert info['terminal_reason']==expected
                assert bool(info['won'])==(case=='success_death')
                meta=json.loads((core._dump/'meta.json').read_text())
                assert all(meta[k]==info[k] for k in FIELDS)
                assert len(meta['actions'])==1 and len(meta['turn_ends'])==2
                assert all((core._dump/f't{i:03d}.jpg').exists() for i in range(2))
                class Base:
                    def success_evaluator(self,**kwargs):return {}
                with patch.dict(sys.modules,{'agent_system.environments.base':module('agent_system.environments.base',EnvironmentManagerBase=Base,to_numpy=np.asarray)}):
                    from mcvla.rl.grow_manager import GrowEnvironmentManager
                    manager=object.__new__(GrowEnvironmentManager)
                    manager.envs=SimpleNamespace(is_train=True,env_round={0:0},env_seed={0:123})
                    log=Path(directory)/(case+'.jsonl')
                    with patch.dict(os.environ,{'MCVLA_EPISODE_LOG':str(log)}):
                        manager.success_evaluator(total_infos=[[info]],total_batch_list=[[{'active_masks':True}]])
                    row=json.loads(log.read_text());assert all(row[k]==info[k] for k in FIELDS)
                try:core.step({'env_actions':[{}],'valid':True})
                except RuntimeError:pass
                else:raise AssertionError('Completed episode allowed another step')
                results[case]={'reason':expected,'block_stopped_after_actions':2,'metadata_episode_log_equal':True,'won':bool(info['won'])}
    return {'accepted':True,'tests':results,'minecraft_launched':False}

def real(done_on_death=False):
    # The command affects only this owned, isolated test environment.
    os.chdir(ROOT/'third_party/GROW/third_party/OpenHA')
    core=grow_env.GrowEnvCore(env_id=0)
    try:
        from minestudio.simulator import MinecraftSim
        from minestudio.simulator.minerl.herobraine.hero.handlers import DoneOnDeath
        class DeathSim(MinecraftSim):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                spec = self.env.task
                original = spec.create_agent_start
                spec.create_agent_start = lambda: original() + [DoneOnDeath()]
        with patch('minestudio.simulator.MinecraftSim', DeathSim if done_on_death else MinecraftSim):
            _, initial=core.reset(dict(task_name='kill_entity:sheep',seed=700027,round=0,split='train',train_seq=0,max_steps=600,reset_jitter=0))
        sim=core.env;real_step=sim.step;calls=[]
        def logged(action):
            result=real_step(action)
            info = result[4]
            summary = {'action':{k:v for k,v in action.items() if k=='chat'}, 'health':float(info['health']) if info.get('health') is not None else None, 'terminated':bool(result[2]), 'truncated':bool(result[3]), 'health_related':{k:grow_env._jsonable(v) for k,v in info.items() if any(t in k.lower() for t in ('life','health','death','custom'))}, 'info_keys':list(info)}
            calls.append(summary)
            with (OUT / ('real_done_on_death_transitions.jsonl' if done_on_death else 'real_default_transitions.jsonl')).open('a') as f: f.write(json.dumps(summary)+'\n')
            return result
        sim.step=logged
        kill=dict(core.noop);kill['chat']='/kill @p'
        _,reward,done,info=core.step({'env_actions':[kill,core.noop,core.noop,core.noop],'thought':'engineering controlled kill command','valid':True})
        # If chat becomes visible after a tick, continue at most two blocks.
        for _ in range(2):
            if done:break
            _,reward,done,info=core.step({'env_actions':[core.noop]*4,'thought':'engineering wait for death','valid':True})
        assert done and info['terminal_reason'] in ('death','environment_terminated','environment_truncated') and not info['won'],info
        assert calls[-1]['terminated'] or calls[-1]['truncated'] or (calls[-1]['health'] is not None and calls[-1]['health']<=0)
        assert not any(c['health'] is not None and c['health']<=0 for c in calls[:-1]),calls
        meta=json.loads((core._dump/'meta.json').read_text());assert all(meta[k]==info[k] for k in FIELDS)
        return {'accepted':True,'minecraft_launched':True,'GPU_model_loaded':False,'task':'kill_entity:sheep','controlled_command':'/kill @p','returned_transition_count':len(calls),'terminal':{k:info[k] for k in FIELDS},'returned_transitions':calls,'metadata':str(core._dump/'meta.json'),'no_step_after_death':True,'done_on_death_handler':info.get('done_on_death_enabled'),'test_override':done_on_death}
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--real-minecraft',action='store_true');p.add_argument('--done-on-death',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    report=real(a.done_on_death) if a.real_minecraft else unit()
    path=OUT/('terminal_real_acceptance.json' if a.real_minecraft else 'terminal_cpu_acceptance.json')
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
