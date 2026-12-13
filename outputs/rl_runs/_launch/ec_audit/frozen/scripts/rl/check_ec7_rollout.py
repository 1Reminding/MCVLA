"""CPU acceptance for EC section 7 using the real collector and PPO preparation.

Minecraft/model workers are deterministic fakes; actual collector control flow,
DataProto, GROW advantages, trajectory weights and PPO losses are executed.
"""
from __future__ import annotations
import argparse
import ast
import collections
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MTRL = ROOT / 'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL'
sys.path[:0] = [str(ROOT/'src'), str(MTRL), str(ROOT/'scripts/rl')]
import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo import core_algos
from check_ec_rollout_integrity import Settings, Batch, ImmediateExecutor, method, ROLLOUT
from mcvla.rl.trajectory_weighting import (prepare_trajectory_batch, prepare_actor_sample,
    aggregate_trajectory_loss, discard_infra_rows, infra_excluded_rows)


class Proto:
    def __init__(self, count=1, response='Action: noop'):
        self.batch = Batch(count, input_ids=list(range(count)), responses=response)
        self.non_tensor_batch = {}
        self.meta_info = {}
    def repeat(self, repeat_times, **unused):
        return Proto(len(self.batch)*repeat_times)


class Batcher:
    instances = []
    fatal = None
    def __init__(self, **unused):
        self.stopped = False
        self.requests = []
        self._mcvla_error = ValueError('model preprocessing failed') if self.fatal == 'batcher' else None
        self.__class__.instances.append(self)
    def submit(self, *, env_id, meta, **unused):
        self.requests.append((env_id, dict(meta)))
        event = threading.Event(); event.set()
        response = object() if self.fatal == 'decode' else 'Action: noop'
        result = None if self.fatal == 'inference' else Proto(response=response)
        return SimpleNamespace(done_event=event, result=result)
    def stop(self):
        self.stopped = True


class Environment:
    def __init__(self, mode='train', fault=None):
        self.num_envs = 3 if mode == 'train' else 2
        group_n = 8 if mode == 'train' else 1
        self.total = self.num_envs*group_n
        self.envs = SimpleNamespace(group_n=group_n, is_train=mode=='train', shuffle_tasks=self.shuffle)
        self.round = 0; self.mode = mode; self.fault = fault
        self.turns = [0]*self.total; self.attempts = [0]*self.total
        self.reset_calls=[]; self.retry_calls=[]; self.records=[]; self.step_calls=[]
    def shuffle(self):
        self.round += 1
    def reset_one(self, env_id):
        self.reset_calls.append((self.round,env_id))
        self.turns[env_id]=0; self.attempts[env_id]=0
        if self.fault == 'unknown_reset' and env_id == 0:
            raise ValueError('unclassified manager bug')
        if self.fault == 'reset' and env_id == 0:
            return {}, dict(infra_error=True,error_reason='reset failure',invalid_observation=True)
        return {'text':'obs'}, {}
    def retry_episode(self, env_id):
        self.retry_calls.append((self.round,env_id))
        self.attempts[env_id] += 1; self.turns[env_id]=0
        return {'text':'retry obs'}, {}
    def step_one(self, env_id, action):
        self.turns[env_id]+=1; turn=self.turns[env_id]
        self.step_calls.append((self.round,env_id,self.attempts[env_id],turn))
        fault = False; reason = ''
        if self.fault == 'two_iterations':
            fault = turn == 2 and env_id == (3 if self.round == 0 else 10)
            reason = 'info.error' if self.round == 0 else 'ProcWorker step timeout'
        elif self.mode == 'val' and self.fault in ('retry_success','retry_invalid'):
            fault = env_id == 0 and turn == 2 and (self.attempts[env_id] == 0 or self.fault == 'retry_invalid')
            reason = 'step timeout'
        if fault:
            return {'text':'placeholder'}, 0., True, dict(infra_error=True,error=reason,error_reason=reason,won=False,is_action_valid=True)
        done = turn >= (3 if self.mode == 'val' else 2 + env_id%3)
        reward = float(done and env_id%2 == 0)
        # The first failed evaluation attempt has a reward that must be discarded.
        if self.mode == 'val' and env_id == 0 and self.attempts[env_id] == 0 and not done:
            reward = 99.
        return {'text':'next'}, reward, done, dict(infra_error=False,won=bool(reward),is_action_valid=True)
    def success_evaluator(self, **kw):
        infos,rows=kw['total_infos'],kw['total_batch_list']
        bad={i//self.envs.group_n for i,v in enumerate(infos) if any(x.get('infra_error') for x in v)}
        excluded={i for i in range(self.total) if i//self.envs.group_n in bad}
        self._mcvla_infra_excluded_env_ids=excluded
        for i, traj in enumerate(rows):
            for row in traj:
                row['mcvla_infra_excluded']=i in excluded
        self.records.append(dict(round=self.round-1,excluded=sorted(excluded),
            rows=deepcopy(rows),infos=deepcopy(infos),rewards=kw['episode_rewards'].copy(),lengths=kw['episode_lengths'].copy()))
        return {'success_rate':np.asarray([bool(v[-1].get('won')) for i,v in enumerate(infos) if i not in excluded])}


def collector(env, fatal=None):
    Batcher.fatal=fatal; Batcher.instances.clear(); ImmediateExecutor.instances.clear()
    namespace=dict(DataProto=Proto,InferenceBatcher=Batcher,_Req=object,torch=torch,
        to_list_of_dict=lambda out:[{key:value[0] for key,value in out.non_tensor_batch.items()}])
    fn=method(ROLLOUT,'TrajectoryCollector','async_dynamic_multi_turn_loop',namespace)
    owner=SimpleNamespace(config=Settings(env=Settings(rollout=Settings(n=8),max_steps=100,
            rollout_done_wait=-1,disable_openha_format_penalty=True),trainer=Settings(ppl_mask_frame_ratio=0)),
        tokenizer=SimpleNamespace(decode=lambda *a,**kw:'Action: noop'),preprocess_batch=lambda *a,**kw:None)
    actor=SimpleNamespace(workers=[None],enter_sharding_manager=lambda:None,exit_sharding_manager=lambda:None)
    with patch.dict(os.environ,{'MCVLA_INFRA_POLICY':'exclude_group','MCVLA_STRICT_EPISODE_BUDGET':''}), \
            patch('concurrent.futures.ThreadPoolExecutor',ImmediateExecutor), \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result=fn(owner,Proto(env.num_envs),actor,env)
    assert all(x.stopped for x in Batcher.instances)
    assert all(x.shutdown_called for x in ImmediateExecutor.instances)
    return result


def collector_checks():
    env=Environment(fault='two_iterations')
    results=[collector(env),collector(env)]
    assert len(env.records)==2 and len(env.reset_calls)==48 and not env.retry_calls
    for i,record in enumerate(env.records):
        assert record['excluded']==list(range(i*8,(i+1)*8))
        assert len(record['rows'])==24
        assert sum(any(row['mcvla_infra_excluded'] for row in traj) for traj in record['rows'])==8
        assert len(results[i][3]['success_rate'])==16
    reset=Environment(fault='reset'); collector(reset)
    assert reset.records[0]['rows'][0]==[]
    assert not any(env_id==0 for obj in Batcher.instances for env_id,_ in obj.requests)
    eval_results={}
    for mode in ('retry_success','retry_invalid','reset'):
        env=Environment('val',mode); result=collector(env)
        assert env.retry_calls==[(0,0)]
        record=env.records[0]
        if mode=='retry_invalid':
            assert record['excluded']==[0] and record['lengths'][0]==2
            assert record['rewards'][0]==0
        else:
            assert record['excluded']==[] and record['lengths'][0]==3
            assert record['rewards'][0]==1
        assert [int(row['turn_idx']) for row in record['rows'][0]]==list(range(int(record['lengths'][0])))
        ids=[meta['traj_uid'] for obj in Batcher.instances for eid,meta in obj.requests if eid==0]
        assert len(set(ids))==(1 if mode=='reset' else 2)
        eval_results[mode]=dict(retries=1,final_rows=int(record['lengths'][0]),final_reward=float(record['rewards'][0]),excluded=record['excluded'])
    fatal_results={}
    for fatal in ('inference','decode','batcher','unknown_reset'):
        env=Environment(fault=fatal)
        try:
            collector(env,None if fatal=='unknown_reset' else fatal)
        except RuntimeError as exc:
            assert 'MCVLA strict rollout aborted before reward/update' in str(exc)
            assert not env.records
            fatal_results[fatal]='fatal before reward/update'
        else:
            raise AssertionError(f'{fatal} must not be converted to an environment failure')
    return dict(training_iterations=2,whole_group_size=8,valid_groups_per_iteration=2,
        reset_fault_no_inference=True,evaluation=eval_results,fatal_errors=fatal_results)


def function(path,name,namespace):
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]


def batch(excluded=False):
    trajectories=[];turns=[];groups=[];rewards=[];bad=[]
    for t in range(24):
        h=1+t%4
        for turn in range(h):
            trajectories.append(f't{t}');turns.append(turn);groups.append(f'g{t//8}')
            rewards.append((.995**(h-1-turn))*(t%2));bad.append(excluded and t<8)
    n=len(turns);mask=(torch.arange(5)[None,:]<(torch.arange(n)%5+1)[:,None]).float()
    return DataProto.from_dict(tensors={'input_ids':torch.zeros(n,8,dtype=torch.long),
        'attention_mask':torch.cat([torch.ones(n,3),mask],dim=1),'responses':torch.ones(n,5,dtype=torch.long),
        'response_mask':mask,'step_rewards':torch.tensor(rewards)},
        non_tensors={'traj_uid':np.asarray(trajectories,dtype=object),'turn_idx':np.asarray(turns),
            'uid':np.asarray(groups,dtype=object),'mcvla_infra_excluded':np.asarray(bad)},
        meta_info={'traj_level_batch_size':24,'mcvla_valid_trajectories':16 if excluded else 24})


def weighting_checks(reference):
    # Executed original implementation, not a rewritten reference formula.
    old={};exec(compile(reference.read_text(),str(reference),'exec'),old)
    before=batch(); after=deepcopy(before)
    old_stats=old['prepare_trajectory_batch'](before);new_stats=prepare_trajectory_batch(after)
    assert old_stats==new_stats
    assert all(torch.equal(before.batch[key],after.batch[key]) for key in before.batch.keys())
    data=batch(True);bad=infra_excluded_rows(data);keep=np.flatnonzero(~bad)
    expected=data.select_idxs(keep);expected.meta_info=dict(expected.meta_info, traj_level_batch_size=16)
    prepare_trajectory_batch(expected)
    stats=prepare_trajectory_batch(data)
    for key in ('response_mask','advantages','returns','mcvla_loss_weight','mcvla_real_row'):
        assert torch.count_nonzero(data.batch[key][torch.as_tensor(bad)])==0,key
    valid=discard_infra_rows(data)
    for key in expected.batch.keys():
        assert torch.equal(valid.batch[key],expected.batch[key]),key
    torch.manual_seed(11)
    old_lp=torch.randn(len(data),5)
    new_lp=(old_lp+torch.randn_like(old_lp)*.2).requires_grad_()
    entropy=torch.randn_like(old_lp,requires_grad=True); kl=torch.randn_like(old_lp,requires_grad=True)
    mask=data.batch['response_mask'];weights=data.batch['mcvla_loss_weight']
    policy=core_algos.compute_policy_loss(old_lp,new_lp,data.batch['advantages'],mask,cliprange=.2,row_weights=weights)[0]
    ent_loss=aggregate_trajectory_loss(entropy,mask,weights)
    kl_loss=aggregate_trajectory_loss(kl,mask,weights)
    grads=torch.autograd.grad(policy-.03*ent_loss+.02*kl_loss,(new_lp,entropy,kl))
    assert all(torch.count_nonzero(grad[torch.as_tensor(bad)])==0 for grad in grads)
    # The final sampling path uses real DataProto and the actual vendored padder.
    pad=function(MTRL/'agent_system/multi_turn_rollout/utils.py','adjust_batch',dict(DataProto=DataProto,np=np,torch=torch))
    cfg=OmegaConf.create({'actor_rollout_ref':{'rollout':{'log_prob_micro_batch_size_per_gpu':2},
        'actor':{'ppo_mini_batch_size':16}},'trainer':{'n_gpus_per_node':1}})
    padded=pad(cfg,data)
    sampled,ss=prepare_actor_sample(padded,17,2,lambda value:pad(cfg,value))
    assert ss['mcvla/rows_before_subsample']==len(keep)
    assert ss['mcvla/real_actor_rows']==17 and ss['mcvla/actor_padding_rows']==15
    assert not infra_excluded_rows(sampled).any()
    assert torch.count_nonzero(sampled.batch['mcvla_loss_weight'][17:])==0
    assert sampled.batch['mcvla_real_row'].sum()==17
    # A faulty reset may yield zero rows: expected trajectory count still excludes all 8 slots.
    missing=batch(True);missing=missing.select_idxs(np.arange(1,len(missing)))
    prepare_trajectory_batch(missing)
    assert missing.meta_info['mcvla_real_trajectories']==16
    empty_bad_group=batch(True);empty_bad_group=empty_bad_group.select_idxs(np.flatnonzero(~infra_excluded_rows(empty_bad_group)))
    prepare_trajectory_batch(empty_bad_group)
    assert empty_bad_group.meta_info['mcvla_real_trajectories']==16
    partial=batch(True);partial.non_tensor_batch['mcvla_infra_excluded'][0]=False
    try:prepare_trajectory_batch(partial)
    except ValueError as exc:assert 'split a rollout group' in str(exc)
    else:raise AssertionError('partial group exclusion was accepted')
    return dict(no_fault_bit_exact=True,policy_entropy_kl_bad_group_gradient_zero=True,
        valid_only_matches_unfiltered_reference=True,reset_fault_missing_trajectory_supported=True,
        partial_group_rejected=True,preparation=stats,sampling=ss,
        reference=str(reference),reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())


def gather_checks():
    collate=function(MTRL/'verl/utils/dataset/rl_dataset.py','collate_fn',dict(torch=torch,np=np,defaultdict=collections.defaultdict))
    gather=method(ROLLOUT,'TrajectoryCollector','gather_rollout_data',dict(DataProto=DataProto,List=list,Dict=dict,np=np,collate_fn=collate))
    rows=[[dict(input_ids=torch.tensor([i]),active_masks=True,traj_uid=f't{i}',mcvla_infra_excluded=(i<8))] for i in range(24)]
    rewards=np.asarray([100.]*8+[1.]*8+[0.]*8);lengths=np.asarray([999]*8+[3]*16)
    result=gather(None,rows,rewards,lengths,{'success_rate':np.asarray([1]*8+[0]*8)},
        np.asarray([f't{i}' for i in range(24)]),excluded_env_ids=set(range(8)))
    assert float(result.non_tensor_batch['episode_rewards_mean'][0])==.5
    assert float(result.non_tensor_batch['episode_lengths_mean'][0])==3
    assert float(result.non_tensor_batch['success_rate'][0])==.5
    return dict(reward_length_success_denominators_valid_only=True)


def joint_manager_checks():
    import tempfile
    from check_ec_environment_policy import manager_fixture, info_for
    from mcvla.rl.infra_policy import EnvironmentInfrastructureError
    findings={}
    with tempfile.TemporaryDirectory(prefix='ec7_joint_') as temporary:
        directory=Path(temporary)
        for mode,fault in (('train','two_iterations'),('val','retry_success'),('val','retry_invalid'),('train','reset')):
            engine=Environment(mode,fault)
            manager=manager_fixture(count=engine.total,group_n=engine.envs.group_n,train=(mode=='train'))
            def reset_single(env_id):
                manager.envs.env_round[env_id]=engine.round
                manager.envs.env_reset_kwargs[env_id]['round']=engine.round
                _,info=engine.reset_one(env_id)
                if info.get('infra_error'):
                    raise EnvironmentInfrastructureError('reset timeout',details={'error_kind':'reset_timeout'})
                return np.zeros((2,2,3),dtype=np.uint8),info_for(env_id,won=False,steps=0)
            def step_single(env_id,action):
                _,reward,done,info=engine.step_one(env_id,action)
                if info.get('infra_error'):
                    raise EnvironmentInfrastructureError(info['error_reason'],details={'error_kind':'step_timeout' if engine.round else 'info_error'})
                return np.zeros((2,2,3),dtype=np.uint8),reward,done,{**info_for(env_id,won=bool(reward),steps=engine.turns[env_id]*4),**info}
            def retry_single(env_id):
                engine.retry_episode(env_id)
                return np.zeros((2,2,3),dtype=np.uint8),info_for(env_id,won=False,steps=0)
            manager.envs.reset_single=reset_single;manager.envs.step_single=step_single
            manager.envs.retry_single=retry_single;manager.envs.shuffle_tasks=engine.shuffle
            log=directory/f'{mode}_{fault}.jsonl';ledger=directory/f'{mode}_{fault}_groups.jsonl'
            with patch.dict(os.environ,{'MCVLA_EPISODE_LOG':str(log),'MCVLA_INFRA_GROUP_LOG':str(ledger),
                                       'MCVLA_INFRA_ATTEMPT_LOG':str(log)+'.attempts'}):
                result=collector(manager)
                if fault=='two_iterations':result=collector(manager)
            raw=[json.loads(line) for line in log.read_text().splitlines()]
            expected_iterations=2 if fault=='two_iterations' else 1
            assert len(raw)==engine.total*expected_iterations
            if mode=='train':
                assert sum(row['excluded_from_update'] for row in raw)==8*expected_iterations
                assert len(result[3]['success_rate'])==16
                assert manager._mcvla_infra_stats['mcvla/infra_groups_excluded_cumulative']==expected_iterations
                # End-to-end gather uses the manager's real filtered success array.
                collate=function(MTRL/'verl/utils/dataset/rl_dataset.py','collate_fn',dict(torch=torch,np=np,defaultdict=collections.defaultdict))
                gather=method(ROLLOUT,'TrajectoryCollector','gather_rollout_data',dict(DataProto=DataProto,List=list,Dict=dict,np=np,collate_fn=collate))
                for trajectory in result[0]:
                    for row in trajectory:row['input_ids']=torch.zeros(1,dtype=torch.long)
                gathered=gather(None,*result[:5],excluded_env_ids=manager._mcvla_infra_excluded_env_ids)
                assert float(gathered.non_tensor_batch['success_rate'][0])==.5
                assert float(gathered.non_tensor_batch['mcvla/infra_groups_excluded'][0])==1
                assert float(gathered.non_tensor_batch['episode_rewards_mean'][0])==.5
            else:
                first=raw[0]
                assert first['eval_retry_count']==1
                assert first['eval_invalid']==(fault=='retry_invalid')
                assert len(Path(str(log)+'.attempts').read_text().splitlines())==2
                assert first['turns']==(2 if fault=='retry_invalid' else 3)
            findings[f'{mode}_{fault}']=dict(raw_final_episodes=len(raw),
                success_count=len(result[3]['success_rate']),groups_excluded=manager._mcvla_infra_stats['mcvla/infra_groups_excluded'])
    return findings

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',default=str(ROOT/'outputs/rl_runs/_launch/ec_audit/ec7_rollout_cpu_acceptance.json'))
    ap.add_argument('--reference',default='/tmp/ec7_trajectory_weighting_before.py')
    args=ap.parse_args()
    report=dict(passed=True,cpu_only=True,gpu_used=False,minecraft_launched=False,
        collector=collector_checks(),weighting=weighting_checks(Path(args.reference)),gather=gather_checks(),joint_manager=joint_manager_checks())
    paths=[ROLLOUT,ROOT/'src/mcvla/rl/trajectory_weighting.py',ROOT/'scripts/rl/patch_mtrl.py']
    report['sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,report=args.out)))


if __name__=='__main__':main()
