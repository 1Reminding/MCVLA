"""CPU checks of real-trajectory normalization, token masks, sampling and padding."""
from pathlib import Path
import ast
import collections
import itertools
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
MTRL = ROOT / 'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL'
sys.path[:0] = [str(ROOT / 'src'), str(MTRL)]
import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo import core_algos
# Import the actual padding function without importing the GPU rollout package.
_adjust_source = MTRL / 'agent_system/multi_turn_rollout/utils.py'
_adjust_node = next(n for n in ast.parse(_adjust_source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'adjust_batch')
_adjust_namespace = {'DataProto': DataProto, 'np': np, 'torch': torch}
exec(compile(ast.Module(body=[_adjust_node], type_ignores=[]), str(_adjust_source), 'exec'), _adjust_namespace)
adjust_batch = _adjust_namespace['adjust_batch']
from mcvla.rl.trajectory_weighting import (
    aggregate_trajectory_loss, trajectory_row_weights,
    prepare_trajectory_batch, prepare_actor_sample,
)


def check():
    torch.manual_seed(17)
    ids = np.array(['short']*2 + ['long']*4, dtype=object)
    turns = np.array([0,1,0,1,2,3])
    lengths = torch.tensor([1,3,2,4,1,5])
    mask = (torch.arange(5)[None,:] < lengths[:,None]).double()
    weights = torch.tensor(trajectory_row_weights(ids, turns))
    assert torch.equal(torch.tensor(trajectory_row_weights(['a','a','b','b'])), torch.ones(4,dtype=torch.float64))
    losses = torch.randn(6,5,dtype=torch.float64,requires_grad=True)
    rows = (losses*mask).sum(-1)/lengths
    expected = (rows[:2].mean()+rows[2:].mean())/2
    actual = aggregate_trajectory_loss(losses,mask,weights)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    # Different microbatch partitions/ranks preserve value and gradient.
    for cuts in [[0,1,6],[0,2,4,6],[0,3,6]]:
        partitioned = sum(aggregate_trajectory_loss(losses[a:b],mask[a:b],weights[a:b])*(b-a)/6
                          for a,b in zip(cuts[:-1],cuts[1:]))
        torch.testing.assert_close(partitioned,expected,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(torch.autograd.grad(partitioned,losses,retain_graph=True)[0],
                                   torch.autograd.grad(expected,losses,retain_graph=True)[0],rtol=1e-12,atol=1e-12)
    # Exact enumeration, not a Monte Carlo tolerance: uniform row sampling.
    estimates=[]
    for subset in itertools.combinations(range(6),4):
        idx=torch.tensor(subset)
        estimates.append(aggregate_trajectory_loss(losses[idx],mask[idx],weights[idx]))
    torch.testing.assert_close(torch.stack(estimates).mean(),expected,rtol=1e-12,atol=1e-12)
    # Full DataProto path: prepare before padding and keep original H on sample.
    batch=DataProto.from_dict(tensors={
        'input_ids':torch.zeros(6,8,dtype=torch.long),
        'attention_mask':torch.cat([torch.ones(6,3),mask],dim=1),
        'responses':torch.ones(6,5,dtype=torch.long),
        'response_mask':mask,
        'step_rewards':torch.tensor([.995,1.,0.,0.,0.,0.]),
    }, non_tensors={'traj_uid':ids,'turn_idx':turns,'uid':np.array(['group']*6,dtype=object)},
        meta_info={'traj_level_batch_size':2})
    stats=prepare_trajectory_batch(batch)
    original_adv=batch.batch['advantages'].clone()
    cfg=OmegaConf.create({'actor_rollout_ref':{'rollout':{'log_prob_micro_batch_size_per_gpu':2},
        'actor':{'ppo_mini_batch_size':8}},'trainer':{'n_gpus_per_node':1}})
    padded=adjust_batch(cfg,batch)
    assert len(padded)==8 and int(padded.batch['mcvla_real_row'].sum())==6
    assert (padded.batch['mcvla_loss_weight'][6:]==0).all()
    assert torch.equal(padded.batch['advantages'][:6],original_adv)
    sampled,ss=prepare_actor_sample(padded,4,26,lambda x:adjust_batch(cfg,x))
    assert len(sampled)==8 and ss['mcvla/real_actor_rows']==4 and ss['mcvla/actor_padding_rows']==4
    assert ss['mcvla/actor_padding_scale']==2 and ss['mcvla/actor_sampling_seed']==26
    assert torch.count_nonzero(sampled.batch['mcvla_loss_weight'])==4
    for i in range(4):
        assert np.isclose(float(sampled.batch['mcvla_loss_weight'][i]),
            (1.5 if sampled.non_tensor_batch['traj_uid'][i]=='short' else .75)*2)
    # Zero-weight padding contributes no loss or gradient, despite valid copied tokens.
    padded_loss=torch.cat([losses,torch.randn(2,5,dtype=torch.float64)],dim=0).detach().requires_grad_()
    padded_mask=torch.cat([mask,mask[:2]])
    padded_weights=torch.cat([weights,torch.zeros(2,dtype=torch.float64)])*8/6
    padded_result=aggregate_trajectory_loss(padded_loss,padded_mask,padded_weights)
    torch.testing.assert_close(padded_result,expected,rtol=1e-12,atol=1e-12)
    assert torch.count_nonzero(torch.autograd.grad(padded_result,padded_loss)[0][6:])==0
    # Actual token-PPO function vs explicit nested trajectory/turn/token reference.
    old=torch.randn(6,5,dtype=torch.float64)
    new=old+torch.randn(6,5,dtype=torch.float64)*.4
    adv=torch.tensor([2.,-1.,.3,-.2,-1.7,.8])[:,None]*mask
    ratio=torch.exp(new-old)
    p1=-adv*ratio;p2=-adv*torch.clamp(ratio,.8,1.2)
    clipped=torch.maximum(p1,p2)
    objective=torch.where(adv<0,torch.minimum(-adv*3.,clipped),clipped)
    reference=aggregate_trajectory_loss(objective,mask,weights)
    policy=core_algos.compute_policy_loss(old,new,adv,mask,cliprange=.2,row_weights=weights)
    torch.testing.assert_close(policy[0],reference,rtol=1e-12,atol=1e-12)
    # Old mode retains exactly the former operations. Extract untouched source if available.
    before=Path('/tmp/ec_core_algos_before.py')
    old_mode='source reference unavailable'
    if before.exists():
        node=next(x for x in ast.parse(before.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='compute_policy_loss')
        ns=dict(core_algos.__dict__)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'old_policy_loss','exec'),ns)
        a=ns['compute_policy_loss'](old,new,adv,mask,cliprange=.2)
        b=core_algos.compute_policy_loss(old,new,adv,mask,cliprange=.2)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        old_mode='bit-exact vs saved original function'
    try:
        trajectory_row_weights(['a','a'],[0,0])
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicated turn must fail')
    return {'equal_lengths':'pass','variable_lengths_and_response_tokens':'pass',
            'microbatch_value_and_gradient_invariance':'pass','enumerated_uniform_subsampling':'pass',
            'real_dataproto_padding_and_sampling':'pass','zero_padding_gradient':'pass',
            'actual_clipped_token_ppo':'pass','legacy_mode':old_mode,'duplicate_turn_rejected':'pass',
            'synthetic_stats':stats,'sampling_stats':ss}


def historical_credit():
    groups=collections.defaultdict(list)
    for line in (ROOT/'outputs/rl_runs/c0g/episodes.jsonl').open():
        e=json.loads(line)
        if e.get('split')=='train':groups[(int(e['call']),int(e['env_id'])//8)].append(e)
    totals=np.zeros((2,2));bycall=collections.defaultdict(lambda:np.zeros((2,2)))
    for (call,_),episodes in groups.items():
        rewards=[];inverse=[]
        for e in episodes:
            h=int(e['turns'])
            rewards.extend(float(e['won'])*.995**np.arange(h-1,-1,-1))
            inverse.extend([1/h]*h)
        v=np.asarray(rewards);w=np.asarray(inverse)
        a=(v-v.mean())/(v.std()+1e-6)
        for j,x in enumerate((a,a*w)):
            values=np.array([x[x>0].sum(),abs(x[x<0].sum())])
            totals[j]+=values;bycall[call][j]+=values
    fractions=np.array([v[1,0]/v[1].sum() if v[1].sum() else 0 for v in bycall.values()])
    return {'groups':len(groups),'unweighted_positive_fraction':float(totals[0,0]/totals[0].sum()),
        'inverse_length_positive_fraction':float(totals[1,0]/totals[1].sum()),
        'per_iteration_inverse_length_fraction_quantiles':dict(zip(['min','p10','median','p90','max'],map(float,np.quantile(fractions,[0,.1,.5,.9,1])))),
        'interpretation':'Unpadded offline advantage mass, not optimizer gradients; one iteration need not equal76%.'}


if __name__=='__main__':
    result={'checks':check(),'historical_credit':historical_credit()}
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'outputs/rl_runs/_launch/ec_audit/traj_norm_cpu_check.json'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
