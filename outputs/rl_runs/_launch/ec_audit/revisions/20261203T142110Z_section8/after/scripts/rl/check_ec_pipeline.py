"""CPU acceptance checks and paired outcome/cost summaries for EC phase 1."""
from __future__ import annotations
import argparse
from collections import defaultdict
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'outputs/rl_runs/_launch/ec_audit'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/rl')]


def save(name, data):
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(data,indent=2,ensure_ascii=False))


def preflight():
    from run_ec_pipeline import prepare, expected_rows
    from mcvla.rl.grow_env import GrowMultiProcessEnv, TRAIN_SEQ
    assert TRAIN_SEQ == 0
    prepare()
    tasks=json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
    expected=expected_rows(0,150)
    observed={}
    for offset in range(0,150,25):
        env=object.__new__(GrowMultiProcessEnv)
        env.env_num=8;env.group_n=8;env.is_train=True;env.sched=None
        env.env_round={};env.env_seed={};env.max_steps=600
        env.tasks=list(tasks);random.Random(TRAIN_SEQ).shuffle(env.tasks)
        # Exercise the REAL task/seed code while replacing only process dispatch.
        env._call=lambda env_id,name,kw,**unused:kw
        for step in range(25):
            env._round=offset+step
            for eid in range(64):
                kw=env.reset_single(eid)
                observed[(offset+step,eid)]=(kw['task_name'],kw['seed'])
    assert observed==expected
    for path in ('scripts/rl/launch_clean.sh','scripts/rl/train_grow.sh','scripts/rl/eval_clean.sh','scripts/sft/run_rft.sh'):
        subprocess.run(['bash','-n',str(ROOT/path)],check=True)
    save('schedule_acceptance.json',dict(passed=True,task_seed_slots_checked=len(observed),segments=6,mismatches=0,unique_tasks=len({v[0] for v in observed.values()}),implementation='GrowMultiProcessEnv.reset_single/_task_for with process dispatch mocked; no environment launched'))


def passk(dataset, weights):
    by_task=defaultdict(list)
    for task,fam,won in dataset.values():
        by_task[(task,fam)].append(won)
    family=defaultdict(list)
    for (task,fam),wins in by_task.items():
        assert 0 < len(wins) <= 8,(task,len(wins))
        family[fam].append((sum(wins)/len(wins),float(any(wins)) if len(wins)==8 else None,len(wins)))
    out={}
    for fam,values in family.items():
        complete=[v[1] for v in values if v[1] is not None]
        out[fam]={'tasks':len(values),'episodes':sum(v[2] for v in values),'pass1':sum(v[0] for v in values)/len(values),'pass8':sum(complete)/len(complete) if complete else None,'pass8_complete_tasks':len(complete)}
    total=sum(weights[f] for f in out)
    total8=sum(weights[f] for f,v in out.items() if v['pass8'] is not None)
    return {'families':out,'weighted_pass1':sum(weights[f]*v['pass1'] for f,v in out.items())/total if total else None,'weighted_pass8':sum(weights[f]*v['pass8'] for f,v in out.items() if v['pass8'] is not None)/total8 if total8 else None,'pass8_note':'Only tasks retaining all8 paired valid trials; incomplete tasks are excluded from pass@8 and their coverage is reported.'}


def results():
    from analyze_clean import model, evaluation_exclusions
    meta=json.loads((ROOT/'configs/atlas_meta.json').read_text())
    test=set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text()))
    trained=set(json.loads((ROOT/'configs/clean_eval_trained_tasks.json').read_text()))
    excluded, exclusions=evaluation_exclusions(['','e4','ec0','c0g'])
    scores={name:{split:passk(ds,meta['pool_sizes']) for split,ds in model(name,meta['category'],test,trained,excluded).items()} for name in ('e4','ec0')}
    costs={name:{'RL_including_in_process_validation':0.,'SFT':0.,'separate_diagnostic_validation':0.,'evaluation':0.} for name in ('e4','ec0')}
    for p in AUDIT.glob('*.done.json'):
        x=json.loads(p.read_text());name=x['name'];value=x['allocated_GPU_hours']
        if name=='train_e4':costs['e4']['RL_including_in_process_validation']+=value
        elif name.startswith('train_ec0s'):costs['ec0']['RL_including_in_process_validation']+=value
        elif name=='health_ec0_final':costs['ec0']['separate_diagnostic_validation']+=value
        elif name.startswith('sft_ec'):costs['ec0']['SFT']+=value
        elif name=='eval_e4':costs['e4']['evaluation']+=value
        elif name=='eval_ec0':costs['ec0']['evaluation']+=value
    delta=json.loads((AUDIT/'analyze_ec0_vs_e4.json').read_text())['ec0']
    unseen=delta['unseen_vs_e4'];seen=delta['trained_vs_e4']
    gain=100*(unseen['weighted'][1]-unseen['weighted'][0]);seen_gain=100*(seen['weighted'][1]-seen['weighted'][0])
    lower=100*unseen['weighted_ci95'][0]
    if gain>=3 and lower>0 and seen_gain>0:
        recommendation='Passes first-stage practical gate; paired second training seed is required before confirmation.'
    elif gain<=1:
        recommendation='Does not pass the EC practical gate; stop this recipe and return results for paper/engineering decision.'
    else:
        recommendation='Inconclusive/borderline; return full intervals and paired-seed repeat recommendation. No automatic extra run.'
    report={'scores':scores,'allocated_GPU_hours':costs,'EC_SFT_over_RL_ratio':costs['ec0']['SFT']/costs['ec0']['RL_including_in_process_validation'] if costs['ec0']['RL_including_in_process_validation'] else None,'unseen_gain_pp':gain,'trained_gain_pp':seen_gain,'unseen_ci95_pp':[100*v for v in unseen['weighted_ci95']],'recommendation':recommendation,'limitations':['EC also resets the RL optimizer between segments; the contrast estimates the whole recipe.','Timing includes stage setup and allocated eight-GPU wall time, not measured hardware utilization. RL timing includes in-process diagnostic validation.','Section8 adds384 EC diagnostic episodes; neither arm gains training episodes or uses validation for checkpoint selection.','Pass@8 is observed8-trial coverage at the specified initial conditions.']}
    report['diagnostic_validation_episodes_by_arm']=json.loads((ROOT/'configs/ec_stage1_plan.json').read_text())['diagnostic_validation_episodes_by_arm']
    report['evaluation_exclusions']=exclusions
    group_sets={name:{(r['round'],r['group_id']) for r in map(json.loads,(AUDIT/f'{name}_infra_groups.jsonl').read_text().splitlines())} for name in ('e4','ec0')}
    report['training_group_exclusions']={'e4':len(group_sets['e4']),'ec0':len(group_sets['ec0']),'intersection':len(group_sets['e4'] & group_sets['ec0']),'e4_only':sorted(group_sets['e4']-group_sets['ec0']),'ec0_only':sorted(group_sets['ec0']-group_sets['e4']),'note':'Equal scheduled seeds do not guarantee equal exclusions for different policies; scheduled and retained budgets are both reported.'}
    save('phase1_summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['preflight','results'])
    a=p.parse_args()
    (preflight if a.command=='preflight' else results)()
