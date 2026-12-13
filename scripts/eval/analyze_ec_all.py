"""Common-mask, record-weighted All tables. Incomplete model runs are errors."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from ec_all import ROOT, AUDIT, MODELS, N_TRIALS, N_WORKERS, require, signature, sha, write


def read_models(root, plan):
    planned={t['trial_id']:t for t in plan['trials']}
    data={}
    for model in MODELS:
        rows={}
        for rank in range(N_WORKERS):
            path=root/model/f'worker{rank}'
            complete=json.loads((path/'complete.json').read_text())
            require(complete['results_sha256']==sha(path/'results.jsonl'),'Result file changed after completion')
            require(complete['plan_sha256']==sha(AUDIT/'plan.json'),'Worker used a different plan')
            for line in (path/'results.jsonl').read_text().splitlines():
                row=json.loads(line);trial_id=row['trial_id'];trial=planned[trial_id]
                require(trial_id not in rows,'Duplicate evaluation result')
                require(row['model_id']==model,'Wrong model output')
                for field in ('record_id','repeat_index','reset_seed','inference_seed','seen_in_current_rl_pool'):
                    require(row[field]==trial[field],f'Changed evaluation identity: {field}')
                require(row['task']==trial['task_name'],'Changed task')
                require(row['status'] in ('complete','invalid'),'Unfinished episode')
                if row['status']=='complete':
                    require(row['final_info']['task_config_sha256']==trial['expected_task_config_sha256'],
                            'Initial configuration mismatch across models')
                rows[trial_id]=row
        require(set(rows)==set(planned) and len(rows)==N_TRIALS,'Incomplete All evaluation')
        data[model]=rows
    return data


def common_cohort(data):
    require(all(set(rows)==set(next(iter(data.values()))) for rows in data.values()),'Unpaired result IDs')
    invalid=set().union(*({k for k,r in rows.items() if r['status']=='invalid'} for rows in data.values()))
    retained={m:{k:r for k,r in rows.items() if k not in invalid} for m,rows in data.items()}
    return retained,dict(rule='union_of_final_invalid_trial_ids',union_trials=len(invalid),
        by_model={m:sum(r['status']=='invalid' for r in rows.values()) for m,rows in data.items()},
        trial_ids=sorted(invalid))


def mean(values):
    return float(np.mean(values)) if len(values) else None


def stats(rows):
    records=defaultdict(list);names=defaultdict(list)
    for row in rows:
        records[row['record_id']].append(row);names[row['task']].append(row)
    rates=[mean([r['success'] for r in values]) for values in records.values()]
    successful=[r['environment_action_steps'] for r in rows if r['success']]
    # ASR is equal per original official record, never per-success or per-step.
    return dict(records=len(records),unique_task_names=len(names),retained_episodes=len(rows),
        ASR=mean(rates),task_std=float(np.std(rates)) if rates else None,
        Steps_success_pooled=mean(successful),
        Steps_success_task_equal=mean([mean([r['environment_action_steps'] for r in rr if r['success']])
                                      for rr in records.values() if any(r['success'] for r in rr)]),
        Steps_failure_capped_record_equal=mean([mean([r['environment_action_steps'] if r['success'] else 600
                                                     for r in rr]) for rr in records.values()]),
        FT_record=mean([any(r['success'] for r in rr) for rr in records.values()]),
        FT_distinct_task=mean([any(r['success'] for r in rr) for rr in names.values()]),
        success_by_budget={str(b):mean([mean([r['success'] and r['environment_action_steps']<=b for r in rr])
                                       for rr in records.values()]) for b in (100,200,300,400,600)},
        normalized_AUC_0_600=mean([mean([int(r['success'])*(600-r['environment_action_steps'])/600 for r in rr])
                                  for rr in records.values()]),
        pass_at_k={str(k):mean([1-float(np.prod([(len(rr)-sum(r['success'] for r in rr)-i)/(len(rr)-i)
                         for i in range(k)])) if len(rr)-sum(r['success'] for r in rr)>=k else 1.
                         for rr in records.values() if len(rr)>=k]) for k in (1,2,3)},
        pass_at_8=None,pass_at_8_note='Only3 repeats per official record; pass@8 not estimable')


def comparison(base,method):
    require(set(base)==set(method),'Unpaired comparison')
    record=defaultdict(list);both=[]
    for key in sorted(base):
        a,b=base[key],method[key]
        record[(a['task'],a['record_id'])].append(int(b['success'])-int(a['success']))
        if a['success'] and b['success']:
            both.append((a['environment_action_steps'],b['environment_action_steps']))
    by_name=defaultdict(list)
    for (task,record_id),deltas in record.items():
        by_name[task].append(mean(deltas))
    names=sorted(by_name)
    sums=np.array([sum(by_name[n]) for n in names]);counts=np.array([len(by_name[n]) for n in names])
    require(len(names)>0,'Empty comparison')
    idx=np.random.default_rng(0).integers(0,len(names),size=(10000,len(names)))
    boot=sums[idx].sum(1)/counts[idx].sum(1)
    wtl=Counter('win' if mean(x)>0 else 'loss' if mean(x)<0 else 'tie' for x in by_name.values())
    return dict(ASR_difference=float(sums.sum()/counts.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),
        bootstrap='task-name clusters, retaining duplicated official-record weights',
        task_win_tie_loss=dict(wtl),paired_success_episodes=len(both),
        paired_steps_base=mean([a for a,b in both]),paired_steps_method=mean([b for a,b in both]),
        paired_steps_difference=mean([b-a for a,b in both]))


def analyze(data):
    data,exclusions=common_cohort(data)
    report={'exclusions':exclusions,'scope':'798 official records /788 names; no interact;3 repeats',
            'Steps_note':'Success-only pooled episodes is the declared primary. Public aggregation code not located; '
                         'task-equal success-only and failure-capped alternatives are supplied explicitly.',
            'models':{},'vs_e4':{}}
    for model,lookup in data.items():
        report['models'][model]={}
        for split,seen in (('all',None),('trained',True),('unseen',False)):
            rows=[r for r in lookup.values() if seen is None or r['seen_in_current_rl_pool']==seen]
            groups={g:stats([r for r in rows if r['report_group']==g]) for g in ('collection','gui','combat')}
            report['models'][model][split]=dict(groups=groups,overall=stats(rows),
                macro_ASR=mean([g['ASR'] for g in groups.values() if g['ASR'] is not None]))
            if model!='e4':
                keys={r['trial_id'] for r in rows}
                report['vs_e4'].setdefault(model,{})[split]=comparison(
                    {k:r for k,r in data['e4'].items() if k in keys},{k:lookup[k] for k in keys})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'outputs/eval/ec_phase2_all')
    args=parser.parse_args()
    plan=json.loads((AUDIT/'plan.json').read_text())
    report=analyze(read_models(args.root,plan));write(args.root/'analysis.json',report)
    lines=['# OpenHA All: measured common-protocol results','',
           '798 records /788 names,3 repeats;600 action steps; no interact. ASR ± task SD (%).',
           'Steps: successful episodes only. See analysis.json for alternative aggregations and invalid exclusions.','',
           '| Model | Embodied ASR | Steps | GUI ASR | Steps | Combat ASR | Steps | Macro ASR |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for model,result in report['models'].items():
        cells=[model]
        for group in ('collection','gui','combat'):
            value=result['all']['groups'][group]
            cells.extend([f"{100*value['ASR']:.2f} ± {100*value['task_std']:.2f}",
                          f"{value['Steps_success_pooled']:.1f}" if value['Steps_success_pooled'] is not None else 'N/A'])
        cells.append(f"{100*result['all']['macro_ASR']:.2f}");lines.append('| '+' | '.join(cells)+' |')
    lines.extend(['','Paper-reported scores must be labelled as external reference, not same-protocol measurements.'])
    (args.root/'table.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':
    main()
