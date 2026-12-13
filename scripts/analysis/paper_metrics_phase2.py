"""Development-suite phase-2 metrics, with explicit seeds and a common invalid mask.

ASR/SD within GUI use the same fixed benchmark-family weights as the approved
paper_metrics.py correction. This script never labels development numbers All.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rl'))
from analyze_ckpt import episode_records,invalid_episode
from analyze_clean import evaluation_exclusions,weighted_cluster_ci

FAMS=['craft3x3','craft2x2','mine','kill','smelt']
GROUPS={'Embodied':['mine'],'GUI':['craft3x3','craft2x2','smelt'],'Combat':['kill']}


def require(ok,message):
    if not ok:raise RuntimeError(message)


def load(name,cat,tasks):
    output={}
    for tag in ('atlas','etr','r4probe2'):
        for chunk,row in episode_records(tag+('_'+name if name else '')):
            if row['task'] not in tasks or (tag=='r4probe2' and cat[row['task']]!='smelt'):
                continue
            key=row['task'],int(row['seed'])
            require(key not in output,f'Duplicate task/seed:{name}:{key}')
            require(0<=row['steps']<=600,'Invalid environment step count')
            output[key]=dict(row,won=bool(row['won']>.5))
    counts=Counter(t for t,s in output)
    require(set(counts)==tasks and all(n==8 for n in counts.values()),
            f'{name or "GROW"} development evaluation is incomplete; expected275tasks x8')
    return output


def summary(rows,cat,pool,fams):
    by_task=defaultdict(list)
    for row in rows:
        if cat[row['task']] in fams:by_task[row['task']].append(row)
    family_tasks={f:[t for t in by_task if cat[t]==f] for f in fams}
    total=sum(pool[f] for f in fams if family_tasks[f])
    require(total>0,'Empty reporting category')
    weights={t:pool[f]/total/len(ts) for f,ts in family_tasks.items() for t in ts}
    task_rates={t:float(np.mean([r['won'] for r in rr])) for t,rr in by_task.items()}
    mean=sum(weights[t]*task_rates[t] for t in by_task)
    std=math.sqrt(sum(weights[t]*(task_rates[t]-mean)**2 for t in by_task))
    steps=[r['steps'] for rr in by_task.values() for r in rr if r['won']]
    budget={str(b):sum(weights[t]*np.mean([r['won'] and r['steps']<=b for r in rr])
                        for t,rr in by_task.items()) for b in (100,200,300,400,600)}
    # Preserve the existing 10-step-grid AUC and also give the exact integral.
    auc_grid=sum(sum(weights[t]*np.mean([r['won'] and r['steps']<=b for r in rr])
                 for t,rr in by_task.items()) for b in range(10,601,10))/60
    auc_exact=sum(weights[t]*np.mean([int(r['won'])*(600-r['steps'])/600 for r in rr])
                  for t,rr in by_task.items())
    passes={}
    for k in range(1,9):
        eligible={t:rr for t,rr in by_task.items() if len(rr)>=k}
        denom=sum(weights[t] for t in eligible)
        passes[str(k)]=dict(tasks=len(eligible),value=sum(weights[t]*(1-math.comb(len(rr)-sum(r['won'] for r in rr),k)
            /math.comb(len(rr),k)) for t,rr in eligible.items())/denom if denom else None)
    stable=[all(r['won'] for r in rr) for rr in by_task.values() if len(rr)==8]
    return dict(tasks=len(by_task),episodes=sum(map(len,by_task.values())),ASR=mean,task_SD=std,
        weighting='benchmark family shares; equal tasks within each family',
        Steps_success_pooled=float(np.mean(steps)) if steps else None,
        FT_task_equal=float(np.mean([any(r['won'] for r in rr) for rr in by_task.values()])),
        all8_success_task_equal=float(np.mean(stable)) if stable else None,all8_eligible_tasks=len(stable),
        success_by_budget=budget,AUC_grid10=auc_grid,AUC_exact=auc_exact,pass_at_k=passes)


def compare(base,method,cat,pool):
    require(set(base)==set(method),'Unpaired development comparison')
    a={k:(r['task'],cat[r['task']],int(r['won'])) for k,r in base.items()}
    b={k:(r['task'],cat[r['task']],int(r['won'])) for k,r in method.items()}
    ci=weighted_cluster_ci(a,b,pool)
    diffs=defaultdict(list);both=[]
    for key,r in base.items():
        other=method[key]
        diffs[r['task']].append(int(other['won'])-int(r['won']))
        if r['won'] and other['won']:both.append((r['steps'],other['steps']))
    return dict(weighted_ci95=list(ci),task_win_tie_loss=dict(Counter('win' if np.mean(d)>0 else 'loss'
        if np.mean(d)<0 else 'tie' for d in diffs.values())),paired_success_episodes=len(both),
        paired_steps_base=float(np.mean([x for x,y in both])) if both else None,
        paired_steps_method=float(np.mean([y for x,y in both])) if both else None,
        paired_steps_difference=float(np.mean([y-x for x,y in both])) if both else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',default=['GROW','e4','ec0','ec1'])
    parser.add_argument('--reference',default='e4')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    require(len(set(args.models))==len(args.models) and args.reference in args.models,'Invalid model list')
    metadata=json.loads((ROOT/'configs/atlas_meta.json').read_text());cat,pool=metadata['category'],metadata['pool_sizes']
    splits={name:set(json.loads((ROOT/'configs'/path).read_text())) for name,path in
            [('unseen','clean_test_tasks.json'),('trained','clean_eval_trained_tasks.json')]}
    tasks=splits['unseen']|splits['trained'];names={n:'' if n=='GROW' else n for n in args.models}
    excluded,report=evaluation_exclusions(list(names.values()))
    raw={n:load(v,cat,tasks) for n,v in names.items()}
    require(all(set(r)==set(raw[args.reference]) for r in raw.values()),'Models have different task/seed schedules')
    data={n:{k:r for k,r in rr.items() if k not in excluded} for n,rr in raw.items()}
    result={'suite':'development;137unseen+138trained x8; not OpenHA All',
            'exclusions':report,'models':{},'comparisons':{}}
    for model,rows in data.items():
        result['models'][model]={}
        for split,ts in [*splits.items(),('combined',tasks)]:
            selected={k:r for k,r in rows.items() if r['task'] in ts}
            columns={g:summary(selected.values(),cat,pool,fs) for g,fs in GROUPS.items()}
            result['models'][model][split]=dict(columns=columns,benchmark_weighted=summary(selected.values(),cat,pool,FAMS),
                macro_ASR=float(np.mean([g['ASR'] for g in columns.values()])))
            if model!=args.reference:
                base={k:r for k,r in data[args.reference].items() if r['task'] in ts}
                result['comparisons'].setdefault(model,{})[split]=compare(base,selected,cat,pool)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for model,values in result['models'].items():
        for split in splits:
            r=values[split];print(model,split,'weighted',round(100*r['benchmark_weighted']['ASR'],3),
                 'columns',{g:(round(100*v['ASR'],3),round(100*v['task_SD'],3)) for g,v in r['columns'].items()})


if __name__=='__main__':main()
