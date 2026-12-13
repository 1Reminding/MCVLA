"""Fixed-endpoint EC extension/optimizer-ablation report with paired gain contrast."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rl'))
from analyze_clean import evaluation_exclusions,model,weighted_cluster_ci
from ec_training_diagnostics import parse_log


def gain_contrast(names):
    meta=json.loads((ROOT/'configs/atlas_meta.json').read_text())
    cat,pool=meta['category'],meta['pool_sizes']
    test=set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text()))
    trained=set(json.loads((ROOT/'configs/clean_eval_trained_tasks.json').read_text()))
    mask,exclusions=evaluation_exclusions(names)
    data={n:model(n,cat,test,trained,excluded_pairs=mask) for n in ('ecL','ec0','e4L','e4')}
    result={'definition':'(ecL - ec0) - (e4L - e4)',
            'bootstrap':'paired task clusters within benchmark family; fixed training runs',
            'exclusions':exclusions,'splits':{}}
    for split in ('unseen','trained'):
        keys=set(data['ecL'][split])
        if not all(set(v[split])==keys for v in data.values()):raise ValueError('Unpaired gain contrast')
        a={};b={};family_tasks=defaultdict(lambda:defaultdict(list))
        for key in sorted(keys):
            task,fam,_=data['ecL'][split][key]
            rl=data['e4L'][split][key][2]-data['e4'][split][key][2]
            ec=data['ecL'][split][key][2]-data['ec0'][split][key][2]
            a[key]=(task,fam,rl);b[key]=(task,fam,ec)
            family_tasks[fam][task].append(ec-rl)
        total=sum(pool[f] for f in family_tasks)
        delta=sum(pool[f]*np.mean([np.mean(v) for v in ts.values()]) for f,ts in family_tasks.items())/total
        result['splits'][split]=dict(difference_pp=100*float(delta),
            ci95_pp=[100*v for v in weighted_cluster_ci(a,b,pool)],paired_episodes=len(keys))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--phase',choices=['ecL','final'],required=True)
    args=parser.parse_args();audit=args.audit;dest=audit/args.phase
    paper=json.loads((dest/'paper_metrics.json').read_text());models=paper['models']
    contrast=gain_contrast(list(models))
    (dest/'gain_contrast.json').write_text(json.dumps(contrast,indent=2)+'\n')
    training=[]
    for stage in range(1,11):
        name=f'ec0s{stage}' if stage<=6 else f'ecLs{stage}'
        rows,_=parse_log(ROOT/f'outputs/rl_runs/{name}/train.log',name,offset=25*(stage-1),
                         arm='EC',expected_steps=25,allow_partial=False)
        training.extend(dict(arm='EC',update=r['global_step'],success=r['train_success_rate'],
                             entropy=r['entropy_token_mean']) for r in rows)
    rows,_=parse_log(ROOT/'outputs/rl_runs/e4/train.log','e4',expected_steps=150,allow_partial=False)
    training.extend(dict(arm='RL',update=r['global_step'],success=r['train_success_rate'],
                         entropy=r['entropy_token_mean']) for r in rows)
    old=ROOT/'outputs/rl_runs/_launch/e4_continuation_20261209r3'
    for r in map(json.loads,(old/'updates.jsonl').read_text().splitlines()):
        training.append(dict(arm='RL',update=r['global_step'],success=r['metrics']['episode/success_rate'],
                             entropy=r['metrics']['actor/entropy_loss']))
    if args.phase=='final':
        rows,_=parse_log(ROOT/'outputs/rl_runs/eor/train.log','eor',expected_steps=150,allow_partial=False)
        training.extend(dict(arm='eor',update=r['global_step'],success=r['train_success_rate'],
                             entropy=r['entropy_token_mean']) for r in rows)
    with (dest/'training_curves.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['arm','update','success','entropy']);writer.writeheader();writer.writerows(training)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for arm,color in [('RL','#457b9d'),('EC','#e76f51'),('eor','#2a9d8f')]:
        rr=[r for r in training if r['arm']==arm]
        if not rr:continue
        xs=np.asarray([r['update'] for r in rr])
        for ax,key,label in [(axes[0,0],'success','Training success rate'),(axes[0,1],'entropy','Actor entropy')]:
            ys=np.asarray([r[key] for r in rr])
            ax.plot(xs,ys,color=color,alpha=.16,lw=.7)
            ax.plot(xs[4:],np.convolve(ys,np.ones(5)/5,mode='valid'),color=color,label=arm+' (5-update mean)')
            ax.set(xlabel='Global RL update',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
    for names,xs,label,color in [(['e4','e4c','e4L'],[150,172,250],'RL','#457b9d'),
                                 (['ec0','ecL'],[150,250],'EC (measured endpoints)','#e76f51')]:
        ys=[models[n]['unseen']['benchmark_weighted']['ASR']*100 for n in names]
        axes[1,0].plot(xs,ys,'o--',color=color,label=label)
    axes[1,0].set(xlabel='Global RL update',ylabel='Unseen development ASR (%)')
    axes[1,0].grid(alpha=.2);axes[1,0].legend(fontsize=8)
    for name in ['e4','ec0','e4L','ecL']+(['eor'] if args.phase=='final' else []):
        curve=models[name]['unseen']['benchmark_weighted']['success_by_budget']
        axes[1,1].plot([int(k) for k in curve],[100*v for v in curve.values()],'o-',label=name)
    axes[1,1].set(xlabel='Environment-step budget',ylabel='Unseen development ASR (%)')
    axes[1,1].grid(alpha=.2);axes[1,1].legend(fontsize=8)
    fig.suptitle('EC extension and optimizer-reset ablation: fixed endpoints')
    for suffix in ('png','pdf'):fig.savefig(dest/f'curves.{suffix}',dpi=180)
    plt.close(fig)
    costs={}
    for arm in ('ecL','eor'):
        selected=[]
        for p in audit.glob('*.done.json'):
            name=p.name.removesuffix('.done.json')
            if ((arm=='ecL' and (name.startswith('train_ecL') or name.startswith('sft_ecL')))
                or (arm=='eor' and name=='train_eor')):
                selected.append(json.loads(p.read_text()))
        costs[arm]=dict(new_training_and_diagnostic_GPU_hours=sum(r['allocated_GPU_hours'] for r in selected),
                        stages=[r['name'] for r in selected])
    costs['ecL']['original_ec0_GPU_hours']=207.1988
    costs['ecL']['cumulative_GPU_hours']=207.1988+costs['ecL']['new_training_and_diagnostic_GPU_hours']
    (dest/'training_cost.json').write_text(json.dumps(costs,indent=2)+'\n')
    lines=['# EC extension / optimizer-only ablation', '',
           'Development results use fixed benchmark-family weights and a shared invalid-pair mask. All is reported separately.', '',
           '| Model | Unseen ASR (%) | Trained ASR (%) | Unseen AUC ×100 |', '|---|---:|---:|---:|']
    for name in models:
        u=models[name]['unseen']['benchmark_weighted'];t=models[name]['trained']['benchmark_weighted']
        lines.append(f'| {"e4bF" if name=="ebf" else name} | {u["ASR"]*100:.3f} | {t["ASR"]*100:.3f} | {u["AUC_exact"]*100:.3f} |')
    lines+=['','Gain contrast: `(ecL − ec0) − (e4L − e4)`.']
    for split,r in contrast['splits'].items():
        lines.append(f'- {split}: {r["difference_pp"]:+.3f} pp, 95% task-bootstrap CI [{r["ci95_pp"][0]:+.3f}, {r["ci95_pp"][1]:+.3f}].')
    lines+=['','EC development curve has measured endpoints at150/250; connecting lines do not imply intermediate evaluations.',
            'Complete category metrics, Steps, FT, pass@k, budget curves and task comparisons: `paper_metrics.json`.',
            'Training curves: `training_curves.csv`, `curves.png`, `curves.pdf`.',
            'All evaluation artifacts: `outputs/eval/ec_phase2_all/extensions/ecL/`.',
            'Task-bootstrap intervals condition on these fixed training runs. No score-based checkpoint selection.',
            'Optimizer reset effects must be interpreted with their confidence interval; nonsignificance is not equivalence.']
    (dest/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(dest/'report.md'),gain_contrast=contrast['splits'],cost=costs),indent=2))


if __name__=='__main__':main()
