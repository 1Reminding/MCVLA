"""Run only the three additional MineDojo checkpoints under the original protocol.

Usage: PYTHONHASHSEED=0 python scripts/eval/ec_dojo_extra.py minedojo300 prepare|queue
Source scripts/env.sh beforehand. Single-use, new paths only. No training.
"""
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from collections import Counter, defaultdict

import numpy as np
import ec_benchmark_queue as q
from ec_dojo_resume import robust_read as read
from ec_robust_plan import ROOT, ec, require, sha, write, checkpoint

HERE = Path(__file__).resolve()
PREVIOUS = ROOT/'outputs/eval/ec_minedojo300_20261214r1'
OUT = ROOT/'outputs/eval/ec_minedojo300_extra_20261215'
PRE = OUT/'preparation'
OLD_PLAN, OLD_CPU = q.PLAN, q.CPU
BASELINE = ['GROW','ec1','ecL']
EXTRA = ['e4','e4b','ec0']
ALL = ['GROW','e4','e4b','ec0','ec1','ecL']
SUITE = 'minedojo300'
require(q.NAME==SUITE and q.NAMES==BASELINE,'Wrong base configuration')
q.read = read


def install():
    # Change only this interpreter's paths and model roster. The worker, simulator,
    # seed functions, decoder and scorer come directly from the accepted release.
    q.HERE = HERE
    q.OUT = OUT
    q.NAMES = q.suite.SELECTED = EXTRA
    q.PLAN, q.CPU = PRE/'plan.json', PRE/'acceptance.json'


def previous_rows():
    old = q.load()
    complete = read(PREVIOUS/'complete.json')
    prior = PREVIOUS/SUITE
    require(complete['phase']=='minedojo300_complete' and complete['models']==BASELINE
            and complete['formal']==2700 and complete['analysis_sha256']==sha(prior/'analysis.json'),
            'Previous evaluation incomplete or changed')
    require(sha(OLD_PLAN)==read(PREVIOUS/'recovery.json')['plan_sha256'], 'Original plan drift')
    old_data = {m:q.validate_rows(prior/m,old,m) for m in BASELINE}
    recomputed = q.suite.summarize(old_data)
    report = read(prior/'analysis.json')
    require(all(report[k]==v for k,v in recomputed.items()), 'Original scoring changed')
    return old_data


def summarize(data):
    require(set(data)==set(ALL),'Missing checkpoints')
    retained,mask=q.suite.metrics.common_cohort(data)
    groups=['combat','harvest']
    stats={}
    for m in ALL:
        values=list(retained[m].values())
        g={k:q.suite.group_stats([r for r in values if r['report_group']==k]) for k in groups}
        overall=q.suite.group_stats(values)
        require(g['combat']['records']==200 and g['harvest']['records']==100 and
              abs(overall['ASR']-(2*g['combat']['ASR']+g['harvest']['ASR'])/3)<1e-10 and
              abs(overall['ASR']-overall['success_by_budget']['1000'])<1e-10, 'Wrong category or budget')
        stats[m]=dict(groups=g,overall=overall)
    def average(a,b):
        keys=['ASR','Steps_success_pooled','FT_record','normalized_AUC_0_1000']
        return {**{k:(a[k]+b[k])/2 if None not in (a[k],b[k]) else None for k in keys},
                'success_by_budget':{k:(v+b['success_by_budget'][k])/2 for k,v in a['success_by_budget'].items()}}
    for label,a,b in [('RL150','e4','e4b'),('EC150','ec0','ec1')]:
        stats[label]=dict(models=[a,b],overall=average(stats[a]['overall'],stats[b]['overall']),
            groups={g:average(stats[a]['groups'][g],stats[b]['groups'][g]) for g in groups})
    contrasts={}
    for method,base in [('ec0','e4'),('ec1','e4b'),('EC150','RL150'),('ecL','ec0')]:
        contrasts[method+'-'+base]={}
        for group in ['overall',*groups]:
            diffs=defaultdict(list)
            for tid,row in retained['GROW'].items():
                if group!='overall' and row['report_group']!=group:
                    continue
                def success(m):
                    arms=stats[m].get('models',[m])
                    return sum(int(retained[k][tid]['success']) for k in arms)/len(arms)
                diffs[row['task']].append(success(method)-success(base))
            d=np.array([np.mean(diffs[k]) for k in sorted(diffs)])
            rng=np.random.default_rng(0)
            sim=np.concatenate([d[rng.integers(len(d),size=(250,len(d)))].mean(axis=1) for _ in range(40)])
            def asr(m):
                st=stats[m]
                return (st['overall'] if group=='overall' else st['groups'][group])['ASR']
            require(abs(d.mean()-asr(method)+asr(base))<1e-10, 'Pairing drift')
            contrasts[method+'-'+base][group]=dict(delta_pp=100*float(d.mean()),
                ci95_pp=np.quantile(100*sim,[.025,.975]).tolist(),
                task_wtl=[int(sum(d>0)),int(sum(d==0)),int(sum(d<0))])
    return dict(suite=SUITE,models=stats,invalid=mask,retained_per_model=len(retained['GROW']),
            scheduled=900,formal=5400,additional=2700,comparisons=contrasts,
            paired_bootstrap='10000 task-name clusters, seed 0, fixed training checkpoints',
            retries={m:sum(r['attempt_count']-1 for r in data[m].values()) for m in ALL})


def compare_first(folder,plan,model):
    # The frozen validator covers the initial allocations, request contract and terminals.
    standard_start(folder,plan,model)
    proof=folder/'matched_inputs.json'
    if not (folder/'startup.json').exists() or proof.exists():
        return
    compared=0
    checked=0
    for rank in range(8):
        here=folder/f'worker{rank}'
        ref=PREVIOUS/SUITE/'ec1'/f'worker{rank}'
        o=read(ref/'engine.json')['options']
        require(o['model']==str(q.MODELS['ec1']), 'Reference engine')
        o['model']=str(q.MODELS[model])
        require(o==read(here/'engine.json')['options'],'Engine options changed')
        gold={r['trial_id']:r for r in q.prefix(ref/'requests.jsonl',8)}
        trials=plan['trials'][rank::8][:8]
        for t,r in zip(trials,q.prefix(here/'initializations.jsonl',8)):
            info=r['info']
            if not info.get('infra_error'):
                require(info['plan_sha256']==t['plan_sha256'] and info['world_seed']==t['world_seed']
                        and info['task_rng_seed']==t['reset_seed'],'Reset mismatch')
                checked+=1
        for r in q.prefix(here/'requests.jsonl',8):
            if r['turn']==0 and r['trial_id'] in gold:
                expected=gold[r['trial_id']]
                require(all(r[k]==expected[k] for k in ('sampling_seed','image_size','prompt_sha256',
                    'prompt_token_ids','turn')), 'Original input mismatch')
                compared+=1
    require(checked>0 and compared>0,'No comparable input')
    write(proof,dict(utc=ec.stamp(),reference='ec1',model=model,reset_checks=checked,
                     prompt_token_seed_checks=compared,matched_engine_configs=8,extra_probe_episodes=0))


standard_start=q.first_batch


def prepare():
    require(not (OUT/'process.json').exists() and not (PRE/'acceptance.json').exists(),'Already initialized')
    original=read(OLD_PLAN)
    checks=read(PRE/'models.json')
    require(checks['verified_sha256'] and checks['original_sha256']==sha(OLD_PLAN)
            and checks['replayed']==original['trials_sha256'],'Missing replay')
    expected=q.receipt()['models']
    require(len({expected[m]['weights'] for m in ALL})==6,'Duplicate model')
    for m in EXTRA:
        require(expected[m]==checks['models'][m]==checkpoint(m),'Model mismatch '+m)
    for name in ['tokenizer.json','tokenizer_config.json','preprocessor_config.json','chat_template.json']:
        require(len({expected[m]['files'][name][2] for m in ALL})==1,'Input processor drift '+name)
    prior=previous_rows()
    plan=dict(original,models=EXTRA)
    require(plan['repeats']==3 and plan['maximum_steps']==1000 and plan['native_ms']==50 and
            plan['input_size']==[640,360] and plan['render_size']==[864,480], 'Protocol mismatch')
    require(Counter(t['report_group'] for t in plan['trials'])==dict(combat=600,harvest=300),'Coverage')
    require(all(t['inference_seed']==2030000019+i and t['trial_index']==i
            and q.suite.sampling_kwargs(t,999)['seed']==2030000019+i+2394*999
            for i,t in enumerate(plan['trials'])), 'Wrong request streams')
    require(len({t['trial_id'] for t in plan['trials']})==900 and
            len({(t['world_seed'],t['reset_seed']) for t in plan['trials']})==900,'Repeated trial')
    # Dry test of the six-way exclusion mask and matched averages. No game or model is started.
    sample={**prior,**{m:dict(prior['GROW']) for m in EXTRA}}
    first=plan['trials'][0]['trial_id']
    sample['e4'][first]=dict(sample['e4'][first],status='invalid')
    test=summarize(sample)
    require(test['retained_per_model']==899 and test['invalid']['trial_ids']==[first],
            'Common invalid mask failed')
    json.dumps(test,allow_nan=False)
    write(PRE/'plan.json',plan)
    files=dict(read(OLD_CPU)['files'])
    for path in (HERE,ROOT/'scripts/eval/ec_dojo_resume.py',OLD_CPU,OLD_PLAN,
          PRE/'plan.json',PRE/'models.json',PREVIOUS/'complete.json',PREVIOUS/SUITE/'analysis.json'):
        files[str(path.relative_to(ROOT))]=sha(path)
    install()
    require(q.load_plan()==plan and q.suite.schedule()==plan,'Independent trial replay changed')
    require([k for k in plan if original[k]!=plan[k]]==['models'],'Other parameters changed')
    write(q.CPU,dict(accepted=True,utc=ec.stamp(),models=EXTRA,suite=SUITE,scheduled=2700,
            prior_models=BASELINE,per_model=900,trials_sha256=plan['trials_sha256'],
            only_changed_plan_field='models',files=files,synthetic_mask_test=True,
            prior_results_reproduced=True,first_batch_required=True))
    q.load()
    print('Accepted',EXTRA,plan['trials_sha256'],sha(q.CPU),flush=True)

def finish(data,elapsed):
    result=summarize(data)
    folder=OUT/SUITE
    result.update(utc=ec.stamp(),prior_dir=str(PREVIOUS),common_mask_models=ALL)
    write(folder/'analysis.json',result)
    lines=['# MineDojo-300 六模型对照','',
        f"每个模型共同有效 {result['retained_per_model']} / 900 局，按 300 个任务等权。",
        '两次训练的均值只包括 150 步模型。ecL 为 250 步，单列。','',
        '| 模型 | 战斗 % | 采集 % | 总体 % | FT % | 成功平均步数 |','|---|---:|---:|---:|---:|---:|']
    for m,st in result['models'].items():
        overall=st['overall']
        vals=[st['groups'][g]['ASR'] for g in ['combat','harvest']]+[overall['ASR'],overall['FT_record']]
        steps=overall['Steps_success_pooled']
        lines.append('| '+' | '.join([m]+[f'{100*x:.2f}' for x in vals]+['—' if steps is None else f'{steps:.1f}'])+' |')
    lines.extend(['','## 配对差值与 95% 任务重采样区间（百分点）','',
        '| 比较 | 总体 | 战斗 | 采集 |','|---|---:|---:|---:|'])
    def diff(x):
        lo,hi=x['ci95_pp']
        return f"{x['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    for key,v in result['comparisons'].items():
        lines.append('| '+' | '.join([key]+[diff(v[k]) for k in ('overall','combat','harvest')])+' |')
    lines.extend(['','## 步数预算下的成功率（%）','',
            '| 模型 | 100 | 200 | 300 | 400 | 600 | 800 | 1000 |','|---|'+'---:|'*7])
    for m,st in result['models'].items():
        lines.append('| '+' | '.join([m]+[f'{v*100:.2f}' for v in st['overall']['success_by_budget'].values()])+' |')
    (folder/'table.md').write_text('\n'.join(lines)+'\n')
    completed=dict(phase='minedojo300_extra_complete',utc=ec.stamp(),models=EXTRA,formal=2700,combined=5400,
        retained_per_model=result['retained_per_model'],analysis_sha256=sha(folder/'analysis.json'),
        wall_seconds=elapsed,reserved_GPU_hours=elapsed*8/3600)
    write(OUT/'complete.json',completed)
    write(OUT/'status.json',completed)


def queue():
    with (OUT/'queue.lock').open('a') as local,q.LOCK.open('a') as lock:
        for handle in (local,lock):
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (OUT/'process.json').exists(),'Already launched')
        data=previous_rows()
        install()
        q.first_batch=compare_first
        plan=q.load()
        require(plan==dict(read(OLD_PLAN),models=EXTRA),'Changed prior trial list')
        write(OUT/'process.json',dict(pid=os.getpid(),proc_start_ticks=q.ticks(os.getpid()),utc=ec.stamp(),
             models=EXTRA,formal=2700,receipt=sha(q.CPU),previous=str(PREVIOUS)))
        start=time.monotonic()
        def stop(signum,frame):
            raise SystemExit(128+signum)
        signal.signal(signal.SIGTERM,stop)
        try:
            for m in EXTRA:
                print(ec.stamp(),'starting',m,flush=True)
                data[m]=q.run_model(m)
                require((OUT/SUITE/m/'matched_inputs.json').exists(),'First batch not paired')
            finish(data,time.monotonic()-start)
        except BaseException:
            failure=dict(utc=ec.stamp(),phase='stopped',error=traceback.format_exc())
            if (OUT/'status.json').exists():
                failure['last']=read(OUT/'status.json')
            write(OUT/'failure.json',failure)
            write(OUT/'status.json',failure)
            raise


if __name__=='__main__':
    if sys.argv[2:]==['prepare']:
        prepare()
    elif sys.argv[2:]==['queue']:
        queue()
    elif sys.argv[2]=='worker':
        install()
        model,rank=sys.argv[3:]
        try:
            q.worker(model,int(rank))
        except BaseException:
            write(OUT/SUITE/model/f'failure{rank}.json',dict(utc=ec.stamp(),error=traceback.format_exc()))
            raise
    else:
        raise SystemExit('minedojo300 prepare|queue')

