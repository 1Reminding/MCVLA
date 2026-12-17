"""MCU Mini extension: replay the original 300 trials with three additional policies."""
import errno
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback
from collections import defaultdict

import numpy as np
import ec_benchmark_queue as q

require, sha, write, ec = q.require, q.sha, q.write, q.ec
require(q.MINI and q.NAMES == ['GROW', 'ec1', 'ecL'], 'Select original mini')
HERE = Path(__file__).resolve()
OLD, ORIGINAL, ORIGINAL_CPU = q.OUT, q.PLAN, q.CPU
OUT = q.ROOT / 'outputs/eval/ec_mcu_mini_extra_20261215'
PRE = OUT / 'preparation'
PREVIOUS = list(q.NAMES)
EXTRA = ['e4', 'e4b', 'ec0']
ROSTER = ['GROW', 'e4', 'e4b', 'ec0', 'ec1', 'ecL']
PAIRS = {'RL150': ['e4', 'e4b'], 'EC150': ['ec0', 'ec1']}
GROUPS = ['collection', 'gui', 'combat']
TRIALS = 'addf15802cfa5bca7ced2bfde67b3ba920bae32c796f6397dcbbd2f8233c2f13'
standard_first, read_once = q.first_batch, q.read


def read(path):
    for attempt in range(9):
        try:
            return read_once(path)
        except OSError as err:
            if err.errno != errno.ESTALE or attempt == 8:
                raise
            time.sleep(0.5 * (attempt+1))


q.read = read


def original_data():
    p = q.load()
    saved = read(OLD/'complete.json')
    ref = OLD/'mini/analysis.json'
    require(p['trials_sha256'] == TRIALS and p['models'] == PREVIOUS and p['repeats'] == 10
            and p['difficulty'] == 'zero' and saved['analysis_sha256'] == sha(ref)
            and saved['phase'] == 'mini_complete' and saved['formal'] == 900, 'Prior run changed')
    data = {m: q.validate_rows(OLD/'mini'/m, p, m) for m in PREVIOUS}
    old = read(ref)
    recalculated = q.suite.summarize(data)
    require(all(old[k] == v for k,v in recalculated.items()), 'Original metrics disagree')
    return data


def check_first(folder, plan, model):
    standard_first(folder, plan, model)
    proof = folder/'matched_inputs.json'
    if proof.exists() or not (folder/'startup.json').exists():
        return
    checked = 0
    for rank in range(8):
        here = folder/f'worker{rank}'
        fresh = q.prefix(here/'requests.jsonl', 8)
        if len(fresh) < 8:
            return
        for base in PREVIOUS:
            ref = OLD/'mini'/base/f'worker{rank}'
            opts = read(ref/'engine.json')['options']
            require(opts['model'] == str(q.MODELS[base]) and
                    dict(opts, model=str(q.MODELS[model])) == read(here/'engine.json')['options'], 'Engine mismatch')
            gold = {r['trial_id']:r for r in q.prefix(ref/'requests.jsonl',8) if r['turn']==0}
            for r in fresh:
                if r['turn'] or r['trial_id'] not in gold:
                    continue
                require(all(r[k] == gold[r['trial_id']][k] for k in
                        ('sampling_seed','prompt_sha256','prompt_token_ids','image_size')), 'Input mismatch')
                checked += 1
    require(checked > 0, 'Missing reference inputs')
    write(proof, dict(utc=ec.stamp(), model=model, references=PREVIOUS,
                      first_request_comparisons=checked, engine_comparisons=24))


def install():
    q.OUT, q.PRE, q.HERE = OUT, PRE, HERE
    q.PLAN, q.CPU = PRE/'plan.json', PRE/'acceptance.json'
    q.NAMES = q.suite.SELECTED = EXTRA
    q.first_batch = check_first


def score(data):
    require(set(data) == set(ROSTER), 'Missing models')
    kept, invalid = q.suite.metrics.common_cohort(data)
    def metric(rows):
        s = q.suite.metrics.stats(rows)
        for k in ('pass_at_8','pass_at_8_note'):
            s.pop(k)
        require(abs(s['ASR'] - s['success_by_budget']['600']) < 1e-10, 'Budget endpoint drift')
        return s
    def avg(x,y):
        z = {k: (x[k]+y[k])/2 if None not in (x[k],y[k]) else None for k in
             ('ASR','Steps_success_pooled','FT_record','normalized_AUC_0_600')}
        z['success_by_budget'] = {b: (v+y['success_by_budget'][b])/2 for b,v in x['success_by_budget'].items()}
        return z
    models = {}
    for m in ROSTER:
        rows = list(kept[m].values())
        groups = {g:metric([r for r in rows if r['report_group']==g]) for g in GROUPS}
        s = metric(rows)
        require(s['unique_task_names']==s['records']==30 and all(x['records']==10 for x in groups.values())
                and abs(s['ASR']-np.mean([x['ASR'] for x in groups.values()]))<1e-10, 'Lost Mini task')
        models[m] = dict(groups=groups,overall=s)
    for m,(a,b) in PAIRS.items():
        x,y = models[a], models[b]
        models[m] = dict(models=[a,b],overall=avg(x['overall'],y['overall']),
            groups={g:avg(x['groups'][g],y['groups'][g]) for g in GROUPS})
    contrasts = {}
    for left,right in [('ec0','e4'),('ec1','e4b'),('EC150','RL150'),('ecL','ec0')]:
        rng = np.random.default_rng(20261215)
        diffs = {g:defaultdict(list) for g in GROUPS}
        for tid,r in kept['GROW'].items():
            def hit(label):
                mm = PAIRS.get(label, [label])
                return sum(int(kept[m][tid]['success']) for m in mm)/len(mm)
            diffs[r['report_group']][r['task']].append(hit(left)-hit(right))
        points = np.array([[np.mean(v[t]) for t in sorted(v)] for v in diffs.values()])
        sims = np.stack([rng.choice(p,size=(10000,10)).mean(1) for p in points])
        def interval(x,y):
            return dict(delta_pp=float(x.mean()*100),ci95_pp=np.percentile(y*100,[2.5,97.5]).tolist(),
                        wtl=[int((x>0).sum()),int((x==0).sum()),int((x<0).sum())])
        tests = {g:interval(x,y) for g,x,y in zip(GROUPS,points,sims)}
        tests['overall'] = interval(points,sims.mean(0))
        require(abs(points.mean()-models[left]['overall']['ASR']+models[right]['overall']['ASR'])<1e-9,'Paired discrepancy')
        contrasts[left+'-'+right] = tests
    return dict(suite='mini',scheduled=300,formal=1800,additional=900,
                retained_per_model=len(kept['GROW']),invalid=invalid,models=models,comparisons=contrasts,
                bootstrap='10000 stratified paired task resamples, seed 20261215, fixed checkpoints',
                retries={m:sum(x['attempt_count']-1 for x in d.values()) for m,d in data.items()})


def summary_table(report):
    lines = ['# MCU Mini 六模型补测','',f"每个模型共同有效 {report['retained_per_model']} / 300 局，30 项等权。两次训练均值仅包含 150 次更新的检查点。", '',
             '| 模型 | 采集 % | GUI % | 战斗 % | ASR % | FT % | 成功局步数 | nAUC % |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,v in report['models'].items():
        x = v['overall']
        cols = [v['groups'][g]['ASR'] for g in GROUPS]+[x['ASR'],x['FT_record']]
        steps = x['Steps_success_pooled']
        vals = [f'{100*a:.2f}' for a in cols]+['—' if steps is None else f'{steps:.1f}', f"{100*x['normalized_AUC_0_600']:.2f}"]
        lines.append('| '+' | '.join([m]+vals)+' |')
    lines += ['', '## 模型间差值及 95% 配对任务区间，百分点','',
              '| 比较 | 总体 | 采集 | GUI | 战斗 |','|---|---:|---:|---:|---:|']
    for name,items in report['comparisons'].items():
        vals = [name]
        for k in ['overall',*GROUPS]:
            x = items[k]
            a,b = x['ci95_pp']
            vals.append(f"{x['delta_pp']:+.2f} [{a:+.2f}, {b:+.2f}]")
        lines.append('| '+' | '.join(vals)+' |')
    lines += ['', '## 预算成功率，%','','| 模型 | 100 | 200 | 300 | 400 | 600 |','|---|---:|---:|---:|---:|---:|']
    for m,v in report['models'].items():
        vals = [f'{100*a:.2f}' for a in v['overall']['success_by_budget'].values()]
        lines.append('| '+' | '.join([m]+vals)+' |')
    return '\n'.join(lines)+'\n'


def check_models():
    receipt = read(PRE/'models.json')
    require(receipt['original_sha256']==sha(ORIGINAL) and receipt['trials']==TRIALS and
            receipt['full_rehash']==EXTRA and receipt['models']==q.receipt()['models'], 'Model receipts differ')
    for m in EXTRA:
        require(q.checkpoint(m)==receipt['models'][m],'Checkpoint drift '+m)
    require(len({item['weights'] for item in receipt['models'].values()})==6, 'Duplicate weights')


def prepare():
    require(not (PRE/'acceptance.json').exists() and not (OUT/'process.json').exists(), 'Existing preflight')
    old = original_data()
    check_models()
    plan = dict(read(ORIGINAL),models=EXTRA)
    install()
    require(plan==q.suite.compile_plan(), 'Mini protocol drift')
    fake = {**old,**{m:{i:dict(r,model_id=m) for i,r in old[base].items()} for m,base in zip(EXTRA,PREVIOUS)}}
    s = score(fake)
    require(s['retained_per_model']==300 and s['models']['GROW']['overall']['ASR']==s['models']['e4']['overall']['ASR'], 'Fixture')
    for m in PREVIOUS:
        require(s['models'][m]['overall']==read(OLD/'mini/analysis.json')['models'][m]['overall'], 'Prior score')
    fake['e4'][plan['trials'][0]['trial_id']]['status']='invalid'
    s = score(fake)
    require(s['retained_per_model']==299 and len(summary_table(s))>400, 'Mask check')
    json.dumps(s,allow_nan=False)
    write(q.PLAN,plan)
    files = dict(read(ORIGINAL_CPU)['files'])
    for f in (HERE,ORIGINAL,ORIGINAL_CPU,OLD/'complete.json',OLD/'mini/analysis.json',PRE/'models.json',q.PLAN):
        files[str(f.relative_to(q.ROOT))] = sha(f)
    write(q.CPU,dict(utc=ec.stamp(),accepted=True,models=EXTRA,scheduled=900,combined=1800,
         trials_sha256=TRIALS,files=files,tests=['replay all 300','rescore previous 900','six-arm paired summary','invalid mask']))
    require(q.load()==plan,'Preflight mismatch')
    print('Mini CPU accepted',TRIALS,flush=True)


def run():
    with q.LOCK.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        require(not (OUT/'process.json').exists(), 'Already launched')
        old = original_data()
        check_models()
        install()
        require(q.load()==dict(read(ORIGINAL),models=EXTRA), 'Roster mismatch')
        start = time.monotonic()
        write(OUT/'process.json',dict(pid=os.getpid(),utc=ec.stamp(),models=EXTRA,formal=900,
                                      proc_start_ticks=q.ticks(os.getpid()),receipt=sha(q.CPU)))
        for m in EXTRA:
            old[m]=q.run_model(m)
            require((OUT/'mini'/m/'matched_inputs.json').exists(), 'Input comparison missing')
        report = score(old)
        report['utc']=ec.stamp()
        folder=OUT/'mini'
        (folder/'table.md').write_text(summary_table(report))
        write(folder/'analysis.json',report)
        elapsed=time.monotonic()-start
        done=dict(phase='mini_extra_complete',utc=ec.stamp(),models=EXTRA,formal=900,combined=1800,
                  retained_per_model=report['retained_per_model'],analysis_sha256=sha(folder/'analysis.json'),
                  wall_seconds=elapsed,reserved_GPU_hours=elapsed*8/3600)
        write(OUT/'complete.json',done)
        write(OUT/'status.json',done)


if __name__=='__main__':
    if sys.argv[2:]==['prepare']:
        prepare()
    elif sys.argv[2:]==['run']:
        try:
            run()
        except BaseException:
            write(OUT/'failure.json',dict(phase='failed',utc=ec.stamp(),error=traceback.format_exc()))
            raise
    elif sys.argv[2]=='worker':
        model,rank=sys.argv[3:]
        install()
        try:
            q.worker(model,int(rank))
        except BaseException:
            write(OUT/'mini'/model/f'failure{rank}.json',dict(utc=ec.stamp(),error=traceback.format_exc()))
            raise
    else:
        raise SystemExit('mini prepare|run')

