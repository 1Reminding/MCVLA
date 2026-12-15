"""Paired, task-level uncertainty for the frozen comparisons. Percent and percentage points."""
import json,csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
out=Path(__file__).resolve().parent
base=out.parents[2]/'outputs/eval'
read=lambda p:json.loads(p.read_text())
rows=lambda k:list(csv.DictReader((out/(k+'_tasks.csv')).open()))
tables={k:rows(k) for k in ['mini','hard','zero','zero_cross','hard_cross']}
groups=['collection','gui','combat']
def crossed(r):
    return 100*(float(r['EC150'])-float(r['RL150']))
def est(k,method='EC150',control='RL150'):
    left=tables['hard_cross'] if k=='shrinkage' else tables[k]
    right=tables['zero_cross'] if k=='shrinkage' else None
    values=defaultdict(lambda:defaultdict(list))
    for i,row in enumerate(left):
        delta=100*(float(row[method])-float(row[control]))
        if right:
            assert right[i]['record']==row['record']
            delta-=crossed(right[i])
        values[row['group']][row['task']].append(delta)
    rng=np.random.default_rng(20261213)
    def result(mean,draws):
        lo,hi=np.quantile(draws,[.025,.975])
        return [round(float(x),4) for x in [mean,lo,hi]]
    strata={}
    macro=np.zeros(10000)
    points=[]
    for g in groups:
        # Reproduce the archived hard summary's name insertion order by worker and trial.
        if k=='hard':
            bad=set(read(base/'ec_robust_20261213/hard/analysis.json')['invalid']['trial_ids'])
            def ordering(entry):
                rec=entry['record']
                return min((i%8,i) for j in range(3) if rec+'_r'+str(j) not in bad
                        for i in [int(rec.rsplit('_',1)[1])*3+j])
            names=list(dict.fromkeys(x['task'] for x in sorted(left,key=ordering) if x['group']==g))
            a=np.array([[sum(values[g][name]),len(values[g][name])] for name in names])
        else:
            a=np.array([[sum(xs),len(xs)] for xs in values[g].values()])
        draws=np.zeros(len(macro))
        for start in range(0,len(macro),250):
            t=a[rng.integers(0,len(a),size=(250,len(a)))].sum(axis=1)
            draws[start:start+250]=t[:,0]/t[:,1]
        points.append(a[:,0].sum()/a[:,1].sum())
        strata[g]=result(points[-1],draws)
        macro+=draws/3
    return dict(macro=result(np.mean(points),macro),**strata)
tests={}
for k in ['zero','hard','shrinkage','mini']:
    comparisons=[('ec1','GROW'),('ecL','GROW'),('ec1','ecL')] if k=='mini' else [('EC150','RL150'),('ec0','e4'),('ec1','e4b'),('ecL','ec0')]
    if k=='shrinkage':comparisons=comparisons[:1]
    tests[k]={}
    for m,c in comparisons:
        e=est(k,m,c)
        tests[k][m+'-'+c]=e
        print(k,m,c,e['macro'],e['gui'] if k!='shrinkage' else e['combat'])
print('hard',tests['hard']['EC150-RL150'])
a={}
for gr in ('hard','mini'):
    folder=base/('ec_robust_20261213/hard' if gr=='hard' else 'ec_mcu_mini_20261213/mini')
    info=read(folder/'analysis.json')
    print(gr,info.get('retry_episodes',info.get('retries')),info.get('inventory_agreement'))
    raw={}
    for m in (['GROW','ec1','ecL'] if gr=='mini' else ['GROW','ec1','ecL','ec0','e4','e4b']):
        raw[m]={}
        for f in (folder/m).glob('worker?/results.jsonl'):
            for line in f.open():
                r=json.loads(line)
                if r['trial_id'] in info['invalid']['trial_ids']:continue
                raw[m][r['trial_id']]=(int(r['success']),r['environment_action_steps'])
    a[gr]={}
    for m,c in ([('ec1','GROW'),('ecL','GROW'),('ec1','ecL')] if gr=='mini' else [('ec1','GROW'),('ec0','e4'),('ec1','e4b'),('ecL','ec0')]):
        both=[(v[1],raw[c][tid][1]) for tid,v in raw[m].items() if v[0] and raw[c][tid][0]]
        rel=Counter('win' if float(t[m])>float(t[c]) else 'tie' if t[m]==t[c] else 'loss' for t in tables[gr])
        g=dict(n=len(both),both_steps=[round(float(x),2) for x in np.mean(both,axis=0)],record_wtl=rel)
        print(gr,m,c,g)
        a[gr][m+'-'+c]=g
subs={}
for k in ['hard','zero','mini']:
    rr=tables[k]
    for key in ['category','in_rl_pool']:
        for label in sorted({x[key] for x in rr}):
            select=[r for r in rr if r[key]==label]
            mlist=['GROW','ec1','ecL'] if k=='mini' else ['RL150','EC150']
            z={m:round(np.mean([100*float(x[m]) for x in select]),2) for m in mlist}
            subs[f'{k}_{label}']=dict(count=len(select),task_equal=z)
            if k=='hard' or (k=='mini' and key=='in_rl_pool'):print(k,label,len(select),z)
(out/'paired_intervals.json').write_text(json.dumps(dict(method='point, 2.5%, 97.5%, 10000 paired task-name cluster resamples stratified by group, seed 20261213, unit pp, no training seed uncertainty',tests=tests,paired=a,subgroups=subs),indent=2)+'\n')

