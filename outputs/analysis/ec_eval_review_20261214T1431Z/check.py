"""Recompute macro curves and paired comparisons from frozen episode logs."""
from pathlib import Path
import sys, json, csv
from collections import defaultdict,Counter
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
import ec_robust_report as r
import ec_robust_worker as w
import ec_robust_plan as p
from ec_robust_plan import read,ec,base,sha,write
models=list(p.MODELS)
mini=['GROW','ec1','ecL']
groups=['collection','gui','combat']
sys.argv=['review','mini']
import ec_benchmark_queue as q
assert q.load()['models']==mini
mp=q.load_plan()
hp=w.load('hard')
zp=base.frozen_check()
assert read(q.OUT/'complete.json')['analysis_sha256']==sha(q.OUT/'mini/analysis.json')
assert read(root/'outputs/eval/ec_minedojo300_20261213/handoff.json')['previous']['analysis_sha256']==sha(q.OUT/'mini/analysis.json')
assert read(q.OUT/'handoff.json')['previous']['analysis_sha256']==sha(p.OUT/'hard/analysis.json')
X={}
for k,plan,folder,labels in [('hard',hp,p.OUT/'hard',models),('mini',mp,q.OUT/'mini',mini),('zero',zp,base.BASE,models)]:
    raw={}
    for m in labels:
        if k!='zero':
            done=read(folder/m/'complete.json')
            assert all(v==0 for v in done['children'].values()) and done['accepted_first_batch']
        if k=='mini':
            raw[m]=q.validate_rows(folder/m,plan,m)
        else:
            raw[m]=r.rows_for(folder,plan,m,k=='zero')
    X[k]=raw
    print(k,'verified',len(raw),len(raw[labels[0]]),flush=True)
common,cmask=r.metrics.common_cohort({k+'_'+m:v for k in ('hard','zero') for m,v in X[k].items()})
cohorts={}
masks={}
for k,raw in X.items():
    cohorts[k],masks[k]=r.metrics.common_cohort(raw)
for k in ('hard','zero'):
    cohorts[k+'_cross']={m:common[k+'_'+m] for m in models}
stats={}
curves={}
records={}
metric_csv=[]
def curve(rows):
    n=Counter(v['record_id'] for v in rows)
    a=np.zeros(601)
    for v in rows:
        if v['success']:
            a[v['environment_action_steps']]+=1/n[v['record_id']]/len(n)
    return 100*np.cumsum(a)
def simple(rows):
    cc=curve(rows)
    hits=[v for v in rows if v['success']]
    return dict(ASR=cc[-1],auc=float(np.mean(cc[:-1])),steps=float(np.mean([x['environment_action_steps'] for x in hits])),
        successful=len(hits),episodes=len(rows),calls=sum(x['inference_calls'] for x in rows),
        invalid_action_calls=sum(x['invalid_action_calls'] for x in rows),FT=100*len({x['task'] for x in hits})/len({x['task'] for x in rows}))
for k,co in cohorts.items():
    M=list(co)
    curves[k]={}
    stats[k]={}
    records[k]=defaultdict(lambda:defaultdict(list))
    for m,d in co.items():
        rr=list(d.values())
        gg={g:[v for v in rr if v['report_group']==g] for g in groups}
        curves[k][m]={g:curve(v) for g,v in gg.items()}
        mc=curves[k][m]['macro']=np.mean(list(curves[k][m].values()),axis=0)
        stats[k][m]=dict(macro=mc[-1],auc=mc[:-1].mean(),groups={g:simple(v) for g,v in gg.items()},pooled=simple(rr))
        for v in rr:
            key=(v['report_group'],v['task'],v['record_id'],v['seen_in_current_rl_pool'],v.get('report_category',''))
            records[k][key][m].append(int(v['success']))
    if k!='mini':
        for name,arms in [('RL150',['e4','e4b']),('EC150',['ec0','ec1'])]:
            curves[k][name]={g:np.mean([curves[k][m][g] for m in arms],axis=0) for g in [*groups,'macro']}
            mc=curves[k][name]['macro']
            stats[k][name]=dict(macro=mc[-1],auc=mc[:-1].mean(),
               groups={g:{field:np.mean([stats[k][m]['groups'][g][field] for m in arms]) for field in ['ASR','steps','auc','FT']} for g in groups},
               pooled={field:np.mean([stats[k][m]['pooled'][field] for m in arms]) for field in ['ASR','steps','auc','FT']})
    for m,st in stats[k].items():
        metric_csv.append(dict(cohort=k,model=m,macro=st['macro'],**{g:st['groups'][g]['ASR'] for g in groups},
              macro_nauc=st['auc'],pooled_success_steps=st['pooled']['steps'],FT_distinct=st['pooled']['FT'],
              **{f'b{b}':curves[k][m]['macro'][b] for b in [100,200,300,400,500,600]}))
    for key,dd in records[k].items():
        for m in M:dd[m]=float(np.mean(dd[m]))
        if k!='mini':
            dd['RL150']=(dd['e4']+dd['e4b'])/2
            dd['EC150']=(dd['ec0']+dd['ec1'])/2
assert len(next(iter(cohorts['hard_cross'].values())))==2390
for k,f in [('hard',p.OUT/'hard/analysis.json'),('mini',q.OUT/'mini/analysis.json')]:
    official=read(f)
    assert masks[k]==official['invalid']
    for m,x in stats[k].items():
        ref=official['models'][m]
        assert np.isclose(x['macro'],100*(ref['macro_ASR'] if k=='hard' else ref['overall']['ASR']))
        for g in groups:assert np.isclose(x['groups'][g]['ASR'],100*ref['groups'][g]['ASR'])
def save_csv(name,data):
    with (out/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
save_csv('metrics.csv',metric_csv)
save_csv('curves.csv',[dict(cohort=k,model=m,step=i,**{g:float(a[i]) for g,a in cc.items()})
    for k,aa in curves.items() for m,cc in aa.items() for i in range(601)])
for k,x in records.items():
    save_csv(k+'_tasks.csv',[dict(group=g,task=t,record=rid,in_rl_pool=seen,category=cat,**dict(arms)) for (g,t,rid,seen,cat),arms in sorted(x.items())])
write(out/'checked_scores.json',dict(stats=stats,masks=masks,paired_mask=cmask))
print('verified paired estimates',flush=True)

