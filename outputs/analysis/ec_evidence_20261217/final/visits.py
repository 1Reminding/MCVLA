"""How many scheduled task updates, and how much of the next SFT dataset is historical?"""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import csv,json
p=Path(__file__).resolve().parent
root=p.parents[3]
run=root/'outputs/rl_runs'
sft=root/'outputs/sft'
mc=p.parents[1]/'ec_eval_review_20261214T1431Z'
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def save(n,data):
    with (p/(n+'.csv')).open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
load=lambda f:json.loads(f.read_text())
pool=set(load(root/'configs/ec_train_pool_tasks.json'))
def tr(m):
    res={}
    for tag in ([m] if m.startswith('e4') else [m+'s'+str(j) for j in range(1,7)]):
        for line in (run/tag/'episodes.jsonl').open():
            q=json.loads(line)
            if q['split']=='train':
                k=q['round'],q['env_id']
                assert k not in res
                res[k]=(q['task'],q['seed'],q['excluded_from_update'],int(q['won']),q['turns'])
    assert len(res)==9600
    return res
v=[];st=[];coverage=[];a=rows(p/'supervision_stage.csv')
pairs=[('e4','ec0'),('e4b','ec1')]
for base,m in pairs:
    rb,em=tr(base),tr(m)
    assert all(rb[k][:2]==em[k][:2] for k in rb)
    sched=defaultdict(set);valid=defaultdict(set);win=defaultdict(set)
    for (r,i),(t,_,excluded,hit,turns) in em.items():
        sched[t].add(r)
        if not excluded:
            valid[t].add(r)
            if hit:win[t].add(r)
    assert set(sched)==pool
    included=Counter(); old=Counter()
    for j in range(1,7):
        summary=load(sft/(m+'_s'+str(j)+'_data.jsonl.summary.json'))
        counts={t:q['selected_rows'] for t,q in summary['per_task'].items() if q['selected_rows']}
        active={t for t,x in sched.items() if any(25*(j-1)<=r<25*j for r in x)}
        names=set(counts)
        assert names=={t for t,x in win.items() if any(r<25*j for r in x)}
        history=names-active
        included.update(names);old.update(history)
        rowsold=sum(counts[t] for t in history)
        st.append(dict(model=m,stage=j,rl_task_names_scheduled=len(active),sft_tasks=len(names),sft_not_scheduled_this_segment=len(history),
                       only_historical_rows=rowsold,rows=summary['samples'],share_old_tasks=100*len(history)/len(names)))
    hist=Counter(len(w) for w in sched.values())
    print(m,hist,'valid',Counter(len(w) for w in valid.values()))
    print('last',st[-1], 'old tasks in corpus',len(old),'no success',len(pool-set(included)))
    for t in sorted(pool):
        v.append(dict(model=m,task=t,scheduled=len(sched[t]),valid=len(valid[t]),successful_updates=len(win[t]),sft_rounds=included[t],sft_no_recent_update=old[t]))
    for key,fn in [('one_or_two',lambda t:len(sched[t])<=2),('three_or_more',lambda t:len(sched[t])>=3),('all',lambda t:True)]:
        sub=[t for t in pool if fn(t)]
        coverage.append(dict(model=m,stratum=key,n=len(sub),in_any_sft=sum(included[t]>0 for t in sub),at_least_once_no_recent=sum(old[t]>0 for t in sub),mean_sft=np.mean([included[t] for t in sub]),avg_history_only=np.mean([old[t] for t in sub])))
save('replay_by_task',v);save('replay_stages',st);save('visit_summary',coverage)
for q in coverage:print(q)
# Exploratory association by ex ante paired scheduling frequency. The two sequences
# can differ in visit count, therefore estimate each separately and average with
# paired task-name resampling. No selection on whether the task was ever solved.
visit={(q['model'],q['task']):q['scheduled'] for q in v}
sets=[]
for level in ['zero','hard']:
    tasks=[r for r in rows(mc/(level+'_tasks.csv')) if r['task'] in pool]
    assert len(tasks)==509 and len(set(r['task'] for r in tasks))==506
    new=[]
    for tag,threshold in [('one_or_two',lambda k:k<=2),('three_or_more',lambda k:k>=3)]:
        seed=np.random.default_rng(20261216)
        series=[]
        for g in ['collection','gui','combat']:
            agg=defaultdict(list)
            for r in tasks:
                if r['group']!=g:continue
                agg[r['task']].append([[float(threshold(visit[m,r['task']])),float(r[b]),float(r[m])] for b,m in pairs])
            x=[]
            for t,vs in agg.items():
                arr=np.array(vs);arr[:,:,1:]*=arr[:,:,:1]
                x.append(arr.sum(0))
            X=np.stack(x)
            W=np.zeros((10001,2,3))
            W[0]=X.sum(0)
            for i in range(1,len(W),200):W[i:i+200]=X[seed.integers(len(X),size=(200,len(X)))].sum(1)
            assert np.all(W[0,:,0]>0)
            with np.errstate(invalid='ignore'):y=(W[:,:,2]-W[:,:,1])/W[:,:,0]*100
            series.append(y)
            u=y.mean(axis=1)
            lo,hi=np.nanpercentile(u[1:],[2.5,97.5])
            sets.append(dict(suite=level,stratum=tag,category=g,n0=int(W[0,0,0]),n1=int(W[0,1,0]),delta=u[0],lo=lo,hi=hi,n_resamples=int(np.isfinite(u[1:]).sum())))
        u=np.mean(series,axis=(0,2))
        lo,hi=np.nanpercentile(u[1:],[2.5,97.5])
        new.append(u)
        sets.append(dict(suite=level,stratum=tag,category='macro',n0='',n1='',delta=u[0],lo=lo,hi=hi,n_resamples=int(np.isfinite(u[1:]).sum())))
    u=new[0]-new[1]
    lo,hi=np.nanpercentile(u[1:],[2.5,97.5])
    sets.append(dict(suite=level,stratum='rare_minus_frequent',category='macro',n0='',n1='',delta=u[0],lo=lo,hi=hi,n_resamples=int(np.isfinite(u[1:]).sum())))
    print(level,[s for s in sets if s['suite']==level and s['category']=='macro'])
save('visit_effect',sets)

