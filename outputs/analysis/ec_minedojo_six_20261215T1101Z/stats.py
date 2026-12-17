"""Independent paired MineDojo-300 audit. Run in the project environment."""
from pathlib import Path
import os,sys,json,csv,hashlib
from collections import Counter,defaultdict
from itertools import combinations
from datetime import datetime,timezone
out=Path(__file__).resolve().parent
root=out.parents[2]
prior=root/'outputs/eval/ec_minedojo300_20261214r1'
extra=root/'outputs/eval/ec_minedojo300_extra_20261215r1'
sys.path.insert(0,str(root/'scripts/eval'))
models=['GROW','e4','e4b','ec0','ec1','ecL']
baseline=['GROW','ec1','ecL']
def source(m):
    return (prior if m in baseline else extra)/'minedojo300'/m
def load(p):return json.loads(p.read_text())
def save(name,data):
    (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
plan=load(extra/'preparation/plan.json')
ref=load(extra/'minedojo300/analysis.json')

import numpy as np
episodes=list(csv.DictReader((out/'paired_episodes.csv').open()))
arms={**{m:[m] for m in models},'EC150':['ec0','ec1'],'RL150':['e4','e4b']}
contrasts=[('EC150','RL150'),('ec0','e4'),('ec1','e4b'),('ecL','ec0'),('ec0','GROW'),('ec1','GROW'),('ecL','GROW'),('ec0','ec1')]
budgets=[100,200,300,400,500,600,800,1000]
def exact_flip(net):
    # Symmetric paired label swaps, one sign per task applied jointly to all its trials.
    # Counts are integers; integer dynamic programming gives the exact two-sided tail.
    vals=[abs(int(x)) for x in net if int(x)]
    freq={0:1}
    for v in vals:
        nxt=Counter()
        for s,n in freq.items():
            nxt[s-v]+=n
            nxt[s+v]+=n
        freq=nxt
    return sum(n for k,n in freq.items() if abs(k)>=abs(int(sum(net))))/2**len(vals)
def boot(arr,weights=None):
    rng=np.random.default_rng(0)
    nt=arr.shape[0]
    results=[]
    for _ in range(40):
        idx=rng.integers(0,nt,size=(250,nt))
        if weights is None:
            results.append(arr[idx].mean(axis=1))
        else:
            results.append(arr[idx].sum(1)/weights[idx].sum(1))
    return np.quantile(np.concatenate(results),[.025,.975],axis=0)
curves=[];metrics=[];pairs=[];early=[];per_task=[];extras={}
for group in ['overall','combat','harvest']:
    rs=sorted([r for r in episodes if group=='overall' or r['category']==group],key=lambda r:(r['task'],int(r['repeat'])))
    keys=sorted(set(r['task'] for r in rs))
    nt=len(keys)
    assert len(rs)==3*nt and [r['task'] for r in rs]==[k for k in keys for _ in range(3)]
    def mat(col):
        return np.array([int(r[col]) for r in rs]).reshape(nt,3)
    y={m:mat(m+'_hit') for m in models}
    steps={m:mat(m+'_steps') for m in models}
    if group=='overall':
        for j,k in enumerate(keys):
            per_task.append(dict(task=k,group=rs[j*3]['category'],**{m:int(y[m][j].sum()) for m in models},
                EC_net_hits_out_of_6=int(sum((y[m][j].sum() for m in arms['EC150']))-sum((y[m][j].sum() for m in arms['RL150'])))))
    Y={};stats={};c={}
    for label,methods in arms.items():
        a=np.stack([y[m] for m in methods],axis=2)
        s=np.stack([steps[m] for m in methods],axis=2)
        Y[label]=a
        hits=a.sum(axis=1)
        stats[label]=dict(asr=100*a.mean((1,2)),auc=(a*(1000-s)).mean((1,2))/10)
        for n in [1,2,3]:
            stats[label]['FT'+str(n)]=100*(hits>=n).mean(axis=1)
        for b in budgets:stats[label][str(b)]=100*(a*(s<=b)).mean((1,2))
        c[label]=100*np.cumsum(np.bincount(s[a.astype(bool)],minlength=1001))/a.size
        values=stats[label]
        score=ref['models'][label]
        score=score['overall'] if group=='overall' else score['groups'][group]
        assert np.isclose(np.mean(values['asr']),c[label][-1]) and np.isclose(np.mean(values['auc']),np.mean(c[label][:-1]))
        for key,col in [('ASR','asr'),('FT_record','FT1'),('normalized_AUC_0_1000','auc')]:
            assert np.isclose(score[key]*100,values[col].mean())
        for b in score['success_by_budget']:assert np.isclose(100*score['success_by_budget'][b],c[label][int(b)])
        successful=np.mean([steps[m][y[m]==1].mean() for m in methods])
        assert np.isclose(score['Steps_success_pooled'],successful)
        metrics.append(dict(group=group,model=label,attempts=a.size,successes=a.sum(),
             **{k:v.mean() for k,v in values.items()},success_steps=successful,
             mean_tasks_solved=(hits>=1).sum()/len(methods),tasks_per_run_2plus=(hits>=2).sum()/len(methods),
             tasks_per_run_3of3=(hits==3).sum()/len(methods)))
    for t in range(1001):curves.append(dict(group=group,step=t,**{k:v[t] for k,v in c.items()}))
    for m,b in contrasts:
        tag=m+'-'+b
        va,vb=stats[m],stats[b]
        net=Y[m].sum((1,2))-Y[b].sum((1,2))
        delta=np.column_stack([va[k]-vb[k] for k in va])
        conf=boot(delta)
        ci={k:[float(np.mean(delta[:,i])),float(conf[0,i]),float(conf[1,i])] for i,k in enumerate(va)}
        diff,lo,hi=ci['asr']
        if tag in ref['comparisons']:
            expected=ref['comparisons'][tag][group]
            assert np.allclose([diff,lo,hi],[expected['delta_pp']]+expected['ci95_pp'])
        asteps=np.zeros(nt);bsteps=np.zeros(nt);bothcount=np.zeros(nt)
        for ma,mb in zip(arms[m],arms[b]):
            common=y[ma]*y[mb]
            bothcount+=common.sum(1)
            asteps+=(common*steps[ma]).sum(1)
            bsteps+=(common*steps[mb]).sum(1)
        count=int(bothcount.sum())
        sa=asteps.sum()/count
        sb=bsteps.sum()/count
        low,high=boot(asteps-bsteps,bothcount)
        pairs.append(dict(group=group,contrast=tag,delta=diff,ci_lower=lo,ci_upper=hi,
            paired_flip_exact_two_sided=exact_flip(net),net_successes=net.sum(),wins=sum(net>0),ties=sum(net==0),losses=sum(net<0),
            **{k+suffix:v[i] for k,v in ci.items() if k in ('auc','FT1','FT2','FT3') for i,suffix in enumerate(['','_lo','_hi'])},
            both=count,both_steps_first=sa,both_steps_second=sb,paired_steps=sa-sb,steps_lower=low,steps_upper=high))
        for k,v in ci.items():
            if k.isdigit():early.append(dict(group=group,contrast=tag,steps=k,diff=v[0],lower=v[1],upper=v[2]))
    common=mat('full_match')
    subset={label:(100*np.mean((a.mean(2)*common).sum(1)/common.sum(1))) for label,a in Y.items()}
    always_zero=np.stack([y[m] for m in models]).sum((0,2))==0
    extras[group]=dict(all_six_never_succeeded=int(always_zero.sum()),matched_trials=int(common.sum()),sensitivity=subset,
                      matched_EC_minus_RL=subset['EC150']-subset['RL150'])
    if group=='overall':
        # Stratified sensitivity using fixed 200/100 task counts.
        main=stats['EC150']['asr']-stats['RL150']['asr']
        rng=np.random.default_rng(20261215)
        draws=np.zeros(10000)
        for g in ('combat','harvest'):
            idx=[i for i in range(nt) if rs[3*i]['category']==g]
            sample=main[idx]
            draws+=sample[rng.integers(0,len(idx),size=(len(draws),len(idx)))].sum(1)/nt
        extras[group]['stratified_ci95']=np.quantile(draws,[.025,.975]).tolist()
for filename,items in [('models',metrics),('contrasts',pairs),('budget_differences',early),('task_hits',per_task),('curves',curves)]:
    table(filename+'.csv',items)
save('sensitivity.json',extras)
for item in pairs:
 if item['contrast']=='EC150-RL150' or item['group']=='overall':
    print(item['group'],item['contrast'],*[round(item[k],5) for k in ['delta','ci_lower','ci_upper','paired_flip_exact_two_sided','net_successes','wins','ties','losses','auc','auc_lo','auc_hi','both','paired_steps','steps_lower','steps_upper']])
print(extras)

