"""Descriptive audit of action rows in the logged successful-rollout corpora.
We mirror the binary-return GROW estimator before the actor subsampling stage.
No gradient, causal attribution, or realized actor-sample membership is inferred.
"""
import csv,json,collections
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[3]
train=root/'outputs/rl_runs'
sft=root/'outputs/sft'
read=lambda p:json.loads(p.read_text())
def save(key,a):
    with (out/(key+'.csv')).open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(a[0]))
        w.writeheader()
        w.writerows(a)
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
logs={'ec0':'ec_audit','ec1':'ec1_audit','e4':'ec_audit','e4b':'ec_followup_20261207'}
summ=[];allrows=[];bystage=[];check=[];bywin=[]
for m in ['e4','e4b','ec0','ec1']:
    groups=collections.defaultdict(dict)
    steps=[]
    for n in ([m] if m.startswith('e4') else [m+'s'+str(i) for i in range(1,7)]):
        steps+=readcsv(train/'_launch'/logs[m]/'diagnostics'/(n+'_steps.csv'))
        for line in (train/n/'episodes.jsonl').open():
            q=json.loads(line)
            if q['split']!='train' or q['excluded_from_update']:continue
            r=q['round'];env=q['env_id']
            assert env//8==q['group_id'] and env not in groups[r]
            assert q['won'] in (0,1) and q['turns']>0 and not q['infra_error']
            groups[r][env]=q['task'],q['seed'],q['turns'],int(q['won'])
    assert len(steps)==len(groups)==150
    byid={}; counts=collections.Counter(); hist=collections.Counter()
    stages=collections.defaultdict(set)
    for r,d in sorted(groups.items()):
        s=steps[r]
        assert int(s['global_step'])==r+1 and len(d)==int(s['trajectory_count'])
        assert sum(q[2] for q in d.values())==int(s['real_rollout_rows'])
        mass=pos=0
        for g in range(8):
            eps=[(env,d[env]) for env in range(g*8,g*8+8) if env in d]
            if not eps:continue
            assert len(eps)==8 and len(set(e[0] for _,e in eps))==1
            hits=sum(ep[3] for _,ep in eps)
            hist[hits]+=1
            weights=np.concatenate([np.full(t,1/t) for _,(_,_,t,_) in eps])
            ret=np.concatenate([np.asarray([win*.995**i for i in reversed(range(t))],np.float32) for _,(_,_,t,win) in eps]).astype(float)
            norm=(ret-ret.mean())/(ret.std()+1e-6)
            pos+=np.maximum(0,norm*weights).sum()
            mass+=np.abs(norm*weights).sum()
            ptr=0
            for env,(task,seed,t,win) in eps:
                a=norm[ptr:ptr+t]
                ptr+=t
                stages[r//25].add(task)
                if not win:continue
                counts['wins']+=1;counts['total']+=t
                counts['neg']+=int((a<0).sum()); counts['zero']+=int((a==0).sum())
                counts['allwin']+=t*(hits==8)
                counts['mixedneg']+=int((a<0).sum())*(hits<8)
                byid[r,env]=(task,seed,t,hits,a)
        z=pos/mass
        err=abs(float(s['traj_positive_credit_fraction'])-z)
        check.append(dict(model=m,update=r+1,logged=float(s['traj_positive_credit_fraction']),reconstructed=z,abs_difference=err))
    peak=max(v['abs_difference'] for v in check if v['model']==m)
    print('checked',m,len(byid),round(peak,6),counts,hist,flush=True)
    assert peak<=.00051,(m,peak)
    summ.append(dict(model=m,n_groups=sum(hist.values()),groups_w0=hist[0],groups_mixed=sum(hist[k] for k in range(1,8)),groups_w8=hist[8],
        tasks_per_25_updates=np.mean([len(v) for v in stages.values()]),episodes_won=counts['wins'],successful_rows=counts['total'],
        negative_A_rows=counts['neg'],zero_A_rows=counts['zero'],negative_pct=100*counts['neg']/counts['total'],max_absolute_log_error=peak))
    if m=='e4':continue
    total=collections.Counter()
    chunks=collections.defaultdict(collections.Counter)
    seen=set()
    for j in ([6] if m=='e4b' else range(1,7)):
        name='e4bF' if m=='e4b' else m+'_s'+str(j)
        stats=read(sft/(name+'_data.jsonl.summary.json'))
        assert stats['through_round']==25*j-1 and stats['selection']=='newest_episode_first'
        current=set()
        tasks=collections.Counter()
        c=collections.Counter()
        with (sft/(name+'_data.jsonl')).open() as f:
            for line in f:
                q=json.loads(line)
                r=q['round'];env=q['env_id'];t=q['turn']
                task,seed,h,w,a=byid[r,env]
                assert r<j*25 and q['task']==task and q['seed']==seed and h==q['n_turns'] and 0<=t<h
                key=(r*64+env)*1000+t
                assert t<1000 and key not in current
                current.add(key)
                tasks[task]+=1
                c['rows']+=1
                c['from_past_stage']+=int(r<(j-1)*25)
                c['previously_presented']+=int(key in seen)
                c['neg']+=int(a[t]<0); c['zero']+=int(a[t]==0)
                c['from_8wins']+=int(w==8)
                c['neg_from_mixed']+=int(w<8 and a[t]<0)
                c['neg_from_first_half']+=int(t<h/2 and a[t]<0)
                chunks[w]['rows']+=1;chunks[w]['neg']+=int(a[t]<0)
        assert len(current)==stats['samples'] and len(tasks)==stats['tasks']
        assert all(stats['per_task'][task]['selected_rows']==n for task,n in tasks.items())
        seen.update(current);total.update(c)
        bystage.append(dict(source=m,stage=j,tasks=len(tasks),unique_through_stage=len(seen),**c))
        print(name,len(tasks),len(current),len(seen),flush=True)
    rr=dict(source=m,label=m if m!='e4b' else 'e4bF',**total,distinct_rows=len(seen),
            negative_pct=100*total['neg']/total['rows'],resurfaced_pct=100*total['previously_presented']/total['rows'],
            mature_pct=100*total['from_8wins']/total['rows'],negatives_in_first_half_pct=100*total['neg_from_first_half']/total['neg'])
    allrows.append(rr)
    for w,c in chunks.items():bywin.append(dict(source=m,wins=w,**c))
    print(rr,flush=True)
save('train_signal',summ)
save('signal_check',check)
save('supervision',allrows)
save('supervision_stage',bystage)
save('supervision_by_group',bywin)

