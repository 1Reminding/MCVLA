"""Recompute success curves and paired contrasts from fixed, accepted evaluation cohorts."""
from pathlib import Path
import csv,sys,json,collections,hashlib
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]
suite=root/'outputs/eval'
mc=out.parent/'ec_eval_review_20261214T1431Z'
md=out.parent/'ec_minedojo_six_20261215T1101Z'
mini=suite/'ec_mcu_mini_extra_20261215'
old=suite/'ec_mcu_mini_20261213'
read=lambda p:json.loads(p.read_text())
def csvread(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
sys.path.insert(0,str(root/'scripts/analysis'))
import paper_metrics_phase2 as pm
arms=['e4','e4b','ec0','ec1']
def getdev():
    ts=set(read(root/'configs/clean_test_tasks.json'))
    src=read(root/'configs/atlas_meta.json')
    cat=src['category']
    ww=src['pool_sizes']
    w={f:ww[f]/sum(ww[g] for g in pm.FAMS) for f in pm.FAMS}
    raw={m:pm.load(m,cat,ts) for m in arms}
    keys=sorted(raw['e4'])
    assert all(sorted(rr)==keys and all(not r.get('eval_invalid') for r in rr.values()) for rr in raw.values())
    return {(t,t,cat[t],i):{m:(int(raw[m][t,i]['won']),int(raw[m][t,i]['steps'])) for m in arms} for t,i in keys},w
def docs(k):
    if k=='dev137':return getdev()
    if k=='MineDojo':
        A={(q['task'],q['task'],q['category'],q['episode']):{m:(int(q[m+'_hit']),int(q[m+'_steps'])) for m in arms} for q in csvread(md/'paired_episodes.csv')}
        assert len(A)==900
        return A,{'combat':2/3,'harvest':1/3}
    A=collections.defaultdict(dict)
    if k=='mini':
        assert (mini/'complete.json').is_file()
        assert read(mini/'complete.json')['analysis_sha256']==hashlib.sha256((mini/'mini/analysis.json').read_bytes()).hexdigest()
        mask=read(out/'mini_six/audit.json')['invalid_mask']['trial_ids']
    else:mask=read(mc/'checked_scores.json')['masks'][k]['trial_ids']
    for m in arms:
        if k=='mini':folder=(old if m=='ec1' else mini)/'mini'
        else:folder=suite/('ec_phase2_all' if k=='zero' else 'ec_robust_20261213/hard')
        files=sorted((folder/m).glob('worker?/results.jsonl'))
        assert len(files)==8
        for f in files:
            for line in f.open():
                q=json.loads(line)
                if q['trial_id'] in mask:continue
                assert q['status']=='complete' and q['model_id']==m
                key=(q['record_id'],q['task'],q['report_group'],q['trial_id'])
                assert m not in A[key]
                A[key][m]=(int(q['success']),q['environment_action_steps'])
    assert len(A)==(300 if k=='mini' else 2394)-len(mask)
    return A,{g:1/3 for g in ['collection','gui','combat']}
def draws(cells,x,w):
    # Sampling task names jointly for all four models within each stratum.
    rng=np.random.default_rng(20261213)
    answer=np.zeros((10001,x.shape[1]))
    for group,wt in w.items():
        idx=collections.defaultdict(list)
        for i,(record,name,g) in enumerate(cells):
            if g==group:idx[name].append(i)
        s=np.stack([np.r_[len(ix),x[ix].sum(axis=0)] for ix in idx.values()])
        answer[0]+=wt*s[:,1:].sum(axis=0)/s[:,0].sum()
        for j in range(0,10000,200):
            r=s[rng.integers(len(s),size=(200,len(s)))].sum(axis=1)
            answer[1+j:1+j+200]+=wt*r[:,1:]/r[:,:1]
    return answer
def ci(a):
    return tuple(round(float(v),5) for v in [a[0],*np.percentile(a[1:],[2.5,97.5])])
C=[];P=[];B=[];S=[]
suites=['dev137','zero','hard','MineDojo']
if (out/'mini_six/curves.csv').exists():suites.append('mini')
for k in suites:
    A,w=docs(k)
    T=1000 if k=='MineDojo' else 600
    short=600 if k=='MineDojo' else 400
    by=collections.defaultdict(list)
    for (r,t,g,i),q in A.items():
        assert set(q)==set(arms)
        a=np.array([q[m] for m in arms])
        assert ((a[:,1]>=0)&(a[:,1]<=T)).all()
        by[r,t,g].append(np.where(a[:,0],a[:,1],T+1))
    counts=collections.Counter(g for r,t,g in by)
    assert len(by)==dict(zero=798,hard=798,dev137=137,MineDojo=300,mini=30)[k]
    curves=np.zeros((T+1,4))
    D=[]
    for (r,t,g),aa in by.items():
        z=np.stack(aa)
        for i in range(4):
            curves[:,i]+=np.cumsum(np.bincount(z[:,i],minlength=T+2)[:T+1])*100*w[g]/(len(z)*counts[g])
        solved=z<=T
        paired=solved[:,:2]&solved[:,2:]
        D.append(np.r_[solved.mean(0),(z<=short).mean(0),np.maximum(T-z,0).mean(0)/T,paired.sum(),(paired*(z[:,2:]-z[:,:2])).sum()])
    x=np.array(D)
    d=draws(by,x,w)*100
    pair=draws([(r,t,'joint') for r,t,g in by],x[:,12:]*np.array([1.,1.]),{'joint':1})
    assert np.allclose(curves[-1],d[0,:4])
    full,early,auc=[d[:,j:j+4] for j in (0,4,8)]
    first,last=(curves[:,:2].mean(1),curves[:,2:].mean(1))
    if k in ['dev137','mini','MineDojo']:
        src={'dev137':out/'dev_curve.csv','mini':out/'mini_six/curves.csv','MineDojo':md/'curves.csv'}[k]
        ref=[z for z in csvread(src) if z.get('group','overall')=='overall']
        for j,m in enumerate(arms):assert np.allclose([float(q[m]) for q in ref],curves[:,j]),(k,m)
    else:
        ref=csvread(mc/'curves.csv')
        for j,m in enumerate(arms):assert np.allclose([float(q['macro']) for q in ref if q['cohort']==k and q['model']==m],curves[:,j]),(k,m)
    rate=lambda a:a[:,:2].mean(1)
    ec=lambda a:a[:,2:].mean(1)
    for j in range(T+1):
        C.append(dict(suite=k,step=j,**dict(zip(arms,curves[j])),RL150=first[j],EC150=last[j],gap_pp=last[j]-first[j]))
    for metric,a in [('asr',full),('short',early),('nAUC',auc)]:
        for tag,dif in [('ec0-e4',a[:,2]-a[:,0]),('ec1-e4b',a[:,3]-a[:,1]),('EC150-RL150',ec(a)-rate(a))]:
            v,lo,hi=ci(dif)
            P.append(dict(suite=k,metric=metric,contrast=tag,delta=v,low=lo,high=hi))
    items=[('short_vs_full',ec(early)-rate(full)),('late_increment',ec(full)-ec(early)-rate(full)+rate(early)),('both_steps',pair[:,1]/pair[:,0])]
    for tag,arr in items:
        v,lo,hi=ci(arr)
        P.append(dict(suite=k,metric=tag,contrast='EC150-RL150',delta=v,low=lo,high=hi))
    pt=np.flatnonzero(last>=first[-1]-1e-9)
    row=dict(suite=k,n=len(by),episodes=len(A),budget=T,short=short,RL=first[-1],EC=last[-1],EC_short=last[short],RL_short=first[short],
          cross_point=int(pt[0]) if len(pt) else None,short_vs_full=ci(items[0][1])[0],low=ci(items[0][1])[1],high=ci(items[0][1])[2],
          joint_successes=int(x[:,12].sum()),joint_step_delta=ci(items[2][1])[0],joint_low=ci(items[2][1])[1],joint_high=ci(items[2][1])[2])
    B.append(row)
    print(k,*[round(float(row[f]),2) for f in ['RL','EC','EC_short','short_vs_full','low','high','cross_point','joint_successes','joint_step_delta','joint_low','joint_high']])
save('curves',C)
save('endpoint_check',P)
save('budget_check',B)

