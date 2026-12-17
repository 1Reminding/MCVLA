"""MCU All, sequence 0. Predefined four-way common mask and paired task-name bootstrap."""
from pathlib import Path
from collections import defaultdict
import json,csv,hashlib
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[3]
base=root/'outputs/eval/ec_phase2_all'
read=lambda p:json.loads(p.read_text())
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
rc=read(out/'check.json')
assert rc['mask4']['union_trials']==0
model=['e4','ec0','e4L','ecL']
groups=['collection','gui','combat']
plan=read(base/'preparation/plan.json')['trials']
report=read(base/'extensions/e4L/analysis.json')
recs=list(dict.fromkeys(q['record_id'] for k in range(8) for q in plan[k::8]))
assert len(recs)==798
trials=defaultdict(dict)
for q in plan:trials[q['record_id']][q['repeat_index']]=q
idx=[q['trial_id'] for rec in recs for j,q in sorted(trials[rec].items())]
meta=[trials[r][0] for r in recs]
gs=np.array([q['report_group'] for q in meta])
names=np.array([q['task_name'] for q in meta])
pool=np.array([bool(q['seen_in_current_rl_pool']) for q in meta])
smelt=np.array([q['report_category']=='smelt' for q in meta])
assert smelt.sum()==35 and len(set(names))==788
X=[]
for m in model:
    a={r['trial_id']:r for p in sorted((base/m).glob('worker?/results.jsonl')) for line in p.open() for r in [json.loads(line)]}
    assert len(a)==2394 and set(a)==set(idx) and all(r['status']=='complete' for r in a.values())
    X.append([[int(a[k]['success']),int(a[k]['environment_action_steps'])] for k in idx])
A=np.asarray(X).reshape(4,798,3,2).transpose(1,2,0,3)
h=A[:,:,:,0];s=A[:,:,:,1]
def draw(a,keep=None,mac=True):
    # Preserve the order used in original four-model point estimates. Bootstrap
    # units mirror frozen scorer order. No resampling of checkpoints.
    if keep is None:keep=np.ones(len(a),bool)
    rng=np.random.default_rng(20261213)
    z=np.zeros((10001,a.shape[1]))
    cats=[g for g in groups if np.any((gs==g)&keep)] if mac else ['all']
    for g in cats:
        ix=defaultdict(list)
        for i in np.where(keep if not mac else keep&(gs==g))[0]:ix[names[i]].append(i)
        mat=np.stack([np.r_[len(v),a[v].sum(0)] for v in ix.values()])
        z[0]+=mat[:,1:].sum(0)/mat[:,0].sum()/len(cats)
        for l in range(1,len(z),200):
            b=mat[rng.integers(0,len(mat),(200,len(mat)))].sum(1)
            z[l:l+200]+=b[:,1:]/b[:,:1]/len(cats)
    return z
def ci(x):
    return [round(float(v),5) for v in [x[0],*np.percentile(x[1:],[2.5,97.5])]]
metrics={'ASR':h.mean(1),'nAUC':(h*(600-s)/600).mean(1)}
metrics.update({f'ASR{b}':(h*(s<=b)).mean(1) for b in [100,200,300,400,500]})
metrics.update({f'hits{n}':(h.sum(1)>=n).astype(float) for n in [1,2,3]})
cmp=[(0,1),(2,3),(0,2),(1,3),(2,1)]
def contrasts(space,stat,scores,rows,n,weight=1.):
    for i,j in cmp:
        delta,lo,hi=ci(scores[:,j]-scores[:,i])
        rows.append(dict(subset=space,metric=stat,contrast=model[j]+'-'+model[i],records=n,share_pct=100*weight,left=round(scores[0,i],5),right=round(scores[0,j],5),delta=delta,lo=lo,hi=hi))
tab=[]
allmean=np.zeros(4)
for part,keep in {'all':np.ones(798,bool),'in_pool':pool,'outside_pool':~pool,'no_smelt':~smelt,'no_GUI':gs!='gui',**{k:gs==k for k in groups}}.items():
    selected=list(metrics) if part=='all' else ['ASR','hits1','hits2','hits3']
    w=draw(np.column_stack([metrics[k] for k in selected]),keep).reshape(10001,-1,4)*100
    for j,stat in enumerate(selected):
        z=w[:,j,:]
        contrasts(part,stat,z,tab,int(keep.sum()))
    if part=='all':
        allmean=w[0,0]
        assert all(np.isclose(report['models'][m]['macro_ASR']*100,allmean[i]) for i,m in enumerate(model))
        assert np.allclose(w[:,0],w[:,-3:].mean(1))
for r in tab:
    if r['metric']=='ASR' and r['subset']=='all' and r['contrast']!='ec0-e4L':
        assert np.allclose([r['lo'],r['hi']],report['contrasts']['macro'][r['contrast']]['ci95_pp'],atol=1e-5),r
save('all_diagnostics',tab)
# Use RL150 to form strata in two trials and score all four checkpoints in the third.
# Always use identical membership for the 150 -> 250 contrasts.
zall=[]
for i in range(3):
    count=h[:,: ,0].sum(1)-h[:,i,0]
    zall.append(np.stack([np.column_stack([count==j,(count[:,None]==j)*h[:,i,:]]) for j in range(3)],1))
zavg=np.mean(zall,0)
w=draw(zavg.reshape(798,-1)).reshape(10001,3,5)
assert np.allclose(w[0,:,1:].sum(0)*100,allmean)
zrows=[]
for j in range(3):
    z=w[:,j]
    contrasts('e4_'+str(j)+'_of_2','heldout',z[:,1:]/z[:,:1]*100,zrows,798,z[0,0])
save('all_heldout',zrows)
joint=[]
for i,j in cmp:
    common=h[:,:,i]*h[:,:,j]
    raw=np.stack([common.sum(1),(s[:,:,i]*common).sum(1),(s[:,:,j]*common).sum(1)],1)
    cnt,t,u=draw(raw,mac=False).T
    d,lo,hi=ci((u-t)/cnt)
    joint.append(dict(contrast=model[j]+'-'+model[i],episodes=common.sum(),left=t[0]/cnt[0],right=u[0]/cnt[0],diff=d,lo=lo,hi=hi))
save('all_steps',joint)
for r in tab+zrows:
    if ((r['subset']=='all' and r['metric'] in ['ASR','nAUC','hits1','hits2','hits3']) or r['metric']=='heldout' or r['metric']=='ASR') and (r['contrast'] in ['ecL-e4L','ec0-e4L'] or r['contrast']=='ec0-e4' and r['subset']=='all' or r['subset']=='e4_1_of_2'):
        print(r['subset'],r['metric'],r['contrast'],*[round(r[k],2) for k in ['share_pct','left','right','delta','lo','hi']])
print(joint[1])

