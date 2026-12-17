"""Task-level intervals with identical baseline-defined, out-of-fold groups in each sequence."""
import itertools, csv, json, sys
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]
read=lambda p:json.loads((root/p).read_text())
def save(name,rows):
    with (out/(name+'.csv')).open('w') as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
sys.path.insert(0,str(root/'scripts/analysis'))
import paper_metrics_phase2 as pm
meta=read('configs/atlas_meta.json')
cat=meta['category']
pool=meta['pool_sizes']
ts=set(read('configs/clean_test_tasks.json'))
tasks=sorted(ts)
n=len(ts)
assert n==137
models=['e4','ec0','e4c','e4L','ecL','eor','e4b','e4bF','ec1']
key={'e4bF':'ebf'}
raw={m:pm.load(key.get(m,m),cat,ts) for m in models}
idx=sorted(raw['e4'])
assert all(len(rr)==n*8 and sorted(rr)==idx for rr in raw.values())
assert all(not r.get('eval_invalid') for rr in raw.values() for r in rr.values())
assert all(k[0]==tasks[j//8] for j,k in enumerate(idx))
def matrix(f):
    return np.array([[f(raw[m][k]) for k in idx] for m in models],float).reshape(len(models),n,8)
win=matrix(lambda r:r['won'])
step=matrix(lambda r:r['steps'])
weight=np.zeros((10001,n))
rng=np.random.default_rng(20261215)
families=np.array([cat[t] for t in tasks])
for f in pm.FAMS:
    ii=np.flatnonzero(families==f)
    w=pool[f]/sum(pool[g] for g in pm.FAMS)
    weight[0,ii]=w/len(ii)
    weight[1:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),10000)*w/len(ii)
assert np.allclose(weight.sum(1),1)
non=weight*(families!='smelt')
non/=non.sum(1,keepdims=True)
def ci(x):
    return dict(zip(['diff','low','high'],np.round([x[0],*np.percentile(x[1:],[2.5,97.5])],5)))
def scalar(r):
    return round(float(r),5)
def report(base,tag,m1,m2,score,mass):
    a,b=score[:,models.index(m1)],score[:,models.index(m2)]
    gap=(b-a)*100
    return dict(reference=base,group=tag,contrast=m2+'-'+m1,mass_pct=scalar(100*mass[0]),left=scalar(a[0]*100),right=scalar(b[0]*100),**ci(gap),contribution_pp=scalar(mass[0]*gap[0]))
pairs={
'e4':[('e4',q) for q in ['eor','e4c','e4L','ec0','ecL']]+[('eor','ec0'),('e4c','ec0'),('e4L','ec0'),('ec0','ecL'),('e4L','ecL')],
'e4b':[('e4b','e4bF'),('e4b','ec1'),('e4bF','ec1')]}
rows=[]
for base,cmp in pairs.items():
    total=win.mean(axis=2).T
    X=np.zeros((n,3,len(models)+1))
    halves=list(itertools.combinations(range(8),4))
    for ids in halves:
        rr=win[models.index(base)][:,ids].sum(-1)
        other=sorted(set(range(8))-set(ids))
        Y=win[:,:,other].mean(-1).T
        X+=np.stack([rr==0,(rr>0)&(rr<4),rr==4],1)[:,:,None]*np.column_stack([np.ones(n),Y])[:,None,:]/len(halves)
    assert np.allclose(X[:,:,1:].sum(axis=1),total)
    for w,subset in [(weight,'all'),(non,'no_smelt')]:
        D=(w@X.reshape(n,-1)).reshape(len(w),3,-1)
        for j,label in enumerate(['0_of_4','1_to_3_of_4','4_of_4','total']):
            x=D[:,j] if j<3 else D.sum(axis=1)
            assert np.all(x[:,0]>0)
            score=x[:,1:]/x[:,:1]
            for m1,m2 in cmp:
                rows.append(dict(subset=subset,**report(base,label,m1,m2,score,x[:,0])))
save('controls_heldout',rows)
tab=[]
for f in [*pm.FAMS,'all','no_smelt']:
    w=weight if f=='all' else non if f=='no_smelt' else weight*(families==f)
    w=w/w.sum(1,keepdims=True)
    rates=w@win.mean(axis=2).T
    for base,cmp in pairs.items():
        for m1,m2 in cmp:
            tab.append(report(base,f,m1,m2,rates,np.ones(len(rates))))
    r,e=(rates[:,[models.index(m) for m in ms]].mean(axis=1)*100 for ms in [('e4','e4b'),('ec0','ec1')])
    tab.append(dict(reference='both',group=f,contrast='EC150-RL150',mass_pct=100,left=scalar(r[0]),right=scalar(e[0]),**ci(e-r),contribution_pp=scalar(e[0]-r[0])))
save('controls_by_family',tab)
curve=[]
for t in range(601):
    vals=(win*(step<=t)).mean(axis=2)@weight[0]*100
    d=dict(zip(models,vals))
    curve.append(dict(step=t,**d,RL150=(d['e4']+d['e4b'])/2,EC150=(d['ec0']+d['ec1'])/2))
save('dev_curve',curve)
assert abs(curve[-1]['EC150']-77.17)<.001 and abs(curve[-1]['RL150']-69.6202)<.001
for r in rows:
    if (r['subset']=='all' and r['group']=='1_to_3_of_4') or (r['subset']=='no_smelt' and r['group']=='total'):
        print(r['subset'],r['contrast'],*(round(r[k],2) for k in ['left','right','diff','low','high','contribution_pp']))
print('Valid development endpoints',n*8*len(models))

