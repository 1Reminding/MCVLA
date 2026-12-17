"""Exploratory failure decomposition. Diagnostic image states do not override event-verifier success."""
from pathlib import Path
import numpy as np
import json,csv,sys
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/analysis'))
import paper_metrics_phase2 as pm
read=lambda p:json.loads((root/p).read_text())
cat=read('configs/atlas_meta.json')['category']
dev=set(read('configs/clean_test_tasks.json'))
allts=sorted(t for t in dev|set(read('configs/clean_eval_trained_tasks.json')) if cat[t]=='smelt')
assert len(allts)==35 and len(dev.intersection(allts))==17
models=['e4','e4b','ec0','ec1','eor','e4c','e4L','ecL','e4bF']
raw={m:pm.load('ebf' if m=='e4bF' else m,cat,set(allts)) for m in models}
keys=sorted(raw['e4'])
assert all(sorted(d)==keys and len(d)==280 for d in raw.values())
def vec(r):
    assert not r.get('eval_invalid') and r['turns']+1==len(r['ms'])==len(r['stage']['ws'])
    ok=bool(r['won'])
    vis=6 in r['ms']
    load=any(ms in (4,5,6) for ms in r['ms'])
    ws='1' in r['stage']['ws']
    return [ok,not ok and not load,not ok and load and not vis,not ok and vis,load,vis,ws,not ok and ws]
labels=['success','fail_no_load_seen','fail_load_no_output_seen','fail_output_seen','load_or_later','visible_output','other_gui','failure_with_other_gui']
S=np.array([[vec(raw[m][k]) for k in keys] for m in models],float)
assert np.all(S[:,:,:4].sum(-1)==1)
data=dict(zip(models,S))
data.update(RL150=S[:2].mean(0),EC150=S[2:4].mean(0))
pairs=[('RL150','EC150'),('e4','ec0'),('e4b','ec1'),('e4b','e4bF'),('e4bF','ec1'),('e4L','ecL'),('e4c','ec0'),('eor','ec0')]
masks={'all35':[True]*len(keys),'dev17':[k[0] in dev for k in keys],
  'dev17_primary_matched':[k[0] in dev and len({raw[m][k]['initial_state_sha256'] for m in models[:4]})==1 for k in keys],
  'dev17_temporal_matched':[k[0] in dev and len({raw[m][k]['initial_state_sha256'] for m in ['e4b','e4bF','ec1']})==1 for k in keys]}
P=[];Q=[]
for name,mask in masks.items():
    ids={t:[i for i,k in enumerate(keys) if k[0]==t and mask[i]] for t in allts}
    ids={t:v for t,v in ids.items() if v}
    u={m:np.stack([a[v].mean(0) for v in ids.values()])*100 for m,a in data.items()}
    B=np.random.default_rng(20261216).integers(0,len(ids),(10000,len(ids)))
    for m,mat in u.items():
        P.append(dict(subset=name,model=m,tasks=len(ids),episodes_per_checkpoint=sum(mask),**dict(zip(labels,np.round(mat.mean(0),5)))))
    for x,y in pairs:
        if name=='dev17_primary_matched' and (x not in ['RL150','e4','e4b'] or y not in ['EC150','ec0','ec1']):continue
        if name=='dev17_temporal_matched' and x not in ['e4b','e4bF']:continue
        v=u[y]-u[x]
        ci=np.percentile(v[B].mean(axis=1),[2.5,97.5],axis=0)
        for j,label in enumerate(labels):
            Q.append(dict(subset=name,comparison=y+'-'+x,metric=label,tasks=len(ids),left=u[x][:,j].mean(),right=u[y][:,j].mean(),
                delta=v[:,j].mean(),low=ci[0,j],high=ci[1,j]))
def save(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
save('smelt_stage',P)
save('smelt_changes',Q)
for r in Q:
    if r['comparison'] in ['EC150-RL150','ec1-e4bF'] and r['subset'].startswith('dev17') and ('matched' not in r['subset'] or r['metric']=='success'):
        print(r['subset'],r['comparison'],r['metric'],*(round(r[k],2) for k in ['left','right','delta','low','high']))

