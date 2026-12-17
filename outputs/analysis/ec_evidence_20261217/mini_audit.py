"""Audit completed MCU Mini runs. Never read partial outcomes of a still-running checkpoint."""
import csv,sys,json,datetime,hashlib,math,itertools
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
sys.argv=['review','mini']
import ec_mini_extra as m
q=m.q
ec=q.ec
read=m.read
dest=here/('mini_six' if (m.OUT/'complete.json').exists() else 'mini_five')
dest.mkdir(exist_ok=True)
def save(name,rows):
    with (dest/(name+'.csv')).open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def average(a):return sum(a)/len(a)
def quant(v):return [float(x) for x in np.percentile(v,[2.5,97.5])]
def verify_episodes():
    ref=m.original_data()
    m.check_models()
    m.install()
    p=q.load()
    assert p==dict(read(m.ORIGINAL),models=m.EXTRA)
    ms=['e4','e4b']+(['ec0'] if dest.name=='mini_six' else [])
    for a in ms:
        folder=m.OUT/'mini'/a
        s=read(folder/'complete.json')
        assert s['completed']==300 and s['accepted_first_batch'] and set(s['children'].values())=={0}
        assert read(folder/'start.json')['checkpoint']==str(q.MODELS[a])
        ref[a]=q.validate_rows(folder,p,a)
    if dest.name=='mini_six':
        assert read(m.OUT/'complete.json')['analysis_sha256']==ec.sha(m.OUT/'mini/analysis.json')
    return ref,p
data,p=verify_episodes()
labels=[j for j in m.ROSTER if j in data]
T={t['trial_id']:t for t in p['trials']}
assert len(T)==300 and sorted(set(t['repeat_index'] for t in T.values()))==list(range(10))
info={}
def reqs(a):
    folder=(m.OLD if a in m.PREVIOUS else m.OUT)/'mini'/a
    launch=read(folder/'start.json')
    assert launch['model']==a and launch['checkpoint']==str(q.MODELS[a])
    first={};counts=Counter();starts={};requests=0
    total=Counter()
    for k in range(8):
        path=folder/f'worker{k}'
        engine=read(path/'engine.json')
        assert engine['model']==a and engine['gpu']==k and engine['plan_sha256']==launch['plan']
        assert engine['options']==dict(model=str(q.MODELS[a]),tensor_parallel_size=1,trust_remote_code=True,
            gpu_memory_utilization=.8,max_model_len=32768,enable_prefix_caching=False,
            limit_mm_per_prompt={'image':1},enforce_eager=True)
        for line in (path/'initializations.jsonl').open():
            r=json.loads(line)
            key=r['trial_id'];t=T[key];v=r['info']
            assert t['trial_index']%8==k
            q.suite.verify_initial(t,v)
            starts[key]=v
        for line in (path/'requests.jsonl').open():
            r=json.loads(line);key=r['trial_id'];t=T[key]
            if r['turn']==0:
                counts[key]=0
                first[key]=[r['prompt_sha256'],ec.signature(r['prompt_token_ids']),r['sampling_seed'],r['image_size']]
            assert counts[key]==r['turn'] and k==t['trial_index']%8
            assert ec.request_seed(t,r['turn'])==r['sampling_seed'] and r['image_size']==[640,360] and 0<len(r['output_token_ids'])<=1024
            counts[key]+=1;requests+=1
    for key,r in data[a].items():
        if r['status']=='complete':
            assert counts[key]==r['inference_calls'] and counts[key] and not starts[key].get('infra_error')
        total['invalid']+=int(r['status']!='complete')
        total['retries']+=r['attempt_count']-1
        total['invalid_actions']+=r['invalid_action_calls']
    info[a]=dict(episodes=len(starts),requests=requests,**total)
    return first,starts
first={};starts={}
for k in labels:
    first[k],starts[k]=reqs(k)
kept,mask=q.suite.metrics.common_cohort(data)
keys=sorted(kept['GROW'],key=lambda t:T[t]['trial_index'])
groups=['collection','gui','combat']
tasks=sorted({T[key]['task_name'] for key in keys})
assert len(tasks)==30
by_task={t:[k for k in keys if T[k]['task_name']==t] for t in tasks}
cat={t:T[ks[0]]['report_group'] for t,ks in by_task.items()}
fam={t:T[ks[0]]['report_category'] for t,ks in by_task.items()}
pool={t:T[ks[0]]['seen_in_current_rl_pool'] for t,ks in by_task.items()}
same={}
details=Counter()
max_xyz=0.
for k in keys:
    assert all(first[m0][k]==first['GROW'][k] for m0 in labels)
    states=[starts[m0][k]['initial_state'] for m0 in labels]
    same[k]=all(a==states[0] for a in states)
    for attr in states[0]:details[attr]+=int(any(s[attr]!=states[0][attr] for s in states))
    positions=[tuple(v['player_pos'][c] for c in 'xyz') for v in states]
    max_xyz=max(max_xyz,max(math.dist(a,b) for a,b in itertools.combinations(positions,2)))
audit=dict(utc=ec.stamp(),models=info,matched_input_trials=len(keys),invalid_mask=mask,exact_initial_matches=sum(same.values()),
    max_position_difference=max_xyz,initial_differences=details,planned=len(data)*300,tasks=len(tasks))
(dest/'audit.json').write_text(json.dumps(audit,indent=2))
print(audit)
def hit(m,k):return int(kept[m][k]['success'])
def step(m,k):return kept[m][k]['environment_action_steps']
def stats(m,ks):
    n=len(ks);c=sum(hit(m,k) for k in ks)
    r=dict(asr=100*c/n,auc=100*average([hit(m,k)*(600-step(m,k))/600 for k in ks]))
    for b in [100,200,300,400,500,600]:
        r['by'+str(b)]=100*average([hit(m,k)*(step(m,k)<=b) for k in ks])
    for j in range(1,11):r['atleast'+str(j)]=100*(c>=j) if n==10 else float('nan')
    r['two_of_three']=100*(math.comb(c,3)+math.comb(c,2)*(n-c))/math.comb(n,3) if n>=3 else float('nan')
    return r
per={name:{t:stats(name,ks) for t,ks in by_task.items()} for name in labels}
pairs={'RL150':['e4','e4b']}
comparisons=[('ec1','e4b'),('ec1','GROW'),('e4b','GROW'),('e4','GROW')]
if 'ec0' in labels:
    pairs['EC150']=['ec0','ec1']
    comparisons.extend([('EC150','RL150'),('ec0','e4'),('ecL','ec0'),('EC150','GROW')])
metrics=list(per['GROW'][tasks[0]].keys())
for name,arms in pairs.items():
    per[name]={t:{k:average([per[a][t][k] for a in arms]) for k in metrics} for t in tasks}
subsets={'all':tasks,**{g:[t for t in tasks if cat[t]==g] for g in groups},'in_pool':[t for t in tasks if pool[t]],
    'outside_pool':[t for t in tasks if not pool[t]],'no_smelt':[t for t in tasks if fam[t]!='smelt']}
for f in sorted(set(fam.values())):
    subsets['family_'+f]=[t for t in tasks if fam[t]==f]
task_rows=[]
for t,ks in by_task.items():
    task_rows.append(dict(task=t,group=cat[t],category=fam[t],in_pool=pool[t],valid=len(ks),matched=sum(same[k] for k in ks),
        **{m:sum(hit(m,k) for k in ks) for m in labels},**{a+'-'+b:round(per[a][t]['asr']-per[b][t]['asr'],4) for a,b in comparisons}))
save('tasks',task_rows)
def summarize(name,subset):
    ts=subsets[subset]
    line=dict(subset=subset,method=name,tasks=len(ts))
    line.update({k:float(np.nanmean([per[name][t][k] for t in ts])) if any(np.isfinite(per[name][t][k]) for t in ts) else None for k in metrics})
    arms=pairs.get(name,[name])
    ks=[k for t in ts for k in by_task[t]]
    line.update(total=len(ks)*len(arms),wins=sum(hit(a,k) for a in arms for k in ks))
    success_steps=[[step(a,k) for k in ks if hit(a,k)] for a in arms]
    line['success_steps']=average([average(v) for v in success_steps]) if all(success_steps) else None
    return line
summary=[summarize(m0,k) for m0 in per for k in subsets]
save('summary',summary)
B=10000
contrasts=[]
for a,b in comparisons:
    for k,ts in subsets.items():
        rng=np.random.default_rng(20261215)
        ii=[]
        for g in groups:
            z=[i for i,t in enumerate(ts) if cat[t]==g]
            if z:ii.append(rng.choice(z,(B,len(z))))
        ids=np.concatenate(ii,axis=1)
        diff=lambda t,j:per[a][t][j]-per[b][t][j]
        for j in (metrics if k=='all' else ['asr']):
            d=np.array([diff(t,j) for t in ts])
            sim=d[ids]
            if not np.isfinite(d).any():continue
            lo,hi=np.nanpercentile(np.nanmean(sim,axis=1),[2.5,97.5])
            wins=int((d>1e-8).sum());loss=int((d< -1e-8).sum())
            contrasts.append(dict(contrast=a+'-'+b,subset=k,metric=j,n=int(np.isfinite(d).sum()),delta=float(np.nanmean(d)),
                low=lo,high=hi,wins=wins,ties=int(np.isfinite(d).sum())-wins-loss,losses=loss))
        # Only trials solved by both members of each same-sequence pair.
        A=pairs.get(a,[a]); C=pairs.get(b,[b])
        if len(A)!=len(C):continue
        pieces=[]
        for t in ts:
            both=[(step(m1,key),step(m0,key)) for m1,m0 in zip(A,C) for key in by_task[t] if hit(m1,key) and hit(m0,key)]
            pieces.append([len(both),sum(i-h for i,h in both)])
        pc=np.asarray(pieces)
        v=pc[ids].sum(axis=1)
        cnt,ds=pc.sum(axis=0)
        if cnt:
            keep=v[:,0]>0
            lo,hi=quant(v[keep,1]/v[keep,0])
            contrasts.append(dict(contrast=a+'-'+b,subset=k,metric='both_steps',n=int(cnt),delta=ds/cnt,low=lo,high=hi,wins='',ties='',losses=''))
save('contrasts',contrasts)
if len(labels)==6:
    official=read(m.OUT/'mini/analysis.json')
    for r in summary:
        if r['subset']=='all':
            exp=official['models'][r['method']]['overall']
            assert abs(exp['ASR']*100-r['asr'])<1e-8 and abs(exp['normalized_AUC_0_600']*100-r['auc'])<1e-8
    for r in contrasts:
        if r['subset']=='all' and r['metric']=='asr' and r['contrast'] in official['comparisons']:
            exp=official['comparisons'][r['contrast']]['overall']
            assert abs(r['delta']-exp['delta_pp'])<1e-8 and np.allclose([r['low'],r['high']],exp['ci95_pp'])
print([(r['method'],r['wins'],r['asr']) for r in summary if r['subset']=='all'])
print([(r['contrast'],r['delta'],r['low'],r['high']) for r in contrasts if r['subset']=='all' and r['metric']=='asr'])
# Sensitivity: exact seeds are checked above. Separately restrict actual state agreement.
sensitivity=[]
for a,b in comparisons:
    A=pairs.get(a,[a]);C=pairs.get(b,[b])
    for mode in ['all_valid','same_gui','same_inventory_equipment_gui','same_state']:
        def match(k):
            row=[starts[t][k] for t in A+C]
            if mode=='all_valid':return True
            if mode=='same_state':return len({r['initial_state_sha256'] for r in row})==1
            fields=['isGuiOpen'] if mode=='same_gui' else ['isGuiOpen','equipped_items','inventory','health']
            return all(all(r['initial_state'][f]==row[0]['initial_state'][f] for r in row) for f in fields)
        matched={t:[i for i in ks if match(i)] for t,ks in by_task.items()}
        delta=lambda k:average([hit(z,k) for z in A])-average([hit(z,k) for z in C])
        use=[t for t in tasks if matched[t]]
        vals=np.array([average([delta(k) for k in matched[t]]) for t in use])*100
        # Reweight compared tasks equally within the same subset.
        ref=np.mean([average([delta(k) for k in by_task[t]])*100 for t in use])
        sensitivity.append(dict(contrast=a+'-'+b,filter=mode,tasks=len(use),valid=sum(map(len,matched.values())),
            delta_pp=vals.mean(),reference_on_same_tasks=ref,excluded_tasks='|'.join(t for t in tasks if t not in use)))
save('initial_sensitivity',sensitivity)
# Keep the same 30 task identities for the independent, earlier 3-trial zero All panel.
audit=here.parent/'ec_eval_review_20261214T1431Z'
with (audit/'zero_tasks.csv').open() as f:
    lookup={r['record']:r for r in csv.DictReader(f)}
all30={t:lookup[T[ks[0]]['record_id']] for t,ks in by_task.items()}
assert all(t==all30[t]['task'] and all30[t]['group']==cat[t] for t in tasks)
checks=[]
for a,b in comparisons:
    for kind in ['all',*groups]:
        ts=subsets[kind]
        earlier=lambda t:100*(float(all30[t][a])-float(all30[t][b]))
        present=lambda t:per[a][t]['asr']-per[b][t]['asr']
        x=np.array([[earlier(t),present(t)] for t in ts])
        rng=np.random.default_rng(20261215)
        ids=np.concatenate([rng.choice(s,(B,len(s))) for s in [[i for i,t in enumerate(ts) if cat[t]==g] for g in groups] if s],axis=1)
        draw=x[ids].mean(axis=1);lo,hi=quant(draw[:,1]-draw[:,0])
        checks.append(dict(contrast=a+'-'+b,scope=kind,earlier_zero_pp=x[:,0].mean(),mini_pp=x[:,1].mean(),
                           gain_change_pp=(x[:,1]-x[:,0]).mean(),low=lo,high=hi))
save('paired_with_all30',checks)
# Use half the trials to classify RL and evaluate the difference only on the complementary half.
# Repeat across all combinations, integrating over folds before resampling task IDs.
folds=[]
for a,b in comparisons:
    if (a,b) not in [('ec0','e4'),('ec1','e4b'),('EC150','RL150')]:continue
    ts=[t for t in tasks if len(by_task[t])==10]
    if len(ts)!=30:continue
    A=pairs.get(a,[a]);C=pairs.get(b,[b])
    h=np.array([[[[hit(u,k) for k in by_task[t]] for u in arms] for t in tasks] for arms in (C,A)])
    parts=[]
    for ix in itertools.combinations(range(10),5):
        wins=h[0][:,:,list(ix)].sum(axis=-1)
        score=h[:,:,:,sorted(set(range(10))-set(ix))].mean(axis=-1)
        parts.append(np.stack([np.stack([keep,keep*score[0],keep*score[1]],axis=-1)
                         for keep in (wins==0,(wins>0)&(wins<5),wins==5)],axis=2))
    statsfold=np.mean(parts,axis=(0,2))
    rng=np.random.default_rng(20261215)
    ids=np.concatenate([rng.choice([i for i,t in enumerate(tasks) if cat[t]==g],(B,10)) for g in groups],axis=1)
    boot=np.vstack((statsfold[None].mean(axis=1),statsfold[ids].mean(axis=1)))
    for label,j in [('none',0),('mixed',1),('all',2)]:
        weight,rl,ecv=boot[:,j].T
        ix=weight[1:]>0
        lo,hi=quant((ecv[1:]-rl[1:])[ix]/weight[1:][ix]*100)
        folds.append(dict(contrast=a+'-'+b,selection=label,weight_pct=100*weight[0],RL=100*rl[0]/weight[0],
                     EC=100*ecv[0]/weight[0],diff=100*(ecv[0]-rl[0])/weight[0],low=lo,high=hi,
                     contribution_pp=100*(ecv[0]-rl[0]),draws=int(sum(ix))))
save('heldout_reliability',folds)
# Cumulative ASR from first-success steps. Keep denominator fixed at the task level.
curves={}
for a in labels:
    vector=np.zeros(601)
    for t,ks in by_task.items():
        for k in ks:
            if hit(a,k):vector[step(a,k)]+=100/(30*len(ks))
    curves[a]=np.cumsum(vector)
for m0,arms in pairs.items():
    curves[m0]=(curves[arms[0]]+curves[arms[1]])/2
for k,v in curves.items():
    ref=next(x for x in summary if x['subset']=='all' and x['method']==k)
    assert abs(ref['asr']-v[-1])<1e-8 and abs(np.mean(v[:-1])-ref['auc'])<1e-8
save('curves',[dict(step=i,**{m0:v[i] for m0,v in curves.items()}) for i in range(601)])
print('Final checks',len(tasks),len(keys),dest.name)

