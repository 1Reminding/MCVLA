"""Recompute article diagnostics. Run from project root with .venv-rl/bin/python -B."""
from pathlib import Path
import sys, json, csv, itertools, collections
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
AN=HERE.parent
MC=AN/'ec_eval_review_20261214T1431Z'
MD=AN/'ec_minedojo_six_20261215T1101Z'
get=lambda f:json.loads(f.read_text())
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def save(name,rows):
    with (HERE/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
pool=set(get(ROOT/'configs/ec_train_pool_tasks.json'))
dev=set(get(ROOT/'configs/clean_test_tasks.json'))
seen=set(get(ROOT/'configs/clean_eval_trained_tasks.json'))
assert len(pool)==506 and len(dev)==137 and not dev&pool
arms=['e4','e4b','ec0','ec1']
B=10000
def draws(X,groups,keys,weights,seed=20261213):
    """Paired cluster bootstrap by name within stratum; row zero is the point."""
    X=np.asarray(X,dtype=float)
    z=np.zeros((B+1,X.shape[1]))
    rng=np.random.default_rng(seed)
    for group,weight in weights.items():
        ix=collections.defaultdict(list)
        for i,g in enumerate(groups):
            if g==group:ix[keys[i]].append(i)
        assert ix
        sums=np.stack([np.r_[len(t),X[t].sum(axis=0)] for t in ix.values()])
        vec=sums.sum(axis=0)
        z[0]+=weight*vec[1:]/vec[0]
        for b in range(0,B,200):
            ix0=rng.integers(len(sums),size=(200,len(sums)))
            v=sums[ix0].sum(axis=1)
            z[1+b:1+b+200]+=weight*v[:,1:]/v[:,:1]
    return z
def stats(v):
    return list(np.round(np.r_[v[0],np.percentile(v[1:],(2.5,97.5))],4))
def row(suite,metric,n,rl,ec):
    d=stats((ec-rl)*100)
    return dict(suite=suite,metric=metric,records=n,RL=round(rl[0]*100,4),EC=round(ec[0]*100,4),delta_pp=d[0],lo=d[1],hi=d[2])
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import paper_metrics_phase2 as pm
meta=get(ROOT/'configs/atlas_meta.json')
cats=meta['category']
ww=meta['pool_sizes']
W={f:ww[f]/sum(ww[g] for g in pm.FAMS) for f in pm.FAMS}
tasks=sorted(dev)
raw={m:pm.load(m,cats,dev) for m in arms}
assert all(set(q)==set(raw[arms[0]]) for q in raw.values())
keys=sorted(raw[arms[0]])
assert all(not v.get('eval_invalid') for d in raw.values() for v in d.values())
hits=np.array([[raw[m][k]['won'] for k in keys] for m in arms],float).reshape(2,2,137,8)
assert all(k[0]==tasks[i//8] for i,k in enumerate(keys))
def devdraw(arr):
    return draws(arr,[cats[t] for t in tasks],tasks,W,20261215)
R=[]
for metric,v in [('ASR',hits.mean(axis=-1)),('any_of_8',hits.max(axis=-1)),('at_least_4_of_8',hits.sum(axis=-1)>=4),('all_8',hits.min(axis=-1))]:
    vals=devdraw(v.mean(axis=1).T)
    R.append(row('dev137',metric,137,*vals.T))
assert abs(R[0]['delta_pp']-7.55)<.01
# All 70 train/test partitions for the 8 evaluation trials. The four used
# to classify a task by RL successes are never used to score that fold.
by=[]
folds=list(itertools.combinations(range(8),4))
for ids in folds:
    picked=hits[0][:,:,list(ids)].sum(-1)
    score=hits[:,:,:,sorted(set(range(8))-set(ids))].mean(axis=-1)
    by.append(np.stack([np.stack([mask,mask*score[0],mask*score[1]],axis=-1)
                    for mask in [picked==0,(picked>0)&(picked<4),picked==4]],axis=2))
fold_data=np.mean(by,axis=(0,1))
v=devdraw(fold_data.reshape(137,-1)).reshape(B+1,3,3)
assert np.allclose(v[:,:,0].sum(axis=1),1)
F=[]
for j,tag in enumerate(['0_of_4','1_to_3_of_4','4_of_4']):
    weight,r,e=v[:,j].T
    f=row('dev137',tag,137,r/weight,e/weight)
    f.update(weight_pct=round(100*weight[0],4),contribution_pp=round(100*(e[0]-r[0]),4))
    F.append(f)
assert abs(sum(a['contribution_pp'] for a in F)-R[0]['delta_pp'])<.001
save('dev_crossfit',F)
def dev_trim():
    family=[cats[t] for t in tasks]
    w={k:v/(1-W['smelt']) for k,v in W.items() if k!='smelt'}
    x=draws(fold_data.reshape(137,-1),family,tasks,w,20261215).reshape(B+1,3,3)
    r,e=x[:,:,1:].sum(axis=1).T
    j=row('dev120','ASR_without_smelt',120,r,e)
    weight,r,e=x[:,1].T
    item=row('dev120','1_to_3_of_4',120,r/weight,e/weight)
    save('dev_sensitivity',[j,item])
dev_trim()
print('Dev ASR/coverage',R)
print('Held-out scoring',F)
save('dev_task_counts',[dict(task=t,family=cats[t],**{m:int(hits.reshape(4,137,8)[j,i].sum()) for j,m in enumerate(arms)}) for i,t in enumerate(tasks)])
# First hit vs repeat hits. For triples, the sum of the three tail probabilities / 3 is ASR.
decomp=[]
mask=get(MC/'checked_scores.json')['masks']
for k in ['zero','hard','MineDojo']:
    if k!='MineDojo':
        bad={t.rsplit('_r',1)[0] for t in mask[k]['trial_ids']}
        records=[x for x in read(MC/(k+'_tasks.csv')) if x['record'] not in bad]
        w={g:1/3 for g in ['collection','gui','combat']}
        a=np.array([[float(q[m])*3 for m in arms] for q in records])
    else:
        records=read(MD/'task_hits.csv')
        w={'combat':2/3,'harvest':1/3}
        a=np.array([[float(q[m]) for m in arms] for q in records])
    assert np.allclose(a,np.round(a))
    a=a.reshape(len(a),2,2)
    x=np.concatenate([(a>=b).mean(axis=2) for b in [1,2,3]],axis=1)
    z=draws(x,[q['group'] for q in records],[q['task'] for q in records],w)
    for j in range(3):
        R.append(row(k,f'at_least_{j+1}_of_3',len(a),z[:,2*j],z[:,2*j+1]))
    first=z[:,0:2]/3
    repeat=(z[:,2:4]+z[:,4:6])/3
    asr=first+repeat
    assert np.allclose(asr[0],sum(wwt*a[[i for i,q in enumerate(records) if q['group']==g]].mean(axis=(0,2))/3 for g,wwt in w.items()))
    for term,val in [('asr_complete',asr),('one_hit_component',first),('additional_hits_component',repeat)]:
        decomp.append(row(k,term,len(a),*val.T))
    print(k,R[-3:])
save('decomposition',decomp)
save('reliability',R)

# Subsets and efficiency. Same model mask and the same task weights as ASR.
details=[]
for k in ['zero','hard']:
    scores=read(MC/(k+'_tasks.csv'))
    for subset,items in [
        ('all',scores),('pool',[q for q in scores if q['task'] in pool]),
        ('outside_pool',[q for q in scores if q['task'] not in pool]),
        ('outside_pool_and_dev',[q for q in scores if q['task'] not in pool|dev|seen]),
        ('exclude_smelt',[q for q in scores if q['category']!='smelt']),
        ('exclude_GUI',[q for q in scores if q['group']!='gui'])]:
        grp=[q['group'] for q in items]
        names=[q['task'] for q in items]
        w={g:1/len(set(grp)) for g in ['collection','gui','combat'] if g in grp}
        data=[[float(q['RL150']),float(q['EC150'])] for q in items]
        r,e=draws(data,grp,names,w).T
        details.append(dict(**row(k,subset,len(items),r,e),names=len(set(names)),categories=str(dict(collections.Counter(grp)))))
save('subsets',details)
trials=get(ROOT/'outputs/eval/ec_minedojo300_extra_20261215r1/preparation/plan.json')['trials']
obj={t['task_name']:t['goal']['objects'][0].split(':')[-1] for t in trials if t['report_group']=='combat'}
assert len(obj)==200
by=collections.defaultdict(list)
for r in read(MD/'task_hits.csv'):
    if r['group']=='combat':by[obj[r['task']]].append(r)
out=[]
for name in sorted(by):
    a=by[name]
    out.append(dict(entity=name,matched=('kill_entity:'+name) in pool,configs=len(a),denom=6*len(a),**{m:sum(int(q[m]) for q in a) for m in arms}))
save('combat_entities',out)
res=[]
for flag in [False,True]:
    sel=[q for q in out if q['matched']==flag]
    den,r0,r1,e0,e1=np.array([[q[c] for c in ['denom']+arms] for q in sel]).T
    vals=np.stack([den,r0+r1,e0+e1],1)
    ii=np.random.default_rng(20261215).integers(len(sel),size=(B,len(sel)))
    d,r,e=np.vstack([vals.sum(axis=0),vals[ii].sum(axis=1)]).T
    p=e0+e1-r0-r1
    item=dict(**row('MineDojo',('same' if flag else 'other')+'_kill_target',sum(den)//6,r/d,e/d),goals=len(sel),wins=sum(p>0),ties=sum(p==0),losses=sum(p<0))
    print(item)
    res.append(item)
save('combat_split',res)
def raw_mcu(k):
    folder=ROOT/'outputs/eval'/('ec_phase2_all' if k=='zero' else 'ec_robust_20261213/hard')
    A=collections.defaultdict(dict)
    for m in arms:
        for f in sorted((folder/m).glob('worker?/results.jsonl')):
            for ln in f.open():
                q=json.loads(ln)
                if q['trial_id'] in mask[k]['trial_ids']:continue
                assert q['status']=='complete' and q['model_id']==m
                v=q['environment_action_steps']
                key=(q['record_id'],q['task'],q['report_group'],q['trial_id'])
                assert m not in A[key] and 1<=v<=600
                A[key][m]=(int(q['success']),v)
    assert len(A)==2394-len(mask[k]['trial_ids'])
    return A
eff=[]
for k in ['zero','hard','MineDojo']:
    if k=='MineDojo':
        A={(q['task'],q['task'],q['category'],q['episode']):{m:(int(q[m+'_hit']),int(q[m+'_steps'])) for m in arms} for q in read(MD/'paired_episodes.csv')}
        limit=1000
        w={'combat':2/3,'harvest':1/3}
    else:
        A=raw_mcu(k)
        limit=600
        w={g:1/3 for g in ['collection','gui','combat']}
    z=collections.defaultdict(list)
    for (rec,t,g,i),v in A.items():
        pairs=np.array([v[m] for m in arms]).reshape(2,2,2)
        h=pairs[:,:,0]
        s=pairs[:,:,1]
        both=h[0]*h[1]
        values=np.r_[h.mean(1),(h*(limit-s)/limit).mean(1),[(h*(s<=b)).mean(1).tolist()[i] for b in (100,200,400,600) for i in (0,1)],both.sum(),(s*both).sum(1)]
        z[(g,t,rec)].append(values)
    X=[]
    for cells in z.values():
        a=np.mean(cells,axis=0)
        a[-3:]*=len(cells)
        X.append(a)
    p=draws(X,[r[0] for r in z],[r[1] for r in z],w)
    for i,m in enumerate(['ASR','nAUC','ASR100','ASR200','ASR400','ASR600']):
        eff.append(row(k,m,len(z),p[:,2*i],p[:,2*i+1]))
    check={'zero':5.2284,'hard':3.0030,'MineDojo':3.7778}
    assert abs(eff[-6]['delta_pp']-check[k])<.0002
    # Different estimand: all both-success pairs equally weighted (by count).
    names=[r[1] for r in z]
    cnt,r,e=draws(np.asarray(X)[:,-3:],['pairs']*len(names),names,{'pairs':1}).T
    delta=stats((e-r)/cnt)
    eff.append(dict(suite=k,metric='both_success_steps',records=int(np.array(X)[:,-3].sum()),RL=round(r[0]/cnt[0],4),EC=round(e[0]/cnt[0],4),delta_pp=delta[0],lo=delta[1],hi=delta[2]))
    print('efficiency',eff[-6],eff[-1])
for a in eff:
    a['delta']=a.pop('delta_pp')
    a['unit']='ticks' if 'steps' in a['metric'] else 'pp'
save('efficiency',eff)

# Training footprint. Supervision counts are row presentations across stages, not unique transitions.
RUN=ROOT/'outputs/rl_runs'
S=ROOT/'outputs/sft'
L=RUN/'_launch'
files={'ec0':'ec_audit','ec1':'ec1_audit','e4':'ec_audit','e4b':'ec_followup_20261207'}
def cost(m):
    g=L/files[m]
    if m in ['e4','e4b']:
        return get(g/f'train_{m}.done.json')['allocated_GPU_hours']
    q=[x for x in g.glob('*.done.json') if x.name.startswith(('train_'+m+'s','sft_ec','health_'+m+'_final'))]
    assert len(q)==13
    return sum(get(x)['allocated_GPU_hours'] for x in q)
training=[]; estimates=[]; seen_seeds={}
for m in arms:
    ec=m.startswith('ec')
    dirs=([m+'s'+str(j) for j in range(1,7)]+[m+'v6']) if ec else [m]
    logs=[json.loads(l) for d in dirs for l in (RUN/d/'episodes.jsonl').open()]
    data=[q for q in logs if q['split']=='train']
    assert len(data)==9600 and {q['task'] for q in data}==pool
    seen_seeds[m]=sorted((q['round'],q['env_id'],q['task'],q['seed']) for q in data)
    ok=[q for q in data if not q['excluded_from_update']]
    sft_rows=0
    for i in range(1,7):
        t=[q for q in ok if q['round']<25*i]
        c=collections.Counter()
        for q in t:
            if q['won'] and not q['infra_error']:c[q['task']]+=q['turns']
        count=sum(min(v,600) for v in c.values())
        if ec:
            sf=get(S/f'{m}_s{i}/sft_report.json')
            sft_rows+=sf['samples']
        if m=='e4b':
            sf=get(S/f'ec1_s{i}/sft_report.json')
            estimates.append(dict(prefix=i*25,estimate_rows=count,ec1_rows=sf['samples'],gap=sf['samples']-count))
    training.append(dict(model=m,scheduled=len(data),scored_train=len(ok),diagnostic=len(logs)-len(data),
        recorded_steps_valid=sum(x['steps'] for x in ok),turns_valid=sum(x['turns'] for x in ok),
        first25_ASR=np.mean([q['won'] for q in ok if q['round']<25])*100,
        last25_ASR=np.mean([q['won'] for q in ok if q['round']>=125])*100,
        total_sft_rows=sft_rows,train_diag_GPU_hours=cost(m)))
assert seen_seeds['e4']==seen_seeds['ec0'] and seen_seeds['e4b']==seen_seeds['ec1']
assert estimates[-1]['estimate_rows']==get(S/'e4bF/sft_report.json')['samples']
save('training',training)
save('prefix_estimates',estimates)
print('training',training)
print('prefix',estimates)

# At which visits does the training difference appear? Task history measured
# before the current stage, using only earlier valid groups. Descriptive.
visit=[]
for seq,(rr,ee) in enumerate([('e4','ec0'),('e4b','ec1')]):
    def tr(ds):
        u=collections.defaultdict(list)
        for d in ds:
            for l in (RUN/d/'episodes.jsonl').open():
                q=json.loads(l)
                if q['split']=='train' and not q['excluded_from_update']:
                    u[(q['round'],q['task'],q['seed'])].append(int(q['won']))
        assert all(len(z)==8 for z in u.values())
        return {k:np.mean(z) for k,z in u.items()}
    rr0=tr([rr]);ee0=tr([ee+'s'+str(n) for n in range(1,7)])
    prev=set()
    for b in range(6):
        sh=get(S/f'{ee}_s{b}_data.jsonl.summary.json')['per_task'] if b else {}
        keys=[key for key in rr0 if key in ee0 and key[0]//25==b]
        for key in keys:
            t=key[1]
            status='initial' if not b else 'prior_replay' if sh.get(t,{}).get('selected_rows',0)>0 else 'first_stage_with_task' if t not in prev else 'earlier_no_replay'
            visit.append(dict(seq=seq,task=t,stage=b+1,status=status,rl=rr0[key],ec=ee0[key]))
        prev.update(t for (n,t,seed) in ee0 if n//25==b)
trainvisit=[]
for cond in ['initial','prior_replay','first_stage_with_task','earlier_no_replay']:
    rr=[z for z in visit if z['status']==cond]
    r,e=draws([[q['rl'],q['ec']] for q in rr],['g']*len(rr),[q['task'] for q in rr],{'g':1}).T
    trainvisit.append(dict(**row('training_groups',cond,len(rr),r,e),**{f'diff_seq{i}':round(100*np.mean([q['ec']-q['rl'] for q in rr if q['seq']==i]),4) for i in [0,1]}))
print(trainvisit)
save('training_visits',trainvisit)
# Stratify by the two other RL trials and evaluate on the third, rotate all 3 ways.
fold3=[]
for k in ['zero','hard','MineDojo']:
    if k=='MineDojo':
        A={(q['task'],q['task'],q['category'],q['episode']):{m:(int(q[m+'_hit']),int(q[m+'_steps'])) for m in arms} for q in read(MD/'paired_episodes.csv')}
        w={'combat':2/3,'harvest':1/3}
    else:
        A=raw_mcu(k)
        w={g:1/3 for g in ['collection','gui','combat']}
    recs=collections.defaultdict(list)
    for (rec,t,g,i),v in sorted(A.items()):
        recs[(g,t,rec)].append([v[m][0] for m in arms])
    recs={key:val for key,val in recs.items() if len(val)==3}
    h=np.array(list(recs.values())).reshape(-1,3,2,2)
    a=h[:,:,0,:]
    b=h[:,:,1,:]
    score=a.sum(axis=1,keepdims=True)-a
    z=np.stack([np.stack([(score==j),(score==j)*a,(score==j)*b],axis=-1).mean(axis=(1,2)) for j in range(3)],axis=1)
    v=draws(z.reshape(len(z),-1),[r[0] for r in recs],[r[1] for r in recs],w).reshape(B+1,3,3)
    for j in range(3):
        weight,r,e=v[:,j].T
        assert np.all(weight>0)
        f=row(k,str(j)+'_of_other_2',len(z),r/weight,e/weight)
        f.update(weight_pct=round(100*weight[0],4),contribution_pp=round(100*(e[0]-r[0]),4))
        fold3.append(f)
save('triple_crossfit',fold3)

