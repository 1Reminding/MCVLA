from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from collections import Counter,defaultdict
import numpy as np
import json, sys, csv, shutil
root = Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
audit = root/'outputs/rl_runs/_launch/ec_remaining_20261210'
final = audit/'final'
out = root/'outputs/analysis'/('eor_final_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
out.mkdir()
sys.path[:0] = [str(root/'scripts/analysis'),str(root/'scripts/rl')]
import paper_metrics_phase2 as pm
from analyze_clean import weighted_cluster_ci
def js(path):
    return json.loads(path.read_text())
def dump(name,x):
    (out/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
meta=js(root/'configs/atlas_meta.json')
cat=meta['category']
pool=meta['pool_sizes']
paper=js(final/'paper_metrics.json')
bad={tuple(k) for k in paper['exclusions']['excluded_task_seed_pairs']}
splits={s:set(js(root/'configs'/file)) for s,file in [('unseen','clean_test_tasks.json'),('trained','clean_eval_trained_tasks.json')]}
models=['e4','eor','ec0']
raw={name:pm.load(name,cat,splits['unseen']|splits['trained']) for name in models}
assert all(set(rows)==set(raw['eor']) for rows in raw.values())
assert all(r['task_config_sha256']==raw['e4'][k]['task_config_sha256'] and not pm.invalid_episode(r) for rows in raw.values() for k,r in rows.items() if k not in bad)
curves=[]
diffs=[]
family=[]
for split,ts in splits.items():
    v={n:{k:r for k,r in d.items() if k not in bad and r['task'] in ts} for n,d in raw.items()}
    keys=sorted(v['eor'])
    cnt=Counter(k[0] for k in keys)
    families=Counter(cat[t] for t in cnt)
    weights={k:pool[cat[k[0]]]/sum(pool.values())/families[cat[k[0]]]/cnt[k[0]] for k in keys}
    assert np.isclose(sum(weights.values()),1)
    for n in models:
        m=paper['models'][n][split]['benchmark_weighted']
        hist=np.zeros(601)
        for k,r in v[n].items():
            if r['won']:hist[r['steps']]+=weights[k]
        ys=np.cumsum(hist)
        assert len(keys)==m['episodes'] and np.isclose(ys[-1],m['ASR']) and np.isclose(np.mean(ys[:-1]),m['AUC_exact'])
        assert all(np.isclose(ys[int(b)],m['success_by_budget'][b]) for b in ['100','200','300','400','600'])
        curves.extend(dict(split=split,model=n,steps=i,success_pct=100*y) for i,y in enumerate(ys))
    for treatment,ref in [('eor','e4'),('ec0','eor')]:
        pair=js(final/f'{treatment}_vs_{ref}.json')[treatment][f'{split}_vs_{ref}']
        for fam,stats in pair['families'].items():
            if fam=='all':continue
            family.append(dict(split=split,method=treatment,base=ref,family=fam,tasks=stats['tasks'],base_asr_pct=100*stats['a'],method_asr_pct=100*stats['b'],difference_pp=100*(stats['b']-stats['a']),contribution_pp=100*(stats['b']-stats['a'])*pool[fam]/sum(pool.values())))
        def calculate(metric,fn):
            aa={k:(k[0],cat[k[0]],fn(v[ref][k])) for k in keys}
            bb={k:(k[0],cat[k[0]],fn(v[treatment][k])) for k in keys}
            diff=sum(weights[k]*(bb[k][2]-aa[k][2]) for k in keys)
            lo,hi=weighted_cluster_ci(aa,bb,pool)
            if metric=='ASR_600':
                assert np.allclose([lo,hi],pair['weighted_ci95'])
                assert np.isclose(diff,pair['weighted'][1]-pair['weighted'][0])
            diffs.append(dict(split=split,method=treatment,base=ref,metric=metric,delta_x100=100*diff,ci_lower_x100=100*lo,ci_upper_x100=100*hi))
        for b in [100,200,300,400,600]:
            calculate('ASR_'+str(b),lambda r:int(r['won'] and r['steps']<=b))
        calculate('AUC',lambda r:int(r['won'])*(600-r['steps'])/600)
        sub=[k for k in keys if cat[k[0]]!='smelt']
        if split=='unseen' and treatment=='ec0':
            a={k:(k[0],cat[k[0]],int(v[ref][k]['won'])) for k in sub}
            b={k:(k[0],cat[k[0]],int(v[treatment][k]['won'])) for k in sub}
            lo,hi=weighted_cluster_ci(a,b,pool)
            delta=sum(weights[k]*(b[k][2]-a[k][2]) for k in sub)/sum(weights[k] for k in sub)
            diffs.append(dict(split=split,method=treatment,base=ref,metric='ASR_600_excluding_smelt_exploratory',delta_x100=100*delta,ci_lower_x100=100*lo,ci_upper_x100=100*hi))
table('development_curves.csv',curves)
table('paired_differences.csv',diffs)
table('family_contributions.csv',family)
dump('summary.json',dict(completed=js(audit/'complete.json'),train=js(audit/'eor_train_acceptance.json'),eval=js(audit/'eor_eval_acceptance.json'),exclusions=paper['exclusions'],models={n:{s:paper['models'][n][s]['benchmark_weighted'] for s in splits} for n in models},comparisons=diffs,note='Paired task clusters stratified by family, 10000 replicates, fixed training runs. Budget-specific intervals are pointwise. Non-smelting sensitivity analysis is exploratory.'))
shutil.copy2(__file__,out/'analyze.py')
print(out)
for d in diffs:
    if d['metric'] in ['ASR_200','ASR_600','AUC'] or 'exploratory' in d['metric']:print(d['split'],d['method'],d['base'],d['metric'],*[round(d[k],3) for k in ['delta_x100','ci_lower_x100','ci_upper_x100']])
for d in family:
    if d['split']=='unseen' and d['method']=='ec0':print(d['family'],round(d['difference_pp'],2),round(d['contribution_pp'],2))
