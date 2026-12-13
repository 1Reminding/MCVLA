"""Read-only source audit; save a reproducible EC snapshot and CPU analyses."""
from pathlib import Path
import collections as C
import datetime as dt
import hashlib
import json
import re
import sys
import ast
import numpy as np
from zoneinfo import ZoneInfo

ROOT = Path('/mnt/liyang/xingqinghua/MCVLA')
OUT = ROOT / 'outputs/analysis/ec_review_20261204'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT/'scripts/rl'))
atlas_source = (ROOT/'scripts/rl/analyze_atlas.py').read_text()
failure_node = next(n for n in ast.parse(atlas_source).body if isinstance(n, ast.FunctionDef) and n.name == 'failure_stage')
failure_namespace = {'DONE':9, 'WRONG':7}
exec(compile(ast.Module(body=[failure_node], type_ignores=[]), str(ROOT/'scripts/rl/analyze_atlas.py'), 'exec'), failure_namespace)
failure_stage = failure_namespace['failure_stage']
from ec_training_diagnostics import parse_log

manifest = {}
def read(path):
    p = ROOT/path
    raw = p.read_bytes()
    manifest[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return raw
def jread(path): return json.loads(read(path))
def save(name, data):
    (OUT/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
def avg(x):
    x = list(x)
    return float(np.mean(x)) if x else None
def pct(x): return [float(v) for v in np.percentile(x,[2.5,97.5])]

meta = jread('configs/atlas_meta.json')
cat, pool = meta['category'], meta['pool_sizes']
fams = ['craft3x3','craft2x2','mine','kill','smelt']
prior = jread('configs/clean_sched_prior_grow.json')['tasks']
status = jread('outputs/rl_runs/_launch/ec_audit/status.json')
episodes, metrics, validation = {}, {}, {}
for arm in ['e4']+[f'ec0s{k}' for k in range(1,7)]:
    path = Path('outputs/rl_runs')/arm/'episodes.jsonl'
    if not (ROOT/path).exists(): continue
    raw = read(path)
    lines = raw.splitlines(keepends=True)
    assert all(l.endswith(b'\n') for l in lines[:-1])
    rows = [json.loads(l) for l in lines if l.endswith(b'\n')]
    for e in rows:
        e.pop('initial_state',None); e.pop('requested_init_summary',None)
        e['cat'] = cat[e['task']]
    episodes[arm] = [e for e in rows if e['split']=='train']
    validation[arm] = [e for e in rows if e['split']=='val']
    logpath = Path('outputs/rl_runs')/arm/'train.log'
    logfile = OUT/(arm+'_train.snapshot.log')
    logfile.write_bytes(read(logpath))
    offset = 0 if arm=='e4' else 25*(int(arm[-1])-1)
    metrics[arm],_ = parse_log(logfile,arm,offset,arm='e4' if arm=='e4' else 'ec0')
    # Preserve compact extracted metrics, not hundreds of MB of redundant console output.
    logfile.unlink()

all_ec = [e for arm,es in episodes.items() if arm!='e4' for e in es]
complete = sorted(r for r,n in C.Counter(e['round'] for e in all_ec).items() if n==64)
assert complete == list(range(len(complete)))
cutoff = min(len(complete),sum(len(ms) for arm,ms in metrics.items() if arm!='e4'))
base = {(e['round'],e['env_id']):e for e in episodes['e4'] if e['round']<cutoff}
new = {(e['round'],e['env_id']):e for e in all_ec if e['round']<cutoff}
assert set(base)==set(new) and len(base)==cutoff*64
pair_checks = {k:sum(base[i].get(k)!=new[i].get(k) for i in base) for k in ['task','seed','task_config_sha256','callback_rng_seed','initial_state_sha256']}
assert not any(pair_checks[k] for k in ['task','seed','task_config_sha256','callback_rng_seed'])
excluded = {}
for arm, d in [('e4',base),('ec0',new)]:
    excluded[arm] = {(r,env//8) for (r,env),e in d.items() if e.get('infra_error') or e.get('excluded_from_update')}
union = excluded['e4'] | excluded['ec0']
groups = []
first_seen = {}
for key in sorted(base): first_seen.setdefault(base[key]['task'],key[0])
for r in range(cutoff):
    for g in range(8):
        if (r,g) in union: continue
        a,b = ([d[r,8*g+j] for j in range(8)] for d in [base,new])
        assert len({(e['task'],e['seed']) for e in a+b})==1
        t=a[0]['task']; ps,pn=prior.get(t,{}).get('plain',[0,0])
        groups.append(dict(round=r,group=g,task=t,cat=cat[t],stage=r//25+1,
                           a=avg(e['won'] for e in a),b=avg(e['won'] for e in b),
                           diff=avg(y['won']-x['won'] for x,y in zip(a,b)),
                           steps_a=avg(e['steps'] for e in a),steps_b=avg(e['steps'] for e in b),
                           turns_a=avg(e['turns'] for e in a),turns_b=avg(e['turns'] for e in b),
                           prior=(ps/pn if pn else None),
                           difficulty=('unknown' if not pn else 'zero_observed' if ps==0 else 'all_observed' if ps==pn else 'mixed_observed'),
                           first_seen=first_seen[t],state_matches=sum(x['initial_state_sha256']==y['initial_state_sha256'] for x,y in zip(a,b))))

NBOOT=6000
def cluster_draw(gs,key='task',field='diff',seed=93):
    agg=C.defaultdict(list)
    for g in gs: agg[g[key]].append(g[field])
    vals=[agg[k] for k in sorted(agg)]
    s=np.array([sum(v) for v in vals]); n=np.array([len(v) for v in vals])
    idx=np.random.default_rng(seed).integers(len(vals),size=(NBOOT,len(vals)))
    return s[idx].sum(1)/n[idx].sum(1)
def stats(gs):
    if not gs: return None
    return dict(groups=len(gs),tasks=len({g['task'] for g in gs}),episodes=len(gs)*8,
                e4=avg(g['a'] for g in gs),ec=avg(g['b'] for g in gs),delta=avg(g['diff'] for g in gs),
                ci95_task=pct(cluster_draw(gs)),ci95_round=pct(cluster_draw(gs,'round')),
                ci95_group=pct(np.random.default_rng(93).choice([g['diff'] for g in gs],(NBOOT,len(gs))).mean(1)))
def weighted(gs,task_equal=False):
    result={}; boots=np.zeros(NBOOT); a=b=weight=0
    for f in fams:
        sub=[g for g in gs if g['cat']==f]
        if not sub: continue
        if task_equal:
            by=C.defaultdict(list)
            for g in sub: by[g['task']].append(g)
            sub=[dict(task=t,round=i,a=avg(g['a'] for g in gg),b=avg(g['b'] for g in gg),diff=avg(g['diff'] for g in gg)) for i,(t,gg) in enumerate(sorted(by.items()))]
        ss=stats(sub); result[f]=ss
        a+=pool[f]*ss['e4']; b+=pool[f]*ss['ec']; weight+=pool[f]
        boots+=pool[f]*cluster_draw(sub,seed=93+fams.index(f))
    for f,ss in result.items(): ss['contribution_pp']=100*pool[f]/weight*ss['delta']
    return dict(e4=a/weight,ec=b/weight,delta=(b-a)/weight,ci95_task=pct(boots/weight),families=result)

# Successful demonstration exposure is determined strictly before each segment.
sft={}; selections={}; repeated=C.Counter(); all_unique=set()
for k in range(1,7):
    path=f'outputs/sft/ec0_s{k}_data.jsonl'
    if not (ROOT/path).exists(): break
    summary=jread(path+'.summary.json')
    reportpath=f'outputs/sft/ec0_s{k}/sft_report.json'
    report=jread(reportpath) if (ROOT/reportpath).exists() else None
    selected_tasks=C.Counter(); rows_by_family=C.Counter(); by_ep=C.Counter(); by_generation=C.Counter(); lens={}; images=set()
    for line in read(path).splitlines():
        d=json.loads(line); ep=d['episode']; img=d['image']; images.add(img)
        assert d['round']<25*k
        selected_tasks[d['task']]+=1; rows_by_family[cat[d['task']]]+=1; by_ep[ep]+=1
        by_generation[d['round']//25+1]+=1; lens[ep]=d['n_turns']
    assert len(images)==summary['samples']
    overlaps={str(j):len(images & old) for j,old in selections.items()}
    repeated.update(images); all_unique.update(images); selections[k]=images
    donepath=f'outputs/rl_runs/_launch/ec_audit/sft_ec{k}.done.json'
    done=jread(donepath) if (ROOT/donepath).exists() else None
    sft[k]=dict(samples=summary['samples'],tasks=summary['tasks'],stats=summary['stats'],
                family_rows=dict(rows_by_family),rows_by_generation=dict(by_generation),
                family_shares={f:rows_by_family[f]/summary['samples'] for f in fams},
                per_task=dict(selected_tasks),overlap_with_earlier=overlaps,
                prior_rows_fraction=sum(v for j,v in by_generation.items() if j<k)/summary['samples'],
                mean_episode_turns=avg(lens.values()),mean_row_weighted_episode_turns=sum(lens[ep]*n for ep,n in by_ep.items())/sum(by_ep.values()),
                train_report=report,pipeline_cost=done)

for g in groups:
    prev=sft.get(g['stage']-1,{}).get('per_task',{})
    g['sft_rows_before']=prev.get(g['task'],0)
    g['exposure']='in_sft' if g['sft_rows_before'] else ('first_appearance_in_RL' if g['round']==g['first_seen'] else 'prior_RL_but_not_in_sft')
    g['cumulative_sft_rows_before']=sum(sft[k]['per_task'].get(g['task'],0) for k in sft if k<g['stage'])

primary=[g for g in groups if 25<=g['round']<100]
latest=[g for g in groups if g['round']>=25]
result=dict(snapshot_client_time=dt.datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
            cutoff_round_exclusive=cutoff,primary_rounds=[25,99],status_at_read={k:v for k,v in status.items() if k in ['phase','completed_local_updates','observed_utc','disk_free_GiB']},
            note='Paired on-policy training diagnostics; not held-out evaluation. Confidence intervals condition on these two training runs. Primary comparison fixes completed stages2-4; current partial stage is secondary.',
            pair_checks=pair_checks,excluded_groups={k:sorted(v) for k,v in excluded.items()},
            stage={str(s):stats([g for g in groups if g['stage']==s]) for s in range(1,7) if any(g['stage']==s for g in groups)},
            primary=stats(primary),primary_weighted=weighted(primary),primary_weighted_task_equal=weighted(primary,True),
            latest=stats(latest),latest_weighted=weighted(latest),
            difficulty={d:stats([g for g in primary if g['difficulty']==d]) for d in ['zero_observed','mixed_observed','all_observed']},
            exposure={d:stats([g for g in primary if g['exposure']==d]) for d in ['in_sft','first_appearance_in_RL','prior_RL_but_not_in_sft']},
            timing={label:stats([g for g in primary if lo<=g['round']%25<hi]) for label,lo,hi in [('first5',0,5),('middle10',5,15),('last10',15,25)]},
            sft=sft,sft_total_rows=sum(d['samples'] for d in sft.values()),sft_unique_rows=len(all_unique),sft_exposure_histogram=dict(C.Counter(repeated.values())))

result['stage_metrics']={}
for s in range(1,7):
    record={}
    for arm,mm in [('e4',metrics['e4']),('ec0',[m for n,ms in metrics.items() if n!='e4' for m in ms])]:
        sub=[m for m in mm if (s-1)*25<m['global_step']<=s*25 and (arm=='e4' or m['global_step']<=cutoff)]
        if not sub: continue
        record[arm]={k:avg(m[k] for m in sub) for k in ['train_success_rate','entropy_token_mean','grad_norm','traj_positive_credit_fraction','mean_episode_turns','real_actor_rows','real_rollout_rows','step_seconds']}
        record[arm]['updates']=len(sub)
        record[arm]['entropy_last5']=avg(m['entropy_token_mean'] for m in sub[-5:])
    result['stage_metrics'][str(s)]=record

# Outcome-homogeneous does not mean zero GROW advantage when gamma<1.
result['group_outcomes']={}
for s in range(1,6):
    gs=[g for g in groups if g['stage']==s]
    if not gs: continue
    result['group_outcomes'][str(s)]={arm:{'all_failure':sum(g[key]==0 for g in gs),'mixed':sum(0<g[key]<1 for g in gs),'all_success':sum(g[key]==1 for g in gs),'groups':len(gs)} for arm,key in [('e4','a'),('ec0','b')]}
    for arm,d in [('e4',base),('ec0',new)]:
        nonzero=0
        for g in gs:
            if g['a' if arm=='e4' else 'b']!=1: continue
            returns=np.concatenate([.995**np.arange(d[g['round'],8*g['group']+j]['turns']-1,-1,-1) for j in range(8)])
            nonzero+=int(returns.std()>1e-12)
        result['group_outcomes'][str(s)][arm]['all_success_nonconstant_discounted_returns']=nonzero

# Behavioral breakdown with an unconditional denominator, plus failure-conditional context.
result['behavior']={}; result['paired_both_success_speed']={}
for f in fams:
    byarm={}
    gs=[g for g in primary if g['cat']==f]
    pairkeys=[(g['round'],8*g['group']+j) for g in gs for j in range(8)]
    for arm,d in [('e4',base),('ec0',new)]:
        es=[d[k] for k in pairkeys]; fails=[e for e in es if e['won']<.5]; wins=[e for e in es if e['won']>.5]
        fail_counts=C.Counter(failure_stage(e) for e in fails)
        probes={
            'grid_regression':lambda e:e.get('stage',{}).get('diag',{}).get('grid_regressions',0)>0,
            'target_unseen_gt90pct':lambda e:e.get('stage',{}).get('diag',{}).get('frac_target_unseen',0)>.9,
            'zero_detected_hit':lambda e:e.get('stage',{}).get('diag',{}).get('hits',1)==0,
            'ever_died':lambda e:(e.get('last_deaths',0) or 0)>(e.get('initial_deaths',0) or 0),
        }
        byarm[arm]=dict(episodes=len(es),wins=len(wins),fails=len(fails),failure_stages=dict(fail_counts),
                       mean_all_steps=avg(e['steps'] for e in es),mean_success_turns=avg(e['turns'] for e in wins),
                       failure_share_of_decision_rows=sum(e['turns'] for e in fails)/sum(e['turns'] for e in es),
                       probes={k:{'all':avg(fn(e) for e in es),'success':avg(fn(e) for e in wins),'failure':avg(fn(e) for e in fails)} for k,fn in probes.items()})
    result['behavior'][f]=byarm
    keys=[k for k in pairkeys if base[k]['won']>.5 and new[k]['won']>.5]
    result['paired_both_success_speed'][f]=dict(pairs=len(keys),e4_steps=avg(base[k]['steps'] for k in keys),ec_steps=avg(new[k]['steps'] for k in keys))

# Initialization sensitivity, task breadth, and longitudinal revisits.
matched=[]; matched_pairs=0
for g in primary:
    keys=[(g['round'],8*g['group']+j) for j in range(8) if base[g['round'],8*g['group']+j]['initial_state_sha256']==new[g['round'],8*g['group']+j]['initial_state_sha256']]
    matched_pairs+=len(keys)
    if keys: matched.append(dict(g,a=avg(base[k]['won'] for k in keys),b=avg(new[k]['won'] for k in keys),diff=avg(new[k]['won']-base[k]['won'] for k in keys)))
result['same_initial_state_sensitivity']=stats(matched)
result['same_initial_state_sensitivity']['episodes']=matched_pairs
result['same_initial_state_sensitivity']['aggregation']='Equal retained group weight despite varying matching-pair counts; see extra_analysis for episode-weighted sensitivity.'
bytask=C.defaultdict(list)
for g in primary: bytask[g['task']].append(g)
taskrows=[dict(task=t,cat=cat[t],groups=len(gs),e4=avg(g['a'] for g in gs),ec=avg(g['b'] for g in gs),delta=avg(g['diff'] for g in gs),net_extra_wins=sum(g['diff']*8 for g in gs)) for t,gs in bytask.items()]
taskrows.sort(key=lambda r:r['net_extra_wins'],reverse=True)
result['task_breadth']=dict(tasks=len(taskrows),better=sum(g['delta']>0 for g in taskrows),worse=sum(g['delta']<0 for g in taskrows),tie=sum(g['delta']==0 for g in taskrows),top10=taskrows[:10],bottom10=taskrows[-10:])
drop={g['task'] for g in taskrows[:5]}
result['without_top5_tasks']=stats([g for g in primary if g['task'] not in drop])
result['without_smelt']=stats([g for g in primary if g['cat']!='smelt'])
revisits=[]; bt=C.defaultdict(list)
for g in groups:
    if g['round']<100: bt[g['task']].append(g)
for t,gs in bt.items():
    gs.sort(key=lambda g:(g['round'],g['group']))
    a,z=gs[0],gs[-1]
    if z['round']-a['round']>=40:
        revisits.append(dict(task=t,round=z['round'],a=z['a']-a['a'],b=z['b']-a['b'],diff=(z['b']-a['b'])-(z['a']-a['a'])))
result['revisit_ge40_rounds']=stats(revisits)
result['revisit_ge40_rounds'].pop('episodes',None)
result['revisit_ge40_rounds']['definition']='First-to-last success-rate change per task, with endpoints at least40rounds apart, both before round100.'

# Exact fixed validation pairs before/after each SFT; share32 tasks across stages.
def vals_by_call(arm):
    calls=C.defaultdict(list)
    for e in validation[arm]: calls[e['call']].append(e)
    return [calls[k] for k in sorted(calls)]
def valdiff(aa,bb,r):
    aa={(e['task'],e['seed']):e for e in aa};bb={(e['task'],e['seed']):e for e in bb}
    assert set(aa)==set(bb)
    return [dict(task=k[0],round=r,a=aa[k]['won'],b=bb[k]['won'],diff=bb[k]['won']-aa[k]['won']) for k in aa if not any(e.get('infra_error') or e.get('eval_invalid') for e in [aa[k],bb[k]])]
result['validation']={}; allvd=[]
for s in range(1,5):
    a=vals_by_call(f'ec0s{s}')[-1];b=vals_by_call(f'ec0s{s+1}')[0]
    vd=valdiff(a,b,s);allvd+=vd
    result['validation'][str(s)]=dict(before_wins=sum(v['a'] for v in vd),after_wins=sum(v['b'] for v in vd),episodes=len(vd),ci95_task=pct(cluster_draw(vd)))
result['validation']['pooled']=dict(paired_observations=len(allvd),unique_tasks=len({v['task'] for v in allvd}),mean_immediate_gain=avg(v['diff'] for v in allvd),ci95_task=pct(cluster_draw(allvd)))
result['validation']['e4_wins_by_checkpoint']=[sum(e['won'] for e in es) for es in vals_by_call('e4')]
result['validation']['ec_initial_and_pre_sft_wins']={a:[sum(e['won'] for e in es) for es in vals_by_call(a)] for a in validation if a!='e4'}

result['costs']={}
for name in ['e4']+[f'ec0s{k}' for k in range(1,5)]:
    result['costs'][name]=jread(f'outputs/rl_runs/_launch/ec_audit/train_{name}.done.json')
result['costs']['completed_sft_pipeline_hours']=sum(v['pipeline_cost']['wall_seconds']/3600 for v in sft.values() if v['pipeline_cost'])
result['costs']['completed_sft_optimization_hours']=sum(v['train_report']['train_wall_seconds']/3600 for v in sft.values() if v['train_report'])
result['costs']['completed_ec_RL_hours']=sum(result['costs'][f'ec0s{k}']['wall_seconds']/3600 for k in range(1,5))

save('analysis.json',result)
save('paired_groups.json',groups)
save('metrics.json',metrics)
save('task_effects.json',taskrows)
save('manifest.json',dict(created_client_time=result['snapshot_client_time'],sources=manifest,cutoff_round_exclusive=cutoff))
with (OUT/'episodes_snapshot.jsonl').open('w') as f:
    for arm,es in episodes.items():
        for e in es:
            if arm=='e4' or e['round']<cutoff: f.write(json.dumps(dict(e,arm=arm),ensure_ascii=False)+'\n')
print(json.dumps({k:result[k] for k in ['snapshot_client_time','cutoff_round_exclusive','pair_checks','stage','primary_weighted','latest_weighted','difficulty','exposure','timing','validation','task_breadth','without_top5_tasks','without_smelt','revisit_ge40_rounds']},ensure_ascii=False,indent=1))
