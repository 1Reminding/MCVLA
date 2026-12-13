"""Analyze completed e4b and e4bF training and the four completed dev runs."""
from pathlib import Path
from collections import defaultdict,Counter
import ast,contextlib,csv,hashlib,json,math,re,sys
import numpy as np

P=Path(__file__).resolve().parent;ROOT=P.parents[2]
sys.path[:0]=[str(ROOT/'scripts/rl'),str(ROOT/'scripts/analysis')]
import analyze_clean as ac
import paper_metrics_phase2 as pm
from ec_training_diagnostics import parse_log,ENTROPY_NOTE

def read(path):return [json.loads(x) for x in path.read_text().splitlines()]
def write(name,value): (P/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
meta=json.loads((ROOT/'configs/atlas_meta.json').read_text());cat,pool=meta['category'],meta['pool_sizes']
splits={n:set(json.loads((ROOT/'configs'/f).read_text())) for n,f in
        [('unseen','clean_test_tasks.json'),('trained','clean_eval_trained_tasks.json')]}
names=['e4','ec0','ec1','e4b'];excluded,exclusions=ac.evaluation_exclusions(names)
models={n:ac.model(n,cat,splits['unseen'],splits['trained'],excluded) for n in names}
dev_rows={n:pm.load(n,cat,splits['unseen']|splits['trained']) for n in names}
assert all(len(r)==2200 for r in dev_rows.values())
for n in names:
    assert set(dev_rows[n])==set(dev_rows['e4'])
    for k,r in dev_rows[n].items():
        assert r['task_config_sha256']==dev_rows['e4'][k]['task_config_sha256']
comparisons={};curves={};step_comparisons={}
with (P/'detailed_comparisons.log').open('w') as log,contextlib.redirect_stdout(log):
    for method,base in [('ec0','e4'),('ec1','e4b'),('e4b','e4'),('ec1','ec0')]:
        label=f'{method}_minus_{base}';comparisons[label]={};step_comparisons[label]={}
        for split,ts in splits.items():
            comparisons[label][split]=ac.compare(models[base][split],models[method][split],pool,label+' '+split)
            a={k:r for k,r in dev_rows[base].items() if k not in excluded and r['task'] in ts}
            b={k:r for k,r in dev_rows[method].items() if k not in excluded and r['task'] in ts}
            step_comparisons[label][split]=pm.compare(a,b,cat,pool)
for name in names:
    curves[name]={}
    for split,ts in splits.items():
        rows={k:r for k,r in dev_rows[name].items() if k not in excluded and r['task'] in ts}
        counts=Counter(r['task'] for r in rows.values());family_tasks=Counter(cat[t] for t in counts)
        weight={t:pool[cat[t]]/sum(pool.values())/family_tasks[cat[t]] for t in counts}
        hist=np.zeros(601)
        for r in rows.values():
            if r['won']:hist[r['steps']]+=weight[r['task']]/counts[r['task']]
        curves[name][split]=np.cumsum(hist).tolist()
        assert abs(curves[name][split][-1]-json.loads((P/'development_metrics.json').read_text())['models'][name][split]['benchmark_weighted']['ASR'])<1e-12

previous=ROOT/'outputs/analysis/ec_progress_20261208T1023Z/analysis.json'
old=json.loads(previous.read_text());history={k:old['training_history'][k] for k in ['e4','ec0','ec1']}
history['e4b'],diagnostics=parse_log(ROOT/'outputs/rl_runs/e4b/train.log','e4b',expected_steps=150,allow_partial=False)
episodes={};train={};validation={}
for name in names:
    runnames=[name] if name in ('e4','e4b') else [f'{name}s{i}' for i in range(1,7)]
    rs=[]
    for rn in runnames:rs+=read(ROOT/f'outputs/rl_runs/{rn}/episodes.jsonl')
    episodes[name]=rs;train[name]={(r['round'],r['env_id']):r for r in rs if r['split']=='train'}
    assert len(train[name])==9600
    if name=='e4b':
        for row in history[name]:
            rr=[r for r in rs if r['split']=='train' and r['round']+1==row['global_step']]
            assert len(rr)==64
            valid=[r for r in rr if not r.get('excluded_from_update')]
            row['train_success_exact']=sum(r['won'] for r in valid)/len(valid);row['valid_episodes']=len(valid)
    if name in ('ec0','ec1','e4'):
        validation[name]=old['diagnostic_validation'][name]
    else:
        calls=defaultdict(list)
        for r in rs:
            if r['split']=='val':calls[r['call']].append(r)
        validation[name]=[]
        for i,(call,rr) in enumerate(sorted(calls.items())):
            assert len(rr)==64
            valid=[r for r in rr if not r.get('eval_invalid') and not r.get('infra_error')]
            validation[name].append({'update':25*i,'call':call,'valid':len(valid),'wins':sum(r['won'] for r in valid),'ASR':sum(r['won'] for r in valid)/len(valid)})
after=read(ROOT/'outputs/rl_runs/e4bfv/episodes.jsonl');assert len(after)==64
before=[r for r in episodes['e4b'] if r['split']=='val' and r['call']==7]
def diag_compare(a,b):
    a={(r['task'],r['seed']):r for r in a};b={(r['task'],r['seed']):r for r in b}
    assert a.keys()==b.keys() and len(a)==64
    diffs=defaultdict(list)
    for k in a:
        assert not a[k].get('eval_invalid') and not b[k].get('eval_invalid')
        assert a[k]['task_config_sha256']==b[k]['task_config_sha256']
        diffs[k[0]].append(b[k]['won']-a[k]['won'])
    means=np.array([np.mean(v) for _,v in sorted(diffs.items())]);rng=np.random.default_rng(0)
    ids=rng.integers(0,len(means),size=(10000,len(means)));ci=np.percentile(means[ids].mean(1),[2.5,97.5])
    return {'before_successes':sum(r['won'] for r in a.values()),'after_successes':sum(r['won'] for r in b.values()),
        'episodes':64,'tasks':32,'difference':float(means.mean()),'ci95':ci.tolist(),
        'observed_state_mismatches':sum(a[k]['initial_state_sha256']!=b[k]['initial_state_sha256'] for k in a)}
sft_diag=diag_compare(before,after)
validation['e4bF']=[{'update':150,'valid':64,'wins':sum(r['won'] for r in after),'ASR':sum(r['won'] for r in after)/64}]

paired_windows=[];training_post_first={};training_families=[]
with (P/'training_comparisons.log').open('w') as log,contextlib.redirect_stdout(log):
    for method,base in [('ec0','e4'),('ec1','e4b')]:
        assert train[method].keys()==train[base].keys()
        common=[]
        for k,a in train[base].items():
            b=train[method][k]
            assert (a['task'],a['seed'])==(b['task'],b['seed'])
            if a.get('task_config_sha256') and b.get('task_config_sha256'):assert a['task_config_sha256']==b['task_config_sha256']
            if not a.get('excluded_from_update') and not b.get('excluded_from_update'):common.append((k,a,b))
        for start in range(0,150,25):
            rr=[(a,b) for k,a,b in common if start<=k[0]<start+25]
            paired_windows.append({'method':method,'base':base,'start_update':start+1,'end_update':start+25,
                'episodes':len(rr),'base_ASR':sum(a['won'] for a,b in rr)/len(rr),
                'method_ASR':sum(b['won'] for a,b in rr)/len(rr),
                'difference':sum(b['won']-a['won'] for a,b in rr)/len(rr),
                'included_in_post_consolidation_aggregate':start>=25})
        selected=[(k,a,b) for k,a,b in common if k[0]>=25]
        a={k:(r['task'],cat[r['task']],r['won']) for k,r,s in selected}
        b={k:(s['task'],cat[s['task']],s['won']) for k,r,s in selected}
        result=ac.compare(a,b,pool,f'Training26-150 {method}-{base}')
        result['unweighted_episode_difference']=sum(s['won']-r['won'] for k,r,s in selected)/len(selected)
        result['paired_episodes']=len(selected);result['note']='Excludes first25 updates per Claude 2026-12-08; benchmark family weights, equal task names within family. On-policy training diagnostic, not held-out evaluation or causal estimate.'
        training_post_first[f'{method}_minus_{base}']=result

# Hugging Face logging rows; progress bars provide the actual optimizer step.
sft_rows=[];step=None
for line in (ROOT/'outputs/rl_runs/_launch/ec_followup_20261207/sft_e4bF.log').read_text().splitlines():
    matches=re.findall(r'(\d+)/3331',line)
    if matches:step=int(matches[-1])
    if "{'loss':" in line:
        row=ast.literal_eval(line[line.index("{'loss':"):].strip());assert step is not None
        assert all(math.isfinite(v) for v in row.values());sft_rows.append({'step':step,**row})
assert [r['step'] for r in sft_rows]==list(range(10,3331,10))
sft_summary={'logged_points':len(sft_rows),'optimizer_steps':3331,'mean_loss_reported':json.loads((P/'sft_report.json').read_text())['metrics']['train_loss'],
    'first_50_points_mean_loss':float(np.mean([r['loss'] for r in sft_rows[:50]])),
    'last_50_points_mean_loss':float(np.mean([r['loss'] for r in sft_rows[-50:]])),
    'loss_range':[min(r['loss'] for r in sft_rows),max(r['loss'] for r in sft_rows)],'all_logged_values_finite':True}
for name,rows in [('training_paired_windows.csv',paired_windows),('e4bF_sft_curve.csv',sft_rows),*[(f'{m}_updates.csv',h) for m,h in history.items()]]:
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
result={'development_comparisons':comparisons,'development_paired_steps':step_comparisons,'development_budget_curves':curves,
    'development_scope':{'executed_episodes_each':2392,'scored_episodes_each':2200,'unseen_tasks':137,'trained_tasks':138,'repeats':8,'excluded':exclusions,'family_weights':pool,'initial_configuration_mismatches':0},
    'training_history':history,'training_paired_windows':paired_windows,'training_26_150':training_post_first,
    'diagnostic_validation':validation,'e4bF_diagnostic':sft_diag,'e4bF_sft_curve':sft_rows,'e4bF_sft_summary':sft_summary,
    'entropy_note':ENTROPY_NOTE,'All_unchanged_metrics':old['All_metrics'],
    'All_snapshot_source':str(previous),'All_analysis_sha256':hashlib.sha256((ROOT/'outputs/eval/ec_phase2_all/extensions/ec1/analysis.json').read_bytes()).hexdigest()}
assert json.loads((ROOT/'outputs/eval/ec_phase2_all/extensions/ec1/analysis.json').read_text())==json.loads((ROOT/'outputs/analysis/ec_progress_20261208T1023Z/ec1_all_analysis.json').read_text())
write('analysis.json',result)
for label,x in comparisons.items():
    print(label,{s:{'scores':v['weighted'],'gain_pp':100*(v['weighted'][1]-v['weighted'][0]),'CI':[100*z for z in v['weighted_ci95']]} for s,v in x.items()})
print('PAIRED_STEPS',step_comparisons['ec1_minus_e4b']);print('SFT',sft_summary,sft_diag)
print('TRAINING26_150',{k:(v['weighted'],v['weighted_ci95'],v['unweighted_episode_difference']) for k,v in training_post_first.items()})
print('WINDOWS',paired_windows)
