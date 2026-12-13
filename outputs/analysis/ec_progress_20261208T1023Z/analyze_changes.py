"""Extra diagnostics for this snapshot; no new environment interactions."""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timedelta
import json,csv,hashlib
import numpy as np

P=Path(__file__).resolve().parent;ROOT=P.parents[2]
D=json.loads((P/'analysis.json').read_text());CUT=D['e4b_progress']['cutoff_update']
def read(path):return [json.loads(line) for line in path.read_text().splitlines()]
train=read(P/'e4b_episodes.jsonl')
val=defaultdict(list)
for r in train:
    if r['split']=='val':val[r['call']].append(r)

def compare_val(base,method):
    def valid(rows):
        rows=[r for r in rows if not r.get('eval_invalid') and not r.get('infra_error')]
        out={(r['task'],r['seed']):r for r in rows}
        assert len(out)==len(rows)
        return out
    a,b=valid(base),valid(method);assert a.keys()==b.keys()
    assert all(a[k]['task_config_sha256']==b[k]['task_config_sha256'] for k in a)
    groups=defaultdict(list)
    for k in sorted(a):groups[k[0]].append(b[k]['won']-a[k]['won'])
    names=sorted(groups);sums=np.array([sum(groups[n]) for n in names]);ns=np.array([len(groups[n]) for n in names])
    rng=np.random.default_rng(0);ids=rng.integers(0,len(names),size=(10000,len(names)))
    boot=sums[ids].sum(1)/ns[ids].sum(1)
    return {'episodes':len(a),'task_names':len(names),'base_success':sum(r['won'] for r in a.values())/len(a),
        'method_success':sum(r['won'] for r in b.values())/len(b),'difference':float(sums.sum()/ns.sum()),
        'ci95':np.percentile(boot,[2.5,97.5]).tolist(),
        'paired_win_tie_loss':dict(Counter('win' if b[k]['won']>a[k]['won'] else 'loss' if b[k]['won']<a[k]['won'] else 'tie' for k in a)),
        'configuration_mismatches':0,'observed_state_mismatches':sum(a[k]['initial_state_sha256']!=b[k]['initial_state_sha256'] for k in a),
        'scope':'32 fixed training-pool diagnostic task names, 2 trials each; paired task-name clusters, 10000 bootstrap draws, seed0; descriptive, unadjusted'}

ec1s4=[r for r in read(ROOT/'outputs/rl_runs/ec1s4/episodes.jsonl') if r['split']=='val' and r['call']==2]
ec1s5=[r for r in read(ROOT/'outputs/rl_runs/ec1s5/episodes.jsonl') if r['split']=='val' and r['call']==1]
val_comparisons={
    'e4b100_minus_e4b75':compare_val(val[4],val[5]),
    'e4b100_minus_e4b0':compare_val(val[1],val[5]),
    'ec1_100_pre_SFT_minus_e4b100':compare_val(val[5],ec1s4),
    'ec1_100_post_SFT_minus_e4b100':compare_val(val[5],ec1s5)}

windows=[];recent={}
for m,rows in D['training_history'].items():
    recent[m]={}
    for count in [10,25]:
        q=[r for r in rows if CUT-count<r['global_step']<=CUT]
        assert len(q)==count
        recent[m][str(count)]={'start':q[0]['global_step'],'end':q[-1]['global_step'],
            'ASR':sum(r['train_success_exact']*r['valid_episodes'] for r in q)/sum(r['valid_episodes'] for r in q),
            'entropy':float(np.mean([r['entropy_token_mean'] for r in q])),
            'grad_norm':float(np.mean([r['grad_norm'] for r in q])),
            'step_seconds':float(np.mean([r['step_seconds'] for r in q]))}
    for start in range(0,CUT,25):
        end=min(CUT,start+25);q=[r for r in rows if start<r['global_step']<=end]
        windows.append({'model':m,'start_update':start+1,'end_update':end,'complete_window':end-start==25,
            'valid_episodes':sum(r['valid_episodes'] for r in q),
            'success':sum(r['train_success_exact']*r['valid_episodes'] for r in q)/sum(r['valid_episodes'] for r in q),
            'entropy':float(np.mean([r['entropy_token_mean'] for r in q])),
            'grad_norm':float(np.mean([r['grad_norm'] for r in q])),
            'update_seconds':float(np.mean([r['step_seconds'] for r in q]))})

ref={}
for stage in range(1,7):
    for r in read(ROOT/f'outputs/rl_runs/ec1s{stage}/episodes.jsonl'):
        if r['split']=='train' and r['round']<CUT:ref[(r['round'],r['env_id'])]=r
pairs=[(r,ref[(r['round'],r['env_id'])]) for r in train
    if r['split']=='train' and r['round']<CUT and not r.get('excluded_from_update')
    and not ref[(r['round'],r['env_id'])].get('excluded_from_update')]
assert all(a['fam']==b['fam'] and a['fam'] in ('mine','craft','smelt','kill') for a,b in pairs)
pair_families=[]
for start in range(0,CUT,25):
    end=min(CUT,start+25)
    # smelting also has a craft_item prefix; use the recorded dispatch family.
    for fam in ['mine','craft','smelt','kill']:
        rr=[(a,b) for a,b in pairs if start<=a['round']<end and a['fam']==fam]
        if not rr:continue
        pair_families.append({'start_update':start+1,'end_update':end,'family':fam,'episodes':len(rr),
            'task_names':len({a['task'] for a,b in rr}),'task_seed_groups':len({(a['round'],a['group_id']) for a,b in rr}),
            'e4b_ASR':sum(a['won'] for a,b in rr)/len(rr),'ec1_ASR':sum(b['won'] for a,b in rr)/len(rr),
            'ec1_minus_e4b_pp':100*sum(b['won']-a['won'] for a,b in rr)/len(rr)})

aggregate=[]
for fam in ['mine','craft','smelt','kill']:
    rr=[(a,b) for a,b in pairs if a['fam']==fam]
    aggregate.append({'family':fam,'episodes':len(rr),'task_names':len({a['task'] for a,b in rr}),
        'task_seed_groups':len({(a['round'],a['group_id']) for a,b in rr}),
        'e4b_ASR':sum(a['won'] for a,b in rr)/len(rr),'ec1_ASR':sum(b['won'] for a,b in rr)/len(rr),
        'ec1_minus_e4b_pp':100*sum(b['won']-a['won'] for a,b in rr)/len(rr)})

previous=Path(D['snapshot']['previous_snapshot'])
checks={}
for name in ['ec1_all_analysis.json','ec1_all_complete.json']:
    a=hashlib.sha256((P/name).read_bytes()).hexdigest();b=hashlib.sha256((previous/name).read_bytes()).hexdigest()
    checks[name]={'sha256':a,'same_as_previous_snapshot':a==b};assert a==b
infra=read(P/'e4b_infra_groups.jsonl');by_update=Counter(r['round']+1 for r in infra)
progress=D['e4b_progress'];now=datetime.fromisoformat(D['snapshot']['checked_at'])
result={'cutoff':CUT,'windows':windows,'recent_at_same_update':recent,'paired_training_families':pair_families,
    'paired_training_families_all_observed':aggregate,
    'diagnostic_comparisons':val_comparisons,'All_unchanged':checks,
    'infra_summary':{'groups':len(infra),'excluded_slots':8*len(infra),'excluded_slot_fraction':8*len(infra)/(64*CUT),
        'updates':sorted(by_update),'max_groups_in_one_update':max(by_update.values()),
        'error_kinds':sorted({x['error_kind'] for r in infra for x in r['reasons']}),
        'reasons':sorted({x['error_reason'] for r in infra for x in r['reasons']})},
    'projected_RL_finish_PST':[ (now+timedelta(hours=progress[k])).isoformat() for k in [
        'estimated_RL_hours_remaining_from_recent_updates','estimated_RL_hours_remaining_including_elapsed_overhead']],
    'training_family_counts':dict(Counter(r['fam'] for r in train if r['split']=='train' and r['round']<CUT)),
    'diagnostic_family_counts_per_call':dict(Counter(r['fam'] for r in val[1])),
    'family_note':'The recorded fam field reflects actual dispatch. craft_item task names include both craft and smelt; prefixes cannot separate them.',
    'entropy_note':'Legacy token-mean, pre-update diagnostic including framework padding; not the trajectory-weighted entropy regularizer; source rounded to 0.001.'}
(P/'changes.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
for name,rows in [('training_windows.csv',windows),('paired_training_families.csv',pair_families),
                  ('paired_training_windows.csv',progress['paired_training_windows'])]:
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('DIAGNOSTIC',json.dumps(val_comparisons))
print('RECENT',json.dumps(recent))
print('WINDOWS',json.dumps(windows))
print('FAMILIES',json.dumps(pair_families))
print('INFRA',result['infra_summary']);print('ETA',result['projected_RL_finish_PST'])
