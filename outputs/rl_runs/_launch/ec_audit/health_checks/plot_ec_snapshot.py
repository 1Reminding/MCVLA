"""Read-only EC progress/data audit and same-update reference curves."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import csv
import json
import re
import shutil
import statistics
import sys

ROOT = Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
AUDIT = ROOT/'outputs/rl_runs/_launch/ec_audit'
sys.path.insert(0, str(ROOT/'scripts/rl'))
from ec_training_diagnostics import collect
from run_ec_pipeline import check_frozen, valid_terminal

now = datetime.now(timezone.utc)
out = AUDIT/'health_checks'/now.strftime('%Y%m%dT%H%M%SZ_ec')
out.mkdir()
metrics, sources, missing = collect(ROOT/'outputs/rl_runs', False)
ec = [m for m in metrics if m['arm'] == 'ec0']
n = ec[-1]['global_step']
ref = [m for m in metrics if m['arm'] == 'e4' and m['global_step'] <= n]
check_frozen()
schedule = {(r['round'],r['env_id']):(r['task'],r['seed']) for r in json.loads((AUDIT/'paired_schedule.json').read_text())}
ledger = [json.loads(x) for x in (AUDIT/'ec0_infra_groups.jsonl').read_text().splitlines()]
excluded = {(r['round'],r['group_id']) for r in ledger}
assert len(excluded) == len(ledger) <= 36
assert max(Counter(r for r,g in excluded).values(), default=0) <= 2
episodes = []
for experiment in sorted({m['experiment'] for m in ec}):
    raw = (ROOT/f'outputs/rl_runs/{experiment}/episodes.jsonl').read_bytes()
    lines = raw.splitlines()
    if not raw.endswith(b'\n'):
        lines = lines[:-1]
    episodes.extend({**json.loads(line),'source_experiment':experiment} for line in lines)
train = [r for r in episodes if r['split'] == 'train' and r['round'] < n]
valid = [r for r in train if not r.get('excluded_from_update')]
assert len(train) == n*64 and len({(r['round'],r['env_id']) for r in train}) == len(train)
assert all(schedule[(r['round'],r['env_id'])] == (r['task'],r['seed']) for r in train)
assert all(bool(r.get('excluded_from_update')) == ((r['round'],r['env_id']//8) in excluded) for r in train)
assert all(r.get('terminal_protocol_version') == 2 and r.get('done_on_death_enabled') is False for r in train)
assert all(r.get('infra_error') or valid_terminal(r) for r in train)
assert all(r.get('infra_error') or (r.get('paired_init') and r['effective_reset_seed']==r['seed'] and r['callback_rng_seed']==r['seed']) for r in train)
reference_rows = [r for r in map(json.loads,(ROOT/'outputs/rl_runs/e4/episodes.jsonl').read_text().splitlines()) if r['split']=='train' and r['round']<n]
reference = {(r['round'],r['env_id']):r for r in reference_rows}
compared = [r for r in train if r.get('task_config_sha256') and reference[(r['round'],r['env_id'])].get('task_config_sha256')]
assert all(r['task_config_sha256'] == reference[(r['round'],r['env_id'])]['task_config_sha256'] for r in compared)
for m in ec:
    group = [r for r in valid if r['round'] == m['global_step']-1]
    assert len(group) == m['trajectory_count']
    assert abs(sum(bool(r['won']) for r in group)/len(group)-m['train_success_rate']) <= .00051
    assert sum(r['turns'] for r in group) == m['real_rollout_rows']
    assert m['real_actor_rows'] == min(4096,m['real_rollout_rows'])

# Audit only completed retained episodes; active/future episodes are untouched.
retained = {(r['round'],r['env_id']):r for r in valid}
metas, frame_count = {}, 0
events_raw = (AUDIT/'events.jsonl').read_bytes()
events_lines = events_raw.splitlines()
if not events_raw.endswith(b'\n'):
    events_lines = events_lines[:-1]
frame_acceptances = [e for e in map(json.loads, events_lines)
                     if e['event']=='frames_accepted' and e.get('through_round')==n
                     and e['retained_episodes']==len(retained)]
frame_proof = frame_acceptances[-1] if frame_acceptances else None
# The pipeline already verifies every image at segment boundaries. Reuse that
# exact immutable-prefix acceptance rather than repeating hundreds of thousands
# of filesystem queries while the next GPU stage is running.
paths = [] if frame_proof else (ROOT/'outputs/rl_runs/ec0_frames').glob('*/meta.json')
for path in paths:
    identity = re.search(r'_r(\d+)_e(\d+)_s', path.parent.name)
    if not identity or (int(identity[1]),int(identity[2])) not in retained:
        continue
    meta = json.loads(path.read_text())
    key = (meta['round'],meta['env_id'])
    assert key not in metas and key in retained
    row = retained[key]
    assert meta['split']=='train' and not meta['hinted']
    assert (meta['task'],meta['seed'],bool(meta['won'])) == (row['task'],row['seed'],bool(row['won']))
    assert len(meta['actions']) == row['turns'] and len(meta['turn_ends']) == row['turns']+1
    for field in ['terminal_protocol_version','terminal_reason','done_on_death_enabled','task_config_sha256']:
        assert meta[field] == row[field]
    names = {p.name for p in path.parent.iterdir()}
    expected_frames = {f't{t:03d}.jpg' for t in range(row['turns']+1)}
    assert expected_frames <= names
    frame_count += len(expected_frames)
    metas[key] = str(path)
if frame_proof:
    frame_count = sum(r['turns']+1 for r in valid)
else:
    assert set(metas) == set(retained)

health = {p.stem:json.loads(p.read_text()) for p in (AUDIT/'ec_health').glob('*.json')}
vals = defaultdict(list)
for r in episodes:
    if r['split']=='val':
        vals[(r['source_experiment'],r['call'])].append(r)
val_summary = []
for (experiment,call),rows in sorted(vals.items()):
    keep = [r for r in rows if not r.get('eval_invalid')]
    val_summary.append(dict(experiment=experiment,call=call,slots=len(rows),valid=len(keep),
        wins=sum(bool(r['won']) for r in keep),invalid=len(rows)-len(keep)))

def window(data):
    return {key:statistics.mean(m[key] for m in data) for key in ['train_success_rate','entropy_token_mean','pg_loss','grad_norm','step_seconds']}

keys = ['train_success_rate','entropy_token_mean','pg_loss','grad_norm']
last = ec[-1]
remaining = (25-last['local_step'])*statistics.mean(m['step_seconds'] for m in ec[-5:])
summary = dict(checked_utc=now.isoformat(),client_time=now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),
    phase=json.loads((AUDIT/'status.json').read_text())['phase'],global_updates=n,stage=last['experiment'],
    stage_updates=last['local_step'],stage_target=25,total_target=150,
    consolidations_completed=len(list(AUDIT.glob('sft_ec*.done.json'))),
    post_sft_validations_completed=len([k for k in health if k.startswith('consolidation')]),
    latest_metrics=last,metric_windows={'first5':window(ec[:5]),'last5':window(ec[-5:]),'all':window(ec)},
    e4_same_updates={'windows':{'first5':window(ref[:5]),'last5':window(ref[-5:]),'all':window(ref)},
        'valid':sum(not r.get('excluded_from_update') for r in reference_rows),
        'wins':sum(bool(r['won']) for r in reference_rows if not r.get('excluded_from_update'))},
    metric_ranges={key:{'min':min(m[key] for m in ec),'max':max(m[key] for m in ec)} for key in keys},
    training={'scheduled_completed':len(train),'retained':len(valid),'wins':sum(bool(r['won']) for r in valid),
        'success_rate':sum(bool(r['won']) for r in valid)/len(valid),'excluded_groups':len(excluded),
        'excluded_episodes':len(train)-len(valid),'infra_error_episodes':sum(bool(r.get('infra_error')) for r in train),
        'groups_completed':n*8,'exclusion_fraction_of_completed_groups':len(excluded)/(n*8),
        'groups_plan':1200,'exclusion_fraction_of_planned_groups':len(excluded)/1200,
        'unique_tasks':len({r['task'] for r in train}),'requested_init_pairs_checked':len(compared),'requested_init_mismatches':0,
        'retained_action_rows':sum(r['turns'] for r in valid),'retained_frame_files_checked':frame_count,
        'frame_verification_source':frame_proof or 'Full frame/action audit in this snapshot'},
    validation=val_summary,health=health,infra_ledger=ledger,sources=sources,
    stop_flags={p:(AUDIT/p).exists() for p in ['ec_health/STOP.json','STOP_REQUESTED.json']},
    next_segment_end_eta_pst=(now+timedelta(seconds=remaining+360)).astimezone(ZoneInfo('America/Los_Angeles')).isoformat() if remaining else None,
    eta_note='Remaining iterations at recent mean +6min final validation; excludes merge/data checks/SFT and ignores partial current-step progress.',
    disk_free_TiB=shutil.disk_usage(ROOT).free/2**40,
    notes=['All completed training metrics are finite; task/seed, initialization, whole-group masks, row budgets and retained frame coverage passed.',
           'Success curves rotate tasks and are not fixed-task evaluation.',
           'Entropy is the legacy pre-update token-mean diagnostic, not the trajectory-weighted entropy objective.',
           'Before the first consolidation, e4 and EC use the same recipe; differences are rollout/training stochasticity, not an EC effect.',
           'Main unseen-task evaluation has not started.'])

summary['segments'] = []
summary['sft'] = []
for stage in range(1,int(last['experiment'].removeprefix('ec0s'))+1):
    segment = {'stage':stage}
    for arm,rows,episode_rows in [('ec0',ec,valid),('e4',ref,[r for r in reference_rows if not r.get('excluded_from_update')])]:
        selected = [m for m in rows if (stage-1)*25 < m['global_step'] <= stage*25]
        outcomes = [r for r in episode_rows if (stage-1)*25 <= r['round'] < stage*25]
        segment[arm] = {'updates':len(selected),'metrics':window(selected),'last5':window(selected[-5:]),
                        'episodes':len(outcomes),'wins':sum(bool(r['won']) for r in outcomes),
                        'pooled_success_rate':sum(bool(r['won']) for r in outcomes)/len(outcomes)}
    summary['segments'].append(segment)
    data_path = ROOT/f'outputs/sft/ec0_s{stage}_data.jsonl.summary.json'
    if data_path.exists():
        d=json.loads(data_path.read_text())
        sft={'stage':stage,**{k:d[k] for k in ['samples','tasks','max_per_task','through_round']}}
        for key,path in [('training',ROOT/f'outputs/sft/ec0_s{stage}/sft_report.json'),
                         ('data_checks',AUDIT/f'ec{stage}_data_check.json'),
                         ('cost',AUDIT/f'sft_ec{stage}.done.json')]:
            if path.exists():
                d=json.loads(path.read_text())
                if key=='data_checks':
                    d={k:d[k] for k in ['accepted','samples','max_sequence_length','truncated_samples','prompt_token_ids_equal','pixels_equal','train_test_disjoint']}
                sft[key]=d
        summary['sft'].append(sft)

for name,rows in [('ec_steps',ec),('e4_same_updates',ref)]:
    with (out/f'{name}.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
import numpy as np
summary['paired_sft_validation_diagnostics'] = []
for key in sorted(k for k in health if k.startswith('consolidation')):
    h=health[key];stage=h['consolidation']
    a={(r['task'],r['seed']):r for r in vals[(f'ec0s{stage}',2)]}
    b={(r['task'],r['seed']):r for r in vals[(f'ec0s{stage+1}',1)]}
    assert a.keys()==b.keys()
    by_task=defaultdict(list)
    for k in a:
        if not (a[k].get('eval_invalid') or b[k].get('eval_invalid')):
            by_task[k[0]].append(float(b[k]['won'])-float(a[k]['won']))
    values=np.array([np.mean(v) for v in by_task.values()])
    indices=np.random.default_rng(0).integers(len(values),size=(20000,len(values)))
    summary['paired_sft_validation_diagnostics'].append({'stage':stage,'delta_pp':100*float(values.mean()),
        'task_bootstrap_ci95_pp':list(100*np.quantile(values[indices].mean(1),[.025,.975])),
        'note':'Exploratory snapshot on32 training-pool tasks; no sequential adjustment or checkpoint selection.'})
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
fig,axes = plt.subplots(2,3,figsize=(15,8))
specs=[('train_success_rate','Training success (rotating tasks)','Success rate'),('entropy_token_mean','Policy entropy diagnostic','Token-mean entropy'),
       ('pg_loss','Policy-gradient loss','Signed loss'),('grad_norm','Gradient norm before clipping','L2 norm'),
       ('traj_positive_credit_fraction','Positive advantage mass','Share')]
for ax,(key,title,ylabel) in zip(axes.flat,specs):
    for rows,color,label,ls in [(ref,'#64748b','e4, same updates','--'),(ec,'#2563eb','EC','-')]:
        x=[m['global_step'] for m in rows];y=[m[key] for m in rows]
        ax.plot(x,y,color=color,alpha=.2,lw=1)
        width=min(5,len(rows));ma=np.convolve(y,np.ones(width)/width,mode='valid')
        ax.plot(x[width-1:],ma,color=color,ls=ls,lw=2,label=label+' (5-update mean)')
    for rnd,grp in excluded:
        ax.axvline(rnd+1,color='#ea580c',ls=':',alpha=.7,lw=1)
    for s in range(1,summary['consolidations_completed']+1):
        if s*25<n:
            ax.axvline(s*25+.5,color='#a855f7',ls='--',alpha=.5,lw=1)
    ax.set(title=title,xlabel='Completed RL update',ylabel=ylabel,xlim=(0,n+1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.grid(alpha=.15)
    if key in ['train_success_rate','traj_positive_credit_fraction']:
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
    if key=='entropy_token_mean':
        ax.axhline(.3,color='#dc2626',ls=':',label='First5 mean stop threshold:0.30');ax.set_ylim(.25,.7)
    if key=='grad_norm':ax.set_ylim(bottom=0)
    if key in ['train_success_rate','entropy_token_mean']:ax.legend(fontsize=8,loc='best')
ax=axes.flat[-1]
if not summary['consolidations_completed']:
    ax.bar(['e4 initial','EC initial'],[31/64,val_summary[0]['wins']/val_summary[0]['valid']],color=['#94a3b8','#2563eb'],width=.5)
    for i,wins in enumerate([31,val_summary[0]['wins']]):ax.text(i,wins/64+.025,f'{wins}/64',ha='center')
    ax.text(.5,.85,'First consolidation: pending at update25\nNo before/after SFT result yet',transform=ax.transAxes,ha='center',va='center',fontsize=10)
    ax.set(title='Fixed diagnostic validation: initial only',ylabel='Success rate',ylim=(0,1))
    ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis='y',alpha=.15)
else:
    points=[]
    for row in val_summary:
        stage=int(row['experiment'].removeprefix('ec0s'))
        step=(stage-1)*25 if row['call']==1 else stage*25
        points.append((step,row['wins']/row['valid'],row['wins'],row['call']==1 and stage>1))
    ax.plot([p[0] for p in points],[p[1] for p in points],'-o',color='#2563eb',lw=2,ms=5,label='EC')
    reference_val=[r for r in map(json.loads,(ROOT/'outputs/rl_runs/e4/episodes.jsonl').read_text().splitlines()) if r['split']=='val' and (r['call']-1)*25<=n]
    reference_calls=defaultdict(list)
    for r in reference_val:reference_calls[(r['call']-1)*25].append(r)
    ax.plot(sorted(reference_calls),[sum(bool(r['won']) for r in reference_calls[s])/64 for s in sorted(reference_calls)],'--o',color='#64748b',ms=4,label='e4')
    for step,value,wins,post in points:
        ax.annotate(str(wins)+'/64',(step,value),xytext=(10,8) if post else (-7,-16),
                    textcoords='offset points',ha='left' if post else 'right',fontsize=8,color='#2563eb')
        if post:ax.scatter([step],[value],marker='^',s=60,color='#a855f7',zorder=4)
    ax.set(title='Fixed validation: before/after SFT',xlabel='Completed RL update',ylabel='Success rate',ylim=(.35,.75),xlim=(-7,n+12))
    ax.legend(fontsize=8,loc='upper left');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.15)
fig.suptitle(f'EC progress | {last["experiment"]}: {last["local_step"]}/25 | {n}/150 RL updates | {len(valid)} retained episodes',fontweight='bold',fontsize=15,y=.99)
fig.text(.5,.94,now.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M PST')+' | Blue: EC; gray: e4 same-update reference; orange: excluded infrastructure group',ha='center',fontsize=9)
fig.text(.5,.02,'Purple lines/triangles: completed SFT boundaries/post-SFT validation. All validation shown uses32 training-pool tasks, not the unseen benchmark.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,.91))
for ext in ['png','pdf']:fig.savefig(out/f'ec_health.{ext}',dpi=160,bbox_inches='tight')
plt.close(fig)
summary['artifacts']={ext:str(out/f'ec_health.{ext}') for ext in ['png','pdf']}
summary['artifacts']['csv']=str(out/'ec_steps.csv')
(out/'health_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
(AUDIT/'ec_health_latest.json').write_text(json.dumps({'summary':str(out/'health_summary.json'),**summary['artifacts']},indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
