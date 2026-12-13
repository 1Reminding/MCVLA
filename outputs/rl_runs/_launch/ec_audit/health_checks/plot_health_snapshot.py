"""Read-only live training audit and CPU plots; never changes training inputs."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import csv
import json
import re
import shutil
import statistics
import subprocess
import sys

ROOT = Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
AUDIT = ROOT / 'outputs/rl_runs/_launch/ec_audit'
sys.path.insert(0, str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log
from run_ec_pipeline import check_frozen, valid_terminal

now=datetime.now(timezone.utc)
out=AUDIT/'health_checks'/now.strftime('%Y%m%dT%H%M%SZ')
out.mkdir()
metrics,proof=parse_log(ROOT/'outputs/rl_runs/e4/train.log','e4')
n=metrics[-1]['local_step']
raw=(ROOT/'outputs/rl_runs/e4/episodes.jsonl').read_bytes()
lines=raw.splitlines()
if raw and not raw.endswith(b'\n'):
    lines=lines[:-1]
all_rows=[json.loads(line) for line in lines]
train=[r for r in all_rows if r['split']=='train' and r['round']<n]
valid=[r for r in train if not r.get('excluded_from_update')]
validation=[r for r in all_rows if r['split']=='val']
schedule={(r['round'],r['env_id']):(r['task'],r['seed']) for r in json.loads((AUDIT/'paired_schedule.json').read_text())}
assert len(train)==n*64 and len({(r['round'],r['env_id']) for r in train})==len(train)
assert all(schedule[(r['round'],r['env_id'])]==(r['task'],r['seed']) for r in train)
assert all(r['terminal_protocol_version']==2 and r['done_on_death_enabled'] is False for r in train+validation)
assert all(r.get('infra_error') or valid_terminal(r) for r in train+validation)
assert all(r.get('infra_error') or (r.get('paired_init') and r['effective_reset_seed']==r['seed'] and r['callback_rng_seed']==r['seed']) for r in train+validation)
ledger=[json.loads(l) for l in (AUDIT/'e4_infra_groups.jsonl').read_text().splitlines()]
excluded={(r['round'],r['group_id']) for r in ledger}
assert all(bool(r.get('excluded_from_update'))==((r['round'],r['env_id']//8) in excluded) for r in train)
for m in metrics:
    group=[r for r in valid if r['round']==m['local_step']-1]
    assert len(group)==m['trajectory_count']
    assert abs(sum(bool(r['won']) for r in group)/len(group)-m['train_success_rate'])<=.00051
    assert sum(r['turns'] for r in group)==m['real_rollout_rows']
    assert m['real_actor_rows']==min(4096,m['real_rollout_rows'])
check_frozen()
with (out/'e4_steps.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
log=(ROOT/'outputs/rl_runs/e4/train.log').read_text(errors='replace')
fatal_patterns=['Error executing job','RayTaskError','CUDA out of memory','NCCL.*(?:Error|error)']
fatal={p:len(re.findall(p,log)) for p in fatal_patterns}
assert not any(fatal.values()),fatal
summary={'checked_utc':now.isoformat(),'client_time':now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),
    'phase':json.loads((AUDIT/'status.json').read_text())['phase'],'completed_updates':n,'target_updates':150,
    'train_logged_for_completed_updates':len(train),'retained_train_episodes':len(valid),
    'retained_successes':sum(bool(r['won']) for r in valid),
    'pooled_retained_train_success_rate':sum(bool(r['won']) for r in valid)/len(valid),
    'excluded_groups':len(ledger),'excluded_episodes':len(train)-len(valid),
    'excluded_group_fraction_so_far':len(excluded)/(8*n),'exclusion_records':ledger,
    'validation_slots':len(validation),'validation_successes':sum(bool(r['won']) for r in validation),
    'validation_invalid':sum(bool(r.get('eval_invalid')) for r in validation),
    'deaths_increase_episodes':sum(r.get('last_deaths',0)>r.get('initial_deaths',0) for r in train if r.get('last_deaths') is not None),
    'valid_success_mean_environment_steps':statistics.mean(r['steps'] for r in valid if r['won']),
    'valid_failure_mean_environment_steps':statistics.mean(r['steps'] for r in valid if not r['won']),
    'latest_metrics':metrics[-1],
    'metric_summary':{key:{'min':min(m[key] for m in metrics),'max':max(m[key] for m in metrics),'mean':statistics.mean(m[key] for m in metrics),'latest':metrics[-1][key]} for key in ['train_success_rate','entropy_token_mean','pg_loss','grad_norm','traj_positive_credit_fraction','step_seconds']},
    'audit_passed':True,'checks':['Current approved execution hashes verified; original e4 execution receipt preserved','Every completed round has64 unique scheduled slots','All task/seed assignments match','Full8-episode group exclusions','Success-rate denominator excludes invalid group','Valid-only row counts/sampling','Respawn protocol v2','All logged metrics finite'],
    'fatal_log_pattern_counts':fatal,'disk_free_TiB':shutil.disk_usage(ROOT).free/2**40,
    'notes':['Train tasks change each round; the success trace is not fixed-task evaluation.','Entropy is the pre-update token-mean logger diagnostic, including framework padding.','Positive credit is absolute normalized-advantage mass with trajectory weights, not gradient contribution.','Policy-gradient loss can be negative and is not an SFT cross-entropy loss.','e4 completed150/150; EC continuation in progress, final paired evaluation pending.']}

# Fixed diagnostic validation is32 training-pool tasks x2 seeds, not the final benchmark.
import numpy as np
calls=defaultdict(dict)
for row in validation:
    calls[row['call']][(row['task'],row['seed'])]=row
train_pool=set(json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text()))
validation_points=[]
for call, episodes in sorted(calls.items()):
    if len(episodes)!=64:
        continue
    valid_eps=[r for r in episodes.values() if not r.get('eval_invalid')]
    validation_points.append({'step':(call-1)*25,'episodes':len(valid_eps),
        'wins':sum(bool(r['won']) for r in valid_eps),'success_rate':statistics.mean(bool(r['won']) for r in valid_eps),
        'unique_tasks':len({r['task'] for r in valid_eps}),
        'training_pool_tasks':len({r['task'] for r in valid_eps}&train_pool),
        'families':{fam:{'wins':sum(bool(r['won']) for r in valid_eps if r['task'].split(':')[0]==fam),
                         'episodes':sum(r['task'].split(':')[0]==fam for r in valid_eps)}
                    for fam in sorted({r['task'].split(':')[0] for r in valid_eps})}})
base=calls[min(calls)];last=calls[max(calls)]
assert set(base)==set(last) and all(base[k]['task_config_sha256']==last[k]['task_config_sha256'] for k in base)
bytask=defaultdict(list)
for k in sorted(base):
    if not (base[k].get('eval_invalid') or last[k].get('eval_invalid')):
        bytask[k[0]].append(float(last[k]['won'])-float(base[k]['won']))
means=np.array([np.mean(v) for _,v in sorted(bytask.items())])
idx=np.random.default_rng(0).integers(0,len(means),size=(20000,len(means)))
summary['diagnostic_validation']={'points':validation_points,
    'paired_initial_to_latest':{'gain_pp':100*float(means.mean()),'task_cluster_ci95_pp':[float(x) for x in 100*np.quantile(means[idx].mean(1),[.025,.975])],
        'gain_pairs':sum(bool(last[k]['won']) and not bool(base[k]['won']) for k in base),
        'loss_pairs':sum(bool(base[k]['won']) and not bool(last[k]['won']) for k in base)},
    'note':'32 training-pool tasks x2 fixed seeds; unweighted diagnostic, not unseen or final275-task evaluation. Intervals are task-cluster bootstrap snapshots, not sequentially adjusted significance tests.'}
summary['early_and_recent']={label:{key:statistics.mean(m[key] for m in window) for key in ['train_success_rate','entropy_token_mean','pg_loss','grad_norm','traj_positive_credit_fraction','step_seconds']} for label,window in [('first20',metrics[:20]),('last20',metrics[-20:])]}
steady=[m['step_seconds'] for m in metrics[-20:] if m['local_step']%25]
summary['remaining_e4_training_hours_estimate']=(150-n)*statistics.mean(steady)/3600 + max(0,(150//25-n//25))*6/60
summary['remaining_time_note']='Recent ordinary iteration durations plus6min per remaining periodic validation; excludes EC and final evaluation, and can vary.'
ckpt=ROOT/f'outputs/rl_runs/e4/ckpt/global_step_{n//25*25}/actor'
if n>=25:
    shards={kind:[ckpt/f'{kind}_world_size_8_rank_{i}.pt' for i in range(8)] for kind in ['model','optim','extra_state']}
    assert all(p.is_file() and p.stat().st_size>0 for paths in shards.values() for p in paths)
    summary['checkpoint_verified']={'step':n//25*25,'shards':{kind:len(paths) for kind,paths in shards.items()}}
with (out/'validation_steps.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['step','episodes','wins','success_rate','unique_tasks','training_pool_tasks'])
    writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in validation_points)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
fig,axs=plt.subplots(2,3,figsize=(15.5,8.5))
x=[m['local_step'] for m in metrics]
blue='#2563eb';orange='#e87918'
specs=[('train_success_rate','Train success (rotating tasks)','Success rate'),('validation','Fixed training-task validation (32 x2)','Success rate'),('entropy_token_mean','Policy entropy diagnostic','Token-mean entropy'),('pg_loss','Policy-gradient loss','Signed loss'),('grad_norm','Gradient norm before clipping','L2 norm'),('traj_positive_credit_fraction','Positive advantage mass','Share')]
for ax,(key,title,ylabel) in zip(axs.flat,specs):
    if key=='validation':
        ax.plot([v['step'] for v in validation_points],[v['success_rate'] for v in validation_points],'-o',color='#16a34a',lw=2,ms=6)
        for v in validation_points:
            ax.annotate(f"{v['wins']}/{v['episodes']}",(v['step'],v['success_rate']),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
    else:
        values=[m[key] for m in metrics]
        ax.plot(x,values,'-',color=blue,alpha=.25,lw=1,label='Per update')
        if n>=10:
            ax.plot(x[9:],np.convolve(values,np.ones(10)/10,mode='valid'),'-',color=blue,lw=2,label='Trailing10 updates')
        else:
            ax.plot(x,values,'-o',color=blue,lw=2,ms=5,label='Per update')
        if key=='train_success_rate':ax.legend(loc='lower right',fontsize=8)
    if key in ['train_success_rate','validation','traj_positive_credit_fraction']:
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylim(0,1)
    if key=='traj_positive_credit_fraction':
        ax.axhline(.5,ls='--',color='#64748b',label='Row-mean diagnostic (50%)')
        ax.legend(loc='lower left',fontsize=8)
    if key=='entropy_token_mean':ax.set_ylim(.3,max(.7,max(m[key] for m in metrics)+.04))
    for step in sorted(r+1 for r,g in excluded if r<n):ax.axvline(step,color=orange,ls=':',alpha=.85,lw=1.3)
    ax.set(title=title,xlabel='Completed RL update',ylabel=ylabel,xlim=(-2,n+3))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.grid(alpha=.15)
fig.suptitle(f'e4 training health | {n}/150 updates | {len(valid)} valid / {len(train)} scheduled episodes',fontsize=16,fontweight='bold',y=.985)
fig.text(.5,.938,f"Snapshot {now.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M PST')} | Orange line: one8-episode training group excluded at update8",ha='center',fontsize=10,color='#475569')
fig.text(.5,.025,'Fixed validation uses training-pool tasks; final unseen evaluation is pending. Entropy is a logger diagnostic; advantage mass is not gradient credit.',ha='center',fontsize=9,color='#475569')
fig.tight_layout(rect=(0,.05,1,.92))
for ext in ['png','pdf']:fig.savefig(out/f'e4_health.{ext}',dpi=160,bbox_inches='tight')
plt.close(fig)
summary['artifacts']={key:str(out/f'e4_health.{key}') for key in ['png','pdf']}
summary['artifacts'].update(csv=str(out/'e4_steps.csv'),validation_csv=str(out/'validation_steps.csv'))
(out/'health_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
(AUDIT/'health_latest.json').write_text(json.dumps({'summary':str(out/'health_summary.json'),**summary['artifacts']},indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
