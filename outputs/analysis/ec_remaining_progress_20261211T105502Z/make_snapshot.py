from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from collections import defaultdict
import json,csv,sys,statistics,hashlib,shutil,os,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
A=ROOT/'outputs/rl_runs/_launch/ec_remaining_20261210'
OLD=ROOT/'outputs/rl_runs/_launch/e4_continuation_20261209r3'
NOW=datetime.now(timezone.utc)
DEST=ROOT/'outputs/analysis'/('ec_remaining_progress_'+NOW.strftime('%Y%m%dT%H%M%SZ'))
DEST.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log
sources={}
def js(p):
 p=Path(p);b=p.read_bytes();sources[str(p)]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return json.loads(b)
def jl(p):
 p=Path(p);b=p.read_bytes();sources[str(p)]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return [json.loads(x) for x in b.splitlines() if x.strip()]
def save(name,data): (DEST/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(name,rows):
 with (DEST/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
ecu=[]
for stage in range(7,11):
 for r in jl(A/f'ecLs{stage}_updates.jsonl'): ecu.append(dict(r,stage=stage))
cutoff=ecu[-1]['global_step']
assert [r['global_step'] for r in ecu]==list(range(151,cutoff+1))
rlu=jl(OLD/'updates.jsonl')
assert [r['global_step'] for r in rlu]==list(range(151,251))
for r in ecu:assert r['round']==r['global_step']-1 and r['scheduled_training_slots']==64 and r['metrics']['actor/lr']==2e-6
train=[]
for arm,names in [('RL',['e4']),('EC',[f'ec0s{s}' for s in range(1,7)])]:
 for i,name in enumerate(names):
  rows,source=parse_log(ROOT/f'outputs/rl_runs/{name}/train.log',name,offset=25*i if arm=='EC' else 0,expected_steps=25 if arm=='EC' else 150,allow_partial=False)
  for r in rows:train.append(dict(arm=arm,update=r['global_step'],success=r['train_success_rate'],entropy=r['entropy_token_mean'],grad_norm=r['grad_norm'],precision='console_0.001'))
for arm,updates in [('RL',rlu),('EC',ecu)]:
 for r in updates:
  m=r['metrics'];train.append(dict(arm=arm,update=r['global_step'],success=m['episode/success_rate'],entropy=m['actor/entropy_loss'],grad_norm=m['actor/grad_norm'],precision='full_precision'))
csvwrite('training_curves.csv',train)
# Pair actual training episodes, with the union of complete-group infrastructure exclusions.
excluded=set()
for f in [A/'ecL_infra_groups.jsonl',OLD/'e4_infra_groups.jsonl']:
 for r in jl(f):excluded.add((r['train_seq'],r['round'],r['group_id']))
def read_episodes(paths):
 train={};val=defaultdict(list)
 for p in paths:
  for r in jl(p):
   if r['split']=='train' and 150<=r['round']<cutoff:
    key=(r['round'],r['env_id']);assert key not in train;train[key]=r
   elif r['split']=='val':val[(str(p),r['call'])].append(r)
 return train,val
et,ev=read_episodes([ROOT/f'outputs/rl_runs/ecLs{s}/episodes.jsonl' for s in range(7,11)])
rt,rv=read_episodes([ROOT/'outputs/rl_runs/e4L/episodes.jsonl'])
assert set(et)==set(rt) and len(et)==len(ecu)*64
matched=[]
for key in sorted(et):
 e,r=et[key],rt[key]
 assert all(e[k]==r[k] for k in ['task','seed','task_config_sha256','train_seq','round','group_id'])
 if (e['train_seq'],e['round'],e['group_id']) in excluded:continue
 assert not e.get('infra_error') and not r.get('infra_error')
 matched.append(dict(update=e['round']+1,env_id=e['env_id'],task=e['task'],seed=e['seed'],ec_win=int(e['won']),rl_win=int(r['won'])))
csvwrite('paired_training_episodes.csv',matched)
segments=[]
for stage in range(7,11):
 lo=25*(stage-1)+1;hi=min(stage*25,cutoff)
 er=[x for x in ecu if lo<=x['global_step']<=hi];rr=[x for x in rlu if lo<=x['global_step']<=hi]
 pairs=[x for x in matched if lo<=x['update']<=hi]
 ent=[x['metrics']['actor/entropy_loss'] for x in er]
 ent5=[float(np.mean(ent[i-4:i+1])) for i in range(4,len(ent))]
 item=dict(stage=stage,first_update=lo,last_update=hi,updates=len(er),scheduled=len(er)*64,
           ec_retained=sum(x['retained_training_slots'] for x in er),paired_episodes=len(pairs),
           ec_train_success=statistics.mean(x['metrics']['episode/success_rate'] for x in er),
           rl_train_success=statistics.mean(x['metrics']['episode/success_rate'] for x in rr),
           paired_ec_success=statistics.mean(x['ec_win'] for x in pairs),
           paired_rl_success=statistics.mean(x['rl_win'] for x in pairs),
           ec_entropy_mean=statistics.mean(ent),ec_entropy_first5=statistics.mean(ent[:5]),ec_entropy_last5=statistics.mean(ent[-5:]),
           ec_entropy_min=min(ent),ec_entropy_below_030_updates=[x['global_step'] for x in er if x['metrics']['actor/entropy_loss']<.3],
           ec_entropy_min_rolling5=min(ent5),rl_entropy_mean=statistics.mean(x['metrics']['actor/entropy_loss'] for x in rr),
           ec_grad_mean=statistics.mean(x['metrics']['actor/grad_norm'] for x in er),
           rl_grad_mean=statistics.mean(x['metrics']['actor/grad_norm'] for x in rr))
 segments.append(item)
csvwrite('segment_summary.csv',segments)
# Fixed diagnostic panels. Verify each task/seed/config against the post-150 reference.
refpath=ROOT/'outputs/rl_runs/ec0v6/episodes.jsonl'
refrows=[r for r in jl(refpath) if r['split']=='val']
ref={(r['task'],r['seed']):r for r in refrows}
assert len(ref)==64
def validate_diag(path,call):
 k=(str(path),call)
 if k in ev:rows=ev[k]
 elif k in rv:rows=rv[k]
 else:rows=[r for r in jl(path) if r['split']=='val' and r['call']==call]
 assert len(rows)==64 and {(r['task'],r['seed']) for r in rows}==set(ref)
 assert all(not r.get('eval_invalid') and r['task_config_sha256']==ref[(r['task'],r['seed'])]['task_config_sha256'] for r in rows)
 return int(sum(r['won'] for r in rows))
diag=[]
for stage in range(6,10):
 h=js(A/f'ec_health/consolidation{stage}.json')
 for side in ['before','after']:
  path=Path(h[side+'_source']).resolve();call=h[side]['call']
  # Stored paths have an equivalent /mnt/liyang alias; normalize to this checkout.
  paths=[ROOT/'outputs/rl_runs'/path.parent.name/'episodes.jsonl']
  w=validate_diag(paths[0],call);assert w==h[side]['wins']
  diag.append(dict(arm='EC',update=stage*25,side=side,wins=w,total=64,success=w/64))
for r in rlu:
 if r.get('diagnostic'):
  step=r['global_step'];calls=sorted(k[1] for k in rv);call=calls[(step-175)//25]
  w=validate_diag(ROOT/'outputs/rl_runs/e4L/episodes.jsonl',call);assert w==r['diagnostic']['successes']
  diag.append(dict(arm='RL',update=step,side='after_RL',wins=w,total=64,success=w/64))
csvwrite('diagnostic64.csv',diag)
# Log-only diagnostics (rounded); complete boundary JSON is authoritative for update count.
log_extra=[]
for stage in range(7,11):
 path=ROOT/f'outputs/rl_runs/ecLs{stage}/train.log'
 rows,check=parse_log(path,f'ecLs{stage}',offset=(stage-1)*25,expected_steps=25,allow_partial=stage==10)
 text=path.read_text(errors='replace')
 for line in text.splitlines():
  m=re.search(r'\bstep:(\d+) - .*actor/pg_loss:',line)
  if not m:continue
  step=int(m[1])+(stage-1)*25
  if step>cutoff:continue
  vals={k:float(v) for k,v in re.findall(r'([A-Za-z_][A-Za-z0-9_./-]*):(-?[0-9.]+(?:e[-+]?\d+)?)',line)}
  log_extra.append(dict(update=step,clipfrac=vals.get('actor/pg_clipfrac'),ppo_kl=vals.get('actor/ppo_kl'),seconds=vals.get('timing_s/step')))
assert len(log_extra)==len(ecu)
csvwrite('ppo_diagnostics_rounded.csv',log_extra)
# Completed benchmark results: never substitute diagnostic results for held-out development.
paper=js(OLD/'paper_metrics.json');completed=[]
for name in ['e4','e4c','e4L','e4b','ebf','ec0','ec1']:
 m=paper['models'][name];u=m['unseen']['benchmark_weighted'];t=m['trained']['benchmark_weighted']
 completed.append(dict(model='e4bF' if name=='ebf' else name,unseen_ASR=u['ASR'],trained_ASR=t['ASR'],unseen_AUC=u['AUC_exact'],unseen_ASR_at_200=u['success_by_budget']['200']))
csvwrite('completed_development.csv',completed)
status=js(A/'status.json');events=jl(A/'events.jsonl')
done=[js(p) for p in sorted(A.glob('*.done.json'))]
completed_cost=sum(x['allocated_GPU_hours'] for x in done if x['name'].startswith(('train_ecL','sft_ecL')))
started=[x for x in events if x.get('event')=='stage_started' and x.get('name')==status['phase']][-1]
ongoing=(NOW-datetime.fromisoformat(started['utc'])).total_seconds()/3600*8
health=[js(A/f'ec_health/stage{s}_first5.json') for s in range(7,11)]
sft=[]
for s in range(7,10):
 report=js(ROOT/f'outputs/sft/ecL_s{s}/sft_report.json');check=js(A/f'ecL_s{s}_data_check.json')
 sft.append(dict(stage=s,samples=report['samples'],tasks=report['tasks'],loss=report['metrics']['train_loss'],passed=check['accepted'],truncated=report['truncated_samples'],train_test_disjoint=check['train_test_disjoint']))
summary=dict(snapshot_utc=NOW.isoformat(),snapshot_client_time=NOW.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),
 phase=status['phase'],controller_alive=Path('/proc/2434715').exists(),stop_requested=(A/'STOP_REQUESTED.json').exists(),
 completed_global_updates=cutoff,new_updates=cutoff-150,new_scheduled_slots=len(ecu)*64,new_retained_slots=sum(r['retained_training_slots'] for r in ecu),
 final_target_updates=250,remaining_updates=250-cutoff,last_update=ecu[-1],stages=segments,health_first5=[dict(stage=h['stage'],mean=h['entropy_mean'],complete=h['complete']) for h in health],
 paired_training=dict(episodes=len(matched),ec_success=statistics.mean(x['ec_win'] for x in matched),rl_success=statistics.mean(x['rl_win'] for x in matched),config_mismatches=0),
 latest_rounded_ppo=log_extra[-5:],all_logged_metrics_finite=True,diagnostic64=diag,sft=sft,
 infra_ledger=jl(A/'ecL_infra_groups.jsonl'),
 gpu_hours=dict(completed_stages=completed_cost,ongoing_stage_estimate=ongoing,new_total_estimate=completed_cost+ongoing,with_original_ec0_estimate=207.1988+completed_cost+ongoing),
 ecL_development_started=any(ROOT.glob('outputs/rl_runs/eval_r2_grow_s0_atlas_ecL_c*/episodes.jsonl')),
 eor_started=(A/'eor_progress.json').exists(),completed_development=completed,
 limitations=['Training curves are on-policy diagnostics, not held-out performance.',
 'Console-derived early points and PPO diagnostics are rounded to 0.001. Extension metrics are full precision.',
 'Entropy is the existing token-mean diagnostic; gradient norm is before clipping.',
 'The 0.30 entropy stop applies to the first-five mean of each new EC segment only.',
 'Diagnostic64 is small and repeatedly observed; it is not the complete development benchmark.',
 'Snapshot excludes uncommitted updates and unfinished rollout episodes. No training settings were changed.'])
save('snapshot.json',summary);save('source_manifest.json',sources)
shutil.copyfile(__file__,DEST/'make_snapshot.py')
# Scientific static figures, with independent axes and explicit missing evaluations.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white'})
colors={'EC':'#d55e00','RL':'#0072b2'}
fig,axs=plt.subplots(2,2,figsize=(13,8.4),layout='constrained')
for ax,key,title,ylabel,scale in [(axs[0,0],'success','A. Training success (same scheduled tasks)','Success (%)',100),
                                 (axs[0,1],'entropy','B. Policy entropy','Token-mean entropy',1),
                                 (axs[1,0],'grad_norm','C. Gradient norm before clipping','L2 norm (pre-clip)',1)]:
 for arm in ['RL','EC']:
  rr=[r for r in train if r['arm']==arm and r['update']>=151 and r['update']<=cutoff]
  xs=np.array([r['update'] for r in rr]);ys=np.array([r[key]*scale for r in rr])
  ax.plot(xs,ys,color=colors[arm],alpha=.18,lw=.85)
  # Smooth within each 25-update segment, not across optimizer/SFT boundaries.
  for lo in [151,176,201,226]:
   sel=(xs>=lo)&(xs<lo+25)
   if sel.sum()>=5: ax.plot(xs[sel][4:],np.convolve(ys[sel],np.ones(5)/5,'valid'),color=colors[arm],lw=2,label=('e4L' if arm=='RL' else 'ecL')+' (5-update mean)' if lo==151 else None)
 ax.set(title=title,xlabel='Global RL update',ylabel=ylabel,xlim=(150,250));ax.grid(alpha=.2)
 for b in [175,200,225]:ax.axvline(b,color='#8a8a8a',ls=':',lw=.8,alpha=.65)
 ax.legend(fontsize=8,loc='upper left' if key=='grad_norm' else 'best')
axs[0,0].set_ylim(30,101)
axs[0,1].axhline(.3,color='#555555',ls='--',lw=1)
axs[0,1].text(151,.302,'0.30: segment first-5 mean guard only',fontsize=8,color='#555555',va='bottom')
ax=axs[1,1]
for side,marker,style,label in [('before','s','--','EC before SFT'),('after','o','-','EC after SFT')]:
 rr=[r for r in diag if r['arm']=='EC' and r['side']==side]
 ax.plot([r['update'] for r in rr],[r['success']*100 for r in rr],marker+style,color=colors['EC'],alpha=.6 if side=='before' else 1,label=label,lw=1.7)
 for r in rr:
  ax.annotate(str(r['wins'])+'/64',(r['update'],r['success']*100),textcoords='offset points',xytext=(0,10 if side=='before' and r['update']==225 else (-14 if side=='before' else 7)),ha='center',fontsize=8,color=colors['EC'])
rr=[r for r in diag if r['arm']=='RL']
ax.plot([r['update'] for r in rr],[r['success']*100 for r in rr],'o-',color=colors['RL'],label='e4L (completed)',lw=1.7)
for r in rr:ax.annotate(str(r['wins'])+'/64',(r['update'],r['success']*100),textcoords='offset points',xytext=(0,-14),ha='center',fontsize=8,color=colors['RL'])
ax.text(247,82,'EC 250\npending',ha='right',fontsize=9,color=colors['EC'])
ax.set(title='D. Fixed 64-episode diagnostic (not full development)',xlabel='Global RL update',ylabel='Diagnostic success (%)',xticks=[150,175,200,225,250],xlim=(146,254),ylim=(53,86));ax.grid(alpha=.2);ax.legend(fontsize=8,loc='lower left')
fig.suptitle('EC extension progress: update '+str(cutoff)+'/250 | '+NOW.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M PST'),fontsize=14)
for ext in ['png','pdf']:fig.savefig(DEST/('progress_curves.'+ext),dpi=190)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for name in ['e4','e4c','e4L','ec0','ec1']:
 m=paper['models'][name]['unseen']['benchmark_weighted'];curve=m['success_by_budget']
 axs[0].plot([int(k) for k in curve],[v*100 for v in curve.values()],'o-',label=name,lw=1.6,ms=4)
axs[0].set(title='Completed unseen-development budget curves',xlabel='Environment-step budget',ylabel='Benchmark-weighted success (%)');axs[0].grid(alpha=.2);axs[0].legend(fontsize=8)
axs[1].plot([150,172,250],[paper['models'][n]['unseen']['benchmark_weighted']['ASR']*100 for n in ['e4','e4c','e4L']],'o--',color=colors['RL'],label='RL: measured endpoints')
axs[1].scatter([150],[paper['models']['ec0']['unseen']['benchmark_weighted']['ASR']*100],color=colors['EC'],label='ec0: measured endpoint',s=48)
axs[1].scatter([150],[paper['models']['ec1']['unseen']['benchmark_weighted']['ASR']*100],color='#009e73',label='ec1: second training run',s=48)
axs[1].text(239,76.2,'ecL at 250:\nnot evaluated yet',ha='center',color=colors['EC'],fontsize=10)
axs[1].set(title='Measured full-development endpoints',xlabel='Global RL update',ylabel='Unseen-development success (%)',xlim=(142,258),ylim=(66,81));axs[1].grid(alpha=.2);axs[1].legend(fontsize=8,loc='lower right')
for ext in ['png','pdf']:fig.savefig(DEST/('completed_development_curves.'+ext),dpi=190)
plt.close(fig)
print(json.dumps({'destination':str(DEST),'snapshot_client_time':summary['snapshot_client_time'],'updates':cutoff,'new_slots':summary['new_scheduled_slots'],'paired_training':summary['paired_training'],'segments':segments,'ppo_last5':log_extra[-5:],'cost':summary['gpu_hours'],'eor_started':summary['eor_started']},indent=2))
