from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from collections import Counter,defaultdict
import sys,json,csv,hashlib,re,shutil,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
A=ROOT/'outputs/rl_runs/_launch/ec_remaining_20261210';OLD=ROOT/'outputs/rl_runs/_launch/e4_continuation_20261209r3'
NOW=datetime.now(timezone.utc);OUT=ROOT/'outputs/analysis'/('ecL_unseen_'+NOW.strftime('%Y%m%dT%H%M%SZ'));OUT.mkdir()
sys.path[:0]=[str(ROOT/'scripts/analysis'),str(ROOT/'scripts/rl')]
from paper_metrics_phase2 import summary,compare,FAMS
from analyze_clean import weighted_cluster_ci
from run_ec_pipeline import valid_terminal
manifest={}
def read(p):
 p=Path(p);b=p.read_bytes();manifest[str(p)]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return b
def js(p):return json.loads(read(p))
def jl(p):
 b=read(p);lines=b.splitlines(keepends=True);return [json.loads(l) for l in lines if l.endswith(b'\n')]
def save(name,x):(OUT/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvsave(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
meta=js(ROOT/'configs/atlas_meta.json');cat,pool=meta['category'],meta['pool_sizes']
unseen=set(js(ROOT/'configs/clean_test_tasks.json'));trained=set(js(ROOT/'configs/clean_eval_trained_tasks.json'))
specs=[('atlas','atlas_tasks.json',15,50000017),('r4probe2','r4_probe_tasks.json',8,40000003),('etr','clean_eval_trained_nosmelt.json',15,60000011)]
# Snapshot rows from every available ecL chunk; only complete unseen inputs enter the metrics.
all_ec={};progress=[]
for tag,cfg,nchunks,base in specs:
 tasks=js(ROOT/'configs'/cfg)
 for chunk in range(nchunks):
  p=ROOT/f'outputs/rl_runs/eval_r2_grow_s0_{tag}_ecL_c{chunk}/episodes.jsonl'
  expected=Counter((task,base+j*8+k) for j,task in enumerate(tasks[chunk::nchunks]) for k in range(8))
  rows=[r for r in jl(p) if r.get('split')=='val'] if p.exists() else []
  got=Counter((r['task'],r['seed']) for r in rows);assert not (got-expected)
  complete=got==expected
  if tag!='etr':assert complete,f'Unseen source incomplete: {p}'
  progress.append(dict(tag=tag,chunk=chunk,completed=len(rows),scheduled=sum(expected.values()),complete=complete))
  all_ec[(tag,chunk)]=rows
names=['e4','ec0','e4L','ecL'];data={}
for name in names:
 d={}
 for tag,_,nchunks,_ in specs[:2]:
  for chunk in range(nchunks):
   rows=all_ec[(tag,chunk)] if name=='ecL' else jl(ROOT/f'outputs/rl_runs/eval_r2_grow_s0_{tag}_{name}_c{chunk}/episodes.jsonl')
   for r in rows:
    if r['split']!='val' or r['task'] not in unseen or (tag=='r4probe2' and cat[r['task']]!='smelt'):continue
    key=(r['task'],int(r['seed']));assert key not in d
    assert not r.get('eval_invalid') and valid_terminal(r) and not r.get('hinted')
    assert r['paired_init'] and r['seed']==r['effective_reset_seed']==r['callback_rng_seed']
    d[key]=dict(r,won=bool(r['won']>.5))
 assert set(t for t,s in d)==unseen and set(Counter(t for t,s in d).values())=={8}
 data[name]=d
assert all(set(d)==set(data['ecL']) for d in data.values())
assert all(r['task_config_sha256']==data['e4'][k]['task_config_sha256'] for d in data.values() for k,r in d.items())
models={n:summary(d.values(),cat,pool,FAMS) for n,d in data.items()}
def metric_difference(base,method,value):
 a={k:(r['task'],cat[r['task']],float(value(r))) for k,r in base.items()};b={k:(r['task'],cat[r['task']],float(value(r))) for k,r in method.items()}
 by=defaultdict(lambda:defaultdict(list))
 for k,r in base.items():by[cat[r['task']]][r['task']].append(b[k][2]-a[k][2])
 delta=sum(pool[f]*np.mean([np.mean(v) for v in ts.values()]) for f,ts in by.items())/sum(pool[f] for f in by)
 return dict(delta_pp=float(delta)*100,ci95_pp=[float(x)*100 for x in weighted_cluster_ci(a,b,pool)])
comparisons={}
for ref in ['ec0','e4L']:
 comparisons[ref]=compare(data[ref],data['ecL'],cat,pool)
 comparisons[ref]['ASR']=metric_difference(data[ref],data['ecL'],lambda r:r['won'])
 comparisons[ref]['AUC_exact']=metric_difference(data[ref],data['ecL'],lambda r:int(r['won'])*(600-r['steps'])/600)
 comparisons[ref]['budget']={str(b):metric_difference(data[ref],data['ecL'],lambda r,b=b:r['won'] and r['steps']<=b) for b in [100,200,300,400,600]}
# Paired extension-gain contrast, conditional on these fixed training runs.
gain={}
for metric,value in [('ASR',lambda r:float(r['won'])),('AUC_exact',lambda r:int(r['won'])*(600-r['steps'])/600)]:
 a={};b={};by=defaultdict(lambda:defaultdict(list))
 for k,r in data['ecL'].items():
  task,f=r['task'],cat[r['task']];rl=value(data['e4L'][k])-value(data['e4'][k]);ec=value(r)-value(data['ec0'][k]);a[k]=(task,f,rl);b[k]=(task,f,ec);by[f][task].append(ec-rl)
 delta=sum(pool[f]*np.mean([np.mean(v) for v in ts.values()]) for f,ts in by.items())/sum(pool[f] for f in by)
 gain[metric]=dict(delta_pp=float(delta)*100,ci95_pp=[x*100 for x in weighted_cluster_ci(a,b,pool)])
families={n:{f:summary(d.values(),cat,pool,[f]) for f in FAMS} for n,d in data.items()}
metricrows=[dict(model=n,updates=150 if n in ['e4','ec0'] else 250,unseen_ASR_pct=m['ASR']*100,unseen_AUC_x100=m['AUC_exact']*100,success_at_200_pct=m['success_by_budget']['200']*100,success_at_400_pct=m['success_by_budget']['400']*100) for n,m in models.items()]
csvsave('unseen_metrics.csv',metricrows);csvsave('development_progress.csv',progress)
flat=[]
for n,d in data.items():
 for k,r in sorted(d.items()):flat.append(dict(model=n,task=r['task'],seed=r['seed'],family=cat[r['task']],won=int(r['won']),steps=r['steps']))
csvsave('paired_unseen_episodes.csv',flat)
updates=[]
for s in range(7,11):
 rr=jl(A/f'ecLs{s}_updates.jsonl');assert len(rr)==25
 updates.extend(dict(r,stage=s) for r in rr)
assert [r['global_step'] for r in updates]==list(range(151,251))
assert sum(r['scheduled_training_slots'] for r in updates)==6400
rl=jl(OLD/'updates.jsonl');assert len(rl)==100
train=[]
for name,rr in [('ecL',updates),('e4L',rl)]:
 for r in rr:train.append(dict(model=name,update=r['global_step'],success=r['metrics']['episode/success_rate'],entropy=r['metrics']['actor/entropy_loss'],grad_norm=r['metrics']['actor/grad_norm']))
csvsave('training_curves.csv',train)
diag=[]
for s in range(6,11):
 h=js(A/f'ec_health/consolidation{s}.json');assert h['paired_valid']==64 and h['consecutive_large_drops']==0
 diag.append(dict(update=s*25,before=h['paired_before_wins'],after=h['paired_after_wins'],total=64))
receipts=[js(p) for p in A.glob('*.done.json') if p.name.startswith(('train_ecL','sft_ecL'))]
assert len(receipts)==9 and all(r['returncode']==0 for r in receipts)
newcost=sum(r['allocated_GPU_hours'] for r in receipts);ec_cost=207.1988+newcost
old_report=read(OLD/'report.md').decode();rl_cost=float(re.search(r'最终含退出开销的累计训练用量为 ([0-9.]+)',old_report)[1])
plan=js(A/'plan.json');state=js(A/'status.json')
rows_ec=[r for rows in all_ec.values() for r in rows]
trained_rows=[r for (tag,chunk),rows in all_ec.items() for r in rows if r['task'] in trained and (tag!='r4probe2' or cat[r['task']]=='smelt')]
# The auxiliary r4probe2 non-smelting tasks do not enter either scored split.
assert len({(r['task'],r['seed']) for r in trained_rows})==len(trained_rows)
report=dict(snapshot_utc=NOW.isoformat(),client_time=NOW.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),
 phase=state['phase'],training_complete=True,global_updates=250,new_updates=100,new_training_slots=6400,new_retained_slots=sum(r['retained_training_slots'] for r in updates),
 new_diagnostic_slots=512,final_model=str(ROOT/'outputs/sft/ecL_s10'),
 development=dict(raw_completed=sum(p['completed'] for p in progress),raw_target=2392,unseen_tasks=137,unseen_completed=1096,unseen_target=1096,trained_completed=len(trained_rows),trained_target=1104,invalid=sum(bool(r.get('eval_invalid')) for r in rows_ec),retries=sum(int(r.get('eval_retry_count',0)) for r in rows_ec)),
 pairing=dict(models=names,episodes_each=1096,tasks=137,repeats=8,config_mismatches=0,invalid_unseen=0,expected_chunk_schedules_verified=True,valid_terminal_verified=True),
 models=models,comparisons=comparisons,families=families,gain_contrast=dict(definition='(ecL-ec0)-(e4L-e4)',metrics=gain),
 bootstrap='95% paired task-cluster bootstrap, stratified by benchmark family, 10000 resamples, seed 0; conditional on fixed training runs',
 costs=dict(ecL_GPU_hours=ec_cost,ecL_new_GPU_hours=newcost,e4L_GPU_hours=rl_cost,ecL_relative_extra_pct=(ec_cost/rl_cost-1)*100,includes='RL/SFT/diagnostic startup and saving; development/All evaluation excluded'),
 diagnostic64=diag,final_entropy=updates[-1]['metrics']['actor/entropy_loss'],last5_entropy=statistics.mean(r['metrics']['actor/entropy_loss'] for r in updates[-5:]),
 eor=dict(started=(A/'eor_runtime_acceptance.json').exists(),plan=plan['jobs']['eor'],position='after ecL complete development and All'),
 queue_stopped=(A/'STOP_REQUESTED.json').exists(),all_started=(ROOT/'outputs/eval/ec_phase2_all/extensions/ecL/status.json').exists(),
 interpretation=['Unseen development is complete; trained development and All are pending.',
 'The ecL versus ec0 ASR interval crosses zero. No significant extra gain is established.',
 'The ecL versus e4L ASR interval excludes zero; comparison has equal RL updates, different compute costs.',
 'Extension-gain contrast interval crosses zero; cannot conclude EC keeps improving while RL has stopped.'])
save('report.json',report);save('sources.json',manifest);shutil.copyfile(__file__,OUT/'make_report.py')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white'})
colors={'ecL':'#d55e00','ec0':'#009e73','e4L':'#0072b2','e4':'#0072b2'}
fig,axes=plt.subplots(1,2,figsize=(12.5,4.8),layout='constrained')
for n in ['e4L','ec0','ecL']:
 m=models[n];curve=m['success_by_budget'];axes[0].plot([int(k) for k in curve],[100*v for v in curve.values()],'o-',label=n,color=colors[n],lw=2,ms=4)
 axes[0].annotate(f"{100*m['ASR']:.2f}%",(600,100*m['ASR']),xytext=(5,4 if n!='ec0' else -10),textcoords='offset points',fontsize=9,color=colors[n])
axes[0].set(title='A. Unseen-development success vs. step budget',xlabel='Environment-step budget',ylabel='Benchmark-weighted success (%)',xlim=(80,680),ylim=(24,83));axes[0].grid(alpha=.2);axes[0].legend(fontsize=9,loc='lower right')
for names0,label,color in [(['e4','e4L'],'RL: e4 to e4L','#0072b2'),(['ec0','ecL'],'EC: ec0 to ecL','#d55e00')]:
 yy=[100*models[n]['ASR'] for n in names0];axes[1].plot([150,250],yy,'o--',label=label,color=color,lw=2)
 for x,y,n in zip([150,250],yy,names0):axes[1].annotate(n+f' {y:.2f}%',(x,y),textcoords='offset points',xytext=(0,9),ha='center',fontsize=9,color=color)
axes[1].set(title='B. Full unseen-development endpoints',xlabel='Global RL update',ylabel='Benchmark-weighted success (%)',xticks=[150,175,200,225,250],xlim=(137,263),ylim=(66,83));axes[1].grid(alpha=.2);axes[1].legend(fontsize=9,loc='lower right')
axes[1].text(200,72.6,'EC gain: +2.02 pp; 95% CI [-0.68, +4.79]\nRL gain: +0.99 pp\nGain contrast: +1.03 pp; CI [-2.67, +4.81]',ha='center',va='center',fontsize=9,bbox=dict(facecolor='white',edgecolor='#dddddd',boxstyle='round,pad=.5'))
fig.suptitle('ecL: complete unseen split (137 tasks x 8 episodes) | '+NOW.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M PST'),fontsize=13)
for ext in ['png','pdf']:fig.savefig(OUT/f'unseen_curves.{ext}',dpi=185)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(15,4.2),layout='constrained')
for ax,key,title,factor in [(axes[0],'success','Training success (%)',100),(axes[1],'entropy','Policy entropy (token mean)',1)]:
 for name in ['e4L','ecL']:
  rr=[r for r in train if r['model']==name]
  xs=np.array([r['update'] for r in rr]);ys=np.array([r[key]*factor for r in rr]);ax.plot(xs,ys,color=colors[name],alpha=.15,lw=.8)
  for start in [151,176,201,226]:
   sel=(xs>=start)&(xs<start+25);ax.plot(xs[sel][4:],np.convolve(ys[sel],np.ones(5)/5,'valid'),color=colors[name],label=name if start==151 else None,lw=2)
 ax.set(title=title,xlabel='Global RL update');ax.grid(alpha=.2);ax.legend(fontsize=8)
 for x in [175,200,225]:ax.axvline(x,color='#999999',ls=':',lw=.8)
axes[0].set_ylim(30,100)
for key,marker,label in [('before','s--','EC before SFT'),('after','o-','EC after SFT')]:
 axes[2].plot([r['update'] for r in diag],[r[key]/64*100 for r in diag],marker,color='#d55e00',alpha=.55 if key=='before' else 1,label=label)
rr=[r for r in rl if r.get('diagnostic')];axes[2].plot([r['global_step'] for r in rr],[r['diagnostic']['successes']/64*100 for r in rr],'o-',color='#0072b2',label='e4L')
axes[2].set(title='Fixed 64-episode diagnostic',xlabel='Global RL update',ylabel='Success (%)',ylim=(53,85));axes[2].grid(alpha=.2);axes[2].legend(fontsize=8,loc='lower left')
fig.suptitle('Training complete at update 250; diagnostic64 is separate from full development',fontsize=13)
for ext in ['png','pdf']:fig.savefig(OUT/f'training_curves.{ext}',dpi=185)
plt.close(fig)
print(json.dumps({'output':str(OUT),'development':report['development'],'metrics':metricrows,'comparisons':{n:{k:v for k,v in c.items() if k in ['ASR','AUC_exact']} for n,c in comparisons.items()},'gain_contrast':gain,'costs':report['costs'],'eor_started':report['eor']['started'],'final_entropy':report['final_entropy'],'last5_entropy':report['last5_entropy']},indent=2))
