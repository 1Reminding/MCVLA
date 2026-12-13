from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json,csv,sys,shutil,hashlib,statistics
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');A=ROOT/'outputs/rl_runs/_launch/ec_remaining_20261210';BASE=ROOT/'outputs/eval/ec_phase2_all'
NOW=datetime.now(timezone.utc);OUT=ROOT/'outputs/analysis'/('ecL_eor_progress_'+NOW.strftime('%Y%m%dT%H%M%SZ'));OUT.mkdir()
sys.path[:0]=[str(ROOT/'scripts/eval'),str(ROOT/'scripts/rl')]
import ec_all as ec
import analyze_ec_all as aa
from ec_training_diagnostics import parse_log
manifest={}
def js(p):
 p=Path(p);b=p.read_bytes();manifest[str(p)]=hashlib.sha256(b).hexdigest();return json.loads(b)
def jl(p):
 p=Path(p);b=p.read_bytes();manifest[str(p)]=hashlib.sha256(b).hexdigest();return [json.loads(l) for l in b.splitlines(keepends=True) if l.endswith(b'\n')]
def save(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvwrite(name,rows):
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dev=js(A/'ecL/paper_metrics.json');allreport=js(BASE/'extensions/ecL/analysis.json');receipt=js(A/'ecL_complete.json');state=js(A/'status.json')
# Reuse the established All reader: validate completion hashes, exact trials and requested configurations.
aa.MODELS={n:None for n in allreport['models']};plan=js(ec.AUDIT/'plan.json');raw=aa.read_models(BASE,plan);data,mask=aa.common_cohort(raw)
assert mask==allreport['exclusions'] and len(data['ecL'])==2393
assert len(raw['ecL'])==2394 and sum(r['status']=='invalid' for r in raw['ecL'].values())==0
GROUPS=['collection','gui','combat']
for n in data:
 for g in GROUPS:
  measured=aa.stats([r for r in data[n].values() if r['report_group']==g]);stored=allreport['models'][n]['all']['groups'][g]
  for key in ['ASR','normalized_AUC_0_600']:assert np.isclose(measured[key],stored[key]),(n,g,key)
def record_rates(name):
 by=defaultdict(list)
 for r in data[name].values():by[r['record_id']].append(r)
 return {rid:dict(task=rr[0]['task'],group=rr[0]['report_group'],score=float(np.mean([r['success'] for r in rr]))) for rid,rr in by.items()}
def macro_comparison(base,method):
 a,b=record_rates(base),record_rates(method);rng=np.random.default_rng(0);groups={};boots=[]
 for g in GROUPS:
  by=defaultdict(list)
  for rid in sorted(a):
   assert a[rid]['task']==b[rid]['task']
   if a[rid]['group']==g:by[a[rid]['task']].append(b[rid]['score']-a[rid]['score'])
  names=sorted(by);sums=np.array([sum(by[n]) for n in names]);counts=np.array([len(by[n]) for n in names]);idx=rng.integers(0,len(names),size=(10000,len(names)))
  bootstrap=sums[idx].sum(1)/counts[idx].sum(1);boots.append(bootstrap)
  groups[g]=dict(delta_pp=float(sums.sum()/counts.sum())*100,ci95_pp=(100*np.percentile(bootstrap,[2.5,97.5])).tolist())
 value=100*(allreport['models'][method]['all']['macro_ASR']-allreport['models'][base]['all']['macro_ASR'])
 assert np.isclose(value,np.mean([v['delta_pp'] for v in groups.values()]))
 return dict(base=base,method=method,delta_pp=value,ci95_pp=(100*np.percentile(np.mean(boots,axis=0),[2.5,97.5])).tolist(),groups=groups)
comparisons={ref:macro_comparison(ref,'ecL') for ref in ['ec0','ec1','e4']}
save('All_macro_comparisons.json',comparisons)
metrics=[]
for n in ['e4','e4b','e4L','ec0','ec1','ecL']:
 m=dev['models'][n]
 metrics.append(dict(model=n,RL_updates=250 if n in ['ecL','e4L'] else 150,development_unseen_pct=100*m['unseen']['benchmark_weighted']['ASR'],development_trained_pct=100*m['trained']['benchmark_weighted']['ASR'],unseen_AUC_x100=100*m['unseen']['benchmark_weighted']['AUC_exact'],trained_AUC_x100=100*m['trained']['benchmark_weighted']['AUC_exact'],All_macro_pct=100*allreport['models'][n]['all']['macro_ASR'] if n in allreport['models'] else None))
csvwrite('completed_metrics.csv',metrics)
# eor runtime and all-rank reset evidence.
eoru=jl(A/'eor_updates.jsonl');cutoff=eoru[-1]['global_step'];assert [r['global_step'] for r in eoru]==list(range(1,cutoff+1))
expected=[b for b in [25,50,75,100,125] if cutoff>b];reset_count=0
for b in expected:
 for rank in range(8):
  r=js(A/f'eor_resets/after{b}_rank{rank}.json');assert r['rank']==rank and r['after_update']==b and r['before_update']==b+1
  assert r['state_entries_before']>0 and r['state_entries_after']==0
  assert r['weights_unchanged'] and r['parameter_groups_unchanged'] and r['rng_unchanged'];reset_count+=1
for rank in range(8):
 r=js(A/f'eor_actor/rank{rank}.json');assert r['completed_updates']>=cutoff and r['reset_after_updates'][:len(expected)]==expected
run=js(A/'eor_runtime_acceptance.json');cfg=js(A/'eor_effective_config.json');assert run['first_global_update']==1 and run['first_round']==0 and run['train_sequence']==0 and run['updates']==150 and run['GPUs']==8
assert cfg['actor_rollout_ref']['actor']['optim']['lr']==2e-6 and cfg['actor_rollout_ref']['actor']['entropy_coeff']==.001 and 'seed' not in cfg['actor_rollout_ref']['rollout']
base,_=parse_log(ROOT/'outputs/rl_runs/e4/train.log','e4',expected_steps=150,allow_partial=False)
tr=[]
for r in base:
 if r['global_step']<=cutoff:tr.append(dict(model='e4',update=r['global_step'],success=r['train_success_rate'],entropy=r['entropy_token_mean'],grad_norm=r['grad_norm']))
for r in eoru:tr.append(dict(model='eor',update=r['global_step'],success=r['metrics']['episode/success_rate'],entropy=r['metrics']['actor/entropy_loss'],grad_norm=r['metrics']['actor/grad_norm']))
csvwrite('eor_training_curves.csv',tr)
# Training comparison uses only the common complete-group cohort on both arms.
excluded=set()
for p in [A/'eor_infra_groups.jsonl',ROOT/'outputs/rl_runs/_launch/e4_continuation_20261209r3/original_e4_infra_groups.jsonl']:
 for r in jl(p):excluded.add((r['train_seq'],r['round'],r['group_id']))
train={};diag=[]
for n in ['eor','e4']:
 by={};v=defaultdict(list)
 for r in jl(ROOT/f'outputs/rl_runs/{n}/episodes.jsonl'):
  if r['split']=='train' and r['round']<cutoff:
   key=(r['round'],r['env_id']);assert key not in by;by[key]=r
  elif r['split']=='val' and r['call']<=1+cutoff//25:v[r['call']].append(r)
 train[n]=by
 for call,rr in sorted(v.items()):
  assert len(rr)==64 and not any(r.get('eval_invalid') for r in rr)
  diag.append(dict(model=n,update=(call-1)*25,success=sum(r['won'] for r in rr)/64,wins=int(sum(r['won'] for r in rr)),total=64))
assert set(train['eor'])==set(train['e4'])
paired=[]
for key,e in train['eor'].items():
 r=train['e4'][key]
 assert all(e[k]==r[k] for k in ['task','seed','task_config_sha256','train_seq','round','group_id'])
 if (e['train_seq'],e['round'],e['group_id']) in excluded:continue
 paired.append(dict(update=e['round']+1,eor_win=int(e['won']),e4_win=int(r['won'])))
segments=[]
for lo in range(1,cutoff+1,25):
 hi=min(lo+24,cutoff);rows=[r for r in paired if lo<=r['update']<=hi];er=[r for r in eoru if lo<=r['global_step']<=hi];br=[r for r in base if lo<=r['global_step']<=hi]
 segments.append(dict(first=lo,last=hi,paired_episodes=len(rows),eor_success_pct=100*statistics.mean(r['eor_win'] for r in rows),e4_success_pct=100*statistics.mean(r['e4_win'] for r in rows),eor_entropy=statistics.mean(r['metrics']['actor/entropy_loss'] for r in er),e4_entropy=statistics.mean(r['entropy_token_mean'] for r in br)))
csvwrite('eor_diagnostic64.csv',diag);csvwrite('eor_paired_training_segments.csv',segments)
health={p.name:js(p) for p in (A/'eor_health').glob('*.json')}
summary=dict(client_time=NOW.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),phase=state['phase'],ecL_complete=receipt,completed_metrics=metrics,All_macro_comparisons=comparisons,All_exclusions=mask,
 All_bootstrap='10000 paired task-name clusters, preserve duplicated official-record weights; stratified by collection/GUI/combat, seed 0',
 dev_comparisons={ref:js(A/f'ecL/ecL_vs_{ref}.json')['ecL'] for ref in ['ec0','e4L']},gain_contrast=js(A/'ecL/gain_contrast.json'),
 eor=dict(completed_updates=cutoff,target_updates=150,scheduled_training_slots=cutoff*64,retained_training_slots=sum(r['retained_training_slots'] for r in eoru),diagnostic_slots=sum(r['diagnostic_slots'] for r in eoru),last_update=eoru[-1],verified_resets_after=expected,reset_receipts_verified=reset_count,all_8_actor_counters_verified=True,segments=segments,diagnostic64=diag,health=health,infra_groups=jl(A/'eor_infra_groups.jsonl'),runtime=run),
 no_stop_marker=not (A/'STOP_REQUESTED.json').exists(),controller_alive=Path('/proc/2434715').exists(),eor_development_started=any((ROOT/'outputs/rl_runs').glob('eval_r2_grow_s0_atlas_eor_c*/episodes.jsonl')))
save('snapshot.json',summary);save('source_hashes.json',manifest);shutil.copyfile(__file__,OUT/'make_snapshot.py')
# Separate full development, official All and in-progress training curves.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white'})
colors={'ec0':'#009e73','ec1':'#9467bd','ecL':'#d55e00','e4L':'#0072b2','e4':'#0072b2','eor':'#d55e00'}
fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
for ax,split,title in [(axes[0,0],'unseen','A. Development: unseen tasks'),(axes[0,1],'trained','B. Development: trained tasks')]:
 for name in ['e4L','ec0','ec1','ecL']:
  d=dev['models'][name][split]['benchmark_weighted']['success_by_budget'];ax.plot([int(k) for k in d],[100*v for v in d.values()],'o-',color=colors[name],label=name,lw=1.8,ms=3)
 ax.set(title=title,xlabel='Environment-step budget',ylabel='Benchmark-weighted success (%)',ylim=(20,85));ax.grid(alpha=.2);ax.legend(fontsize=8)
ax=axes[1,0]
for name in ['e4','ec0','ec1','ecL']:
 groups=allreport['models'][name]['all']['groups'];bs=['100','200','300','400','600'];ys=[100*np.mean([groups[g]['success_by_budget'][b] for g in GROUPS]) for b in bs]
 ax.plot(list(map(int,bs)),ys,'o-',color=colors[name],label=name,lw=1.8,ms=3)
ax.set(title='C. Official All: three-group macro average',xlabel='Environment-step budget',ylabel='Macro success (%)',ylim=(20,80));ax.grid(alpha=.2);ax.legend(fontsize=8)
ax=axes[1,1];xs=np.arange(3);width=.24
for i,name in enumerate(['ec0','ecL','ec1']):
 y=[100*allreport['models'][name]['all']['groups'][g]['ASR'] for g in GROUPS];bars=ax.bar(xs+(i-1)*width,y,width,color=colors[name],label=name)
 ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
ax.set(title='D. Official All: category success rates',xticks=xs,xticklabels=['Collection','GUI','Combat'],ylabel='Success (%)',ylim=(0,98));ax.legend(fontsize=8,loc='upper left',ncol=3);ax.grid(axis='y',alpha=.15)
fig.suptitle('ecL training and all planned evaluations complete | '+NOW.astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M PST'),fontsize=13)
for ext in ['png','pdf']:fig.savefig(OUT/f'completed_results.{ext}',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(14,4.1),layout='constrained')
for ax,key,title,factor in [(axes[0],'success','Training success (5-update mean)',100),(axes[1],'entropy','Policy entropy (5-update mean)',1)]:
 for n in ['e4','eor']:
  rows=[r for r in tr if r['model']==n];xx=np.array([r['update'] for r in rows]);yy=np.array([r[key]*factor for r in rows]);ax.plot(xx,yy,color=colors[n],alpha=.17,lw=.8)
  for lo in range(1,cutoff+1,25):
   sel=(xx>=lo)&(xx<lo+25)
   if sel.sum()>=5:ax.plot(xx[sel][4:],np.convolve(yy[sel],np.ones(5)/5,'valid'),color=colors[n],lw=2,label=n if lo==1 else None)
 ax.set(title=title,xlabel='RL update');ax.grid(alpha=.2);ax.legend(fontsize=8)
 for b in expected:ax.axvline(b+.5,color='#888888',ls=':',lw=.8)
for n in ['e4','eor']:
 rows=[r for r in diag if r['model']==n];axes[2].plot([r['update'] for r in rows],[r['success']*100 for r in rows],'o-',label=n,color=colors[n]);
 for r in rows:axes[2].annotate(str(r['wins'])+'/64',(r['update'],r['success']*100),xytext=(0,7 if n=='eor' else -14),textcoords='offset points',ha='center',fontsize=8,color=colors[n])
axes[2].set(title='Fixed 64-episode diagnostic',xlabel='RL update',ylabel='Success (%)',ylim=(42,72));axes[2].grid(alpha=.2);axes[2].legend(fontsize=8,loc='upper left')
fig.suptitle(f'eor at update {cutoff}/150: optimizer-only reset ablation, no SFT; development evaluation pending',fontsize=12)
for ext in ['png','pdf']:fig.savefig(OUT/f'eor_training.{ext}',dpi=180)
plt.close(fig)
print(json.dumps({'output':str(OUT),'All_comparisons':{n:{k:v for k,v in r.items() if k!='groups'} for n,r in comparisons.items()},'eor_steps':cutoff,'eor_reset_receipts':reset_count,'eor_segments':segments,'eor_diagnostics':diag},indent=2))
