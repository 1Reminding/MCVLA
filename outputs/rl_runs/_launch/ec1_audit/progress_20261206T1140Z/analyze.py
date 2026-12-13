"""Full 150-update training snapshot. Does not invent pending final evaluation."""
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from collections import defaultdict,Counter
import json,csv,sys,statistics as S,hashlib,shutil
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');OUT=Path(__file__).resolve().parent;AUDIT=ROOT/'outputs/rl_runs/_launch/ec1_audit'
sys.path.insert(0,str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log,ENTROPY_NOTE
META=json.loads((ROOT/'configs/atlas_meta.json').read_text());CAT=META['category'];FAMS=['craft3x3','craft2x2','mine','kill','smelt']
def read(p):return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open() as f:return [json.loads(l) for l in f if l.strip()]
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def csvout(name,rr):
 if rr:
  with (OUT/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def counts(rr):return dict(episodes=len(rr),wins=sum(bool(r['won']) for r in rr),rate=S.mean(r['won'] for r in rr) if rr else None,tasks=len({r['task'] for r in rr}),successful_tasks=len({r['task'] for r in rr if r['won']}))
D={};V={};M={};raws={};totals={};stages=[];family=[];diag=[];diagfamilies=[];sft=[];sftfamilies=[];health={};pairs={}
for arm in ['ec0','ec1','e4']:
 mm=[];rr=[];vv=defaultdict(dict)
 specs=[('e4',0)] if arm=='e4' else [(f'{arm}s{k}',(k-1)*25) for k in range(1,7)]
 for name,offset in specs:
  p=ROOT/f'outputs/rl_runs/{name}';m,_=parse_log(p/'train.log',name,offset=offset,arm=arm);mm+=m
  for r in rows(p/'episodes.jsonl'):
   if r['split']=='train':rr.append(r)
   else:
    key=(name,r['call']);slot=(r['task'],r['seed']);assert slot not in vv[key];vv[key][slot]=r
 if arm!='e4':
  p=ROOT/f'outputs/rl_runs/{arm}v6/episodes.jsonl'
  if p.exists():
   final=rows(p)
   if len(final)==64:vv[(f'{arm}v6',1)]={(r['task'],r['seed']):r for r in final}
 assert len(mm)==150 and len(rr)==9600 and len({(r['round'],r['env_id']) for r in rr})==9600
 raws[arm]=rr;D[arm]=[r for r in rr if not r.get('excluded_from_update')];M[arm]=mm;V[arm]=vv;totals[arm]=dict(**counts(D[arm]),raw_episodes=len(rr),excluded_episodes=len(rr)-len(D[arm]))
 update=[]
 for m in mm:
  r=[r for r in D[arm] if r['round']==m['global_step']-1];update.append(dict(update=m['global_step'],**counts(r),entropy=m['entropy_token_mean'],grad_norm=m['grad_norm'],step_seconds=m['step_seconds']))
 csvout(f'{arm}_updates.csv',update)
 for k in range(1,7):
  r=[r for r in D[arm] if (k-1)*25<=r['round']<k*25];m=mm[(k-1)*25:k*25]
  stages.append(dict(arm=arm,stage=k,**counts(r),entropy=S.mean(x['entropy_token_mean'] for x in m),grad_min=min(x['grad_norm'] for x in m),grad_max=max(x['grad_norm'] for x in m),mean_step_seconds=S.mean(x['step_seconds'] for x in m)))
  for fam in FAMS:family.append(dict(arm=arm,stage=k,family=fam,**counts([x for x in r if CAT[x['task']]==fam])))
 dp=[]
 if arm=='e4':dp=[('initial' if call==1 else f'pre{call-1}',(call-1)*25,('e4',call)) for call in range(1,8)]
 else:
  dp=[('initial',0,(f'{arm}s1',1))]
  for k in range(1,7):
   dp.append((f'pre{k}',k*25,(f'{arm}s{k}',2)))
   dp.append((f'post{k}',k*25,(f'{arm}s{k+1}',1) if k<6 else (f'{arm}v6',1)))
 for label,step,key in dp:
  if key not in vv:continue
  r=list(vv[key].values());assert len(r)==64
  diag.append(dict(arm=arm,point=label,update=step,**counts(r)))
  for fam in FAMS:diagfamilies.append(dict(arm=arm,point=label,family=fam,**counts([x for x in r if CAT[x['task']]==fam])))
 if arm=='e4':continue
 for k in range(1,7):
  name=f'{arm}_s{k}';summ=read(ROOT/f'outputs/sft/{name}_data.jsonl.summary.json');p=ROOT/f'outputs/sft/{name}/sft_report.json';sr=read(p) if p.exists() else None
  checks=read(AUDIT/f'ec1_s{k}_data_check.json') if arm=='ec1' else None
  if checks:assert checks['accepted'] and checks['truncated_samples']==0
  sft.append(dict(arm=arm,consolidation=k,finished=sr is not None,samples=summ['samples'],tasks=summ['tasks'],selected_success_episodes=summ['stats']['selected_success_episodes'],loss=sr['metrics']['train_loss'] if sr else None,max_length=sr['max_sequence_length'] if sr else checks['max_sequence_length'],truncated=sr['truncated_samples'] if sr else checks['truncated_samples']))
  for fam in FAMS:
   pp={t:x for t,x in summ['per_task'].items() if CAT[t]==fam};sftfamilies.append(dict(arm=arm,consolidation=k,family=fam,tasks=len(pp),samples=sum(x['selected_rows'] for x in pp.values())))
  before=vv[(f'{arm}s{k}',2)];afterkey=(f'{arm}s{k+1}',1) if k<6 else (f'{arm}v6',1)
  if afterkey not in vv:continue
  after=vv[afterkey];assert before.keys()==after.keys()
  p=[]
  for key,x in before.items():
   y=after[key];assert x['task_config_sha256']==y['task_config_sha256'] and not x.get('eval_invalid') and not y.get('eval_invalid')
   p.append(dict(task=key[0],seed=key[1],family=CAT[key[0]],before=int(x['won']),after=int(y['won']),delta=int(y['won'])-int(x['won']),state_match=x['initial_state_sha256']==y['initial_state_sha256']))
  pairs[name]=p;csvout(f'{name}_diagnostic_pairs.csv',p)
for name,data in [('stages.csv',stages),('training_families.csv',family),('diagnostics.csv',diag),('diagnostic_families.csv',diagfamilies),('sft.csv',sft),('sft_families.csv',sftfamilies)]:csvout(name,data)
# Symmetric descriptive composition decomposition. Within-family terms still mix different tasks.
decomp=[]
for segment in [5,6,'last50']:
 lo=100 if segment in (5,'last50') else 125;hi=125 if segment==5 else 150
 rr={a:[r for r in D[a] if lo<=r['round']<hi] for a in ['ec0','ec1']};composition=within=0;part=[]
 for fam in FAMS:
  cc={a:counts([r for r in rr[a] if CAT[r['task']]==fam]) for a in rr}
  if any(cc[a]['episodes']==0 for a in rr):raise ValueError('empty family for decomposition')
  w0=cc['ec0']['episodes']/len(rr['ec0']);w1=cc['ec1']['episodes']/len(rr['ec1']);p0=cc['ec0']['rate'];p1=cc['ec1']['rate'];c=(w1-w0)*(p0+p1)/2;z=(p1-p0)*(w0+w1)/2;composition+=c;within+=z
  part.append(dict(family=fam,ec0_episodes=cc['ec0']['episodes'],ec1_episodes=cc['ec1']['episodes'],ec0_rate=p0,ec1_rate=p1,composition_pp=100*c,within_family_pp=100*z))
 total=counts(rr['ec1'])['rate']-counts(rr['ec0'])['rate'];assert abs(total-composition-within)<1e-10
 decomp.append(dict(segment=segment,total_pp=100*total,composition_pp=100*composition,within_family_pp=100*within,components=part))
# Diagnostic before final SFT, comparing exactly the same task/reset keys.
x=V['ec0'][('ec0s6',2)];y=V['ec1'][('ec1s6',2)];assert x.keys()==y.keys()
final_pre=dict(ec0_wins=sum(int(r['won']) for r in x.values()),ec1_wins=sum(int(r['won']) for r in y.values()),ec0_only=sum(bool(x[k]['won']) and not y[k]['won'] for k in x),ec1_only=sum(not x[k]['won'] and bool(y[k]['won']) for k in x),config_mismatches=sum(x[k]['task_config_sha256']!=y[k]['task_config_sha256'] for k in x),state_mismatches=sum(x[k]['initial_state_sha256']!=y[k]['initial_state_sha256'] for k in x))
assert final_pre['config_mismatches']==0
schedule={(r['round'],r['env_id']):r for r in read(AUDIT/'paired_schedule.json')};ex=rows(AUDIT/'ec1_infra_groups.jsonl');exclude={(r['round'],r['group_id']) for r in ex}
assert all((r['task'],r['seed'])==(schedule[(r['round'],r['env_id'])]['task'],schedule[(r['round'],r['env_id'])]['seed']) for r in raws['ec1'])
assert all(bool(r.get('excluded_from_update'))==((r['round'],r['group_id']) in exclude) for r in raws['ec1'])
freeze=read(AUDIT/'launch_acceptance.json')['files'];bad=[p for p,h in freeze.items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h];assert not bad
health={p.stem:read(p) for p in sorted((AUDIT/'ec_health').glob('*.json'))}
now=datetime.now(timezone.utc);events=rows(AUDIT/'events.jsonl');cost=[dict(name=e['name'],GPUh=e['allocated_GPU_hours'],wall_seconds=e['wall_seconds']) for e in events if e.get('event')=='stage_complete' and e.get('allocated_GPU_hours',0)>0]
R=dict(snapshot_PST=now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),snapshot_UTC=now.isoformat(),through_update=150,status=read(AUDIT/'status.json'),totals=totals,stages=stages,training_families=family,diagnostics=diag,diagnostic_families=diagfamilies,sft=sft,sft_families=sftfamilies,late_seed_difference_decomposition=decomp,pre_final_diagnostic_between_seeds=final_pre,health=health,exclusions=ex,frozen_files_verified=len(freeze),schedule_mismatches=0,cost_completed_GPU_stages=cost,disk_TiB=shutil.disk_usage(ROOT).free/2**40,entropy_note=ENTROPY_NOTE,formal_ec1_evaluation_available=(AUDIT/'continuation_gate.json').exists())
save('comparison.json',R)
print(json.dumps(dict(snapshot=R['snapshot_PST'],totals=totals,last_two_stages=[r for r in stages if r['stage']>=5],late_decomposition=decomp,pre_final_diagnostic=final_pre,ec1_sft=sft[-6:],disk_TiB=R['disk_TiB']),ensure_ascii=False))
