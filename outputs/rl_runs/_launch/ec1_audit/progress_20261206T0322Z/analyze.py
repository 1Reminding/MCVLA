"""CPU-only descriptive snapshot; frozen first 100 RL updates plus four SFTs."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json,sys,csv,hashlib,shutil,statistics as S
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');OUT=Path(__file__).resolve().parent
A=ROOT/'outputs/rl_runs/_launch/ec1_audit';N=100
sys.path.insert(0,str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log,ENTROPY_NOTE
CAT=json.loads((ROOT/'configs/atlas_meta.json').read_text())['category'];FAMS=['craft3x3','craft2x2','mine','kill','smelt']
def j(p):return json.loads(Path(p).read_text())
def jl(p):
 with Path(p).open() as f:
  return [json.loads(l) for l in f if l.strip()]
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def csvout(name,rows):
 if rows:
  with (OUT/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def b(rows):
 return dict(episodes=len(rows),wins=sum(bool(r['won']) for r in rows),sr=S.mean(r['won'] for r in rows) if rows else None,tasks=len({r['task'] for r in rows}),successful_tasks=len({r['task'] for r in rows if r['won']}))
alltrain={};D={};M={};V={};stages=[];families=[];totals={};coverage=[];diag=[];cons=[];pairs={};sf=[];sf_fam=[];per_sft={};checks=[]
for arm in ['ec0','ec1','e4']:
 specs=[('e4',0)] if arm=='e4' else [(f'{arm}s{k}',25*(k-1)) for k in range(1,6)]
 metrics=[];raw=[];val=defaultdict(dict)
 for name,offset in specs:
  p=ROOT/f'outputs/rl_runs/{name}';mm,_=parse_log(p/'train.log',name,offset=offset,arm=arm);metrics+=mm
  for r in jl(p/'episodes.jsonl'):
   if r['split']=='train' and r['round']<N:raw.append(r)
   if r['split']=='val':
    key=(name,r['call']);pair=(r['task'],r['seed']);assert pair not in val[key];val[key][pair]=r
 assert len(raw)==6400 and len({(r['round'],r['env_id']) for r in raw})==6400
 alltrain[arm]=raw;D[arm]=[r for r in raw if not r.get('excluded_from_update')];M[arm]=[m for m in metrics if m['global_step']<=N];V[arm]=val
 assert len(M[arm])==100
 totals[arm]=dict(**b(D[arm]),raw=6400,excluded=6400-len(D[arm]))
 steps=[]
 for m in M[arm]:
  rr=[r for r in D[arm] if r['round']==m['global_step']-1]
  steps.append(dict(update=m['global_step'],**b(rr),entropy=m['entropy_token_mean'],grad_norm=m['grad_norm'],seconds=m['step_seconds']))
 csvout(f'{arm}_updates.csv',steps)
 for k in range(1,5):
  rr=[r for r in D[arm] if 25*(k-1)<=r['round']<25*k];mm=M[arm][25*(k-1):25*k]
  stages.append(dict(arm=arm,stage=k,**b(rr),entropy=S.mean(m['entropy_token_mean'] for m in mm),grad_min=min(m['grad_norm'] for m in mm),grad_max=max(m['grad_norm'] for m in mm),mean_seconds=S.mean(m['step_seconds'] for m in mm)))
  for fam in FAMS:families.append(dict(arm=arm,stage=k,family=fam,**b([r for r in rr if CAT[r['task']]==fam])))
 for t in [25,50,75,94,100]:
  rr=[r for r in D[arm] if r['round']<t];coverage.append(dict(arm=arm,through_update=t,**b(rr)))
 # Compare the exact first weighted pass through the training pool, descriptively.
 totals[arm]['first94']=b([r for r in D[arm] if r['round']<94])
 if arm=='e4':
  for call in range(1,6):
   rr=list(val[('e4',call)].values());assert len(rr)==64
   diag.append(dict(arm=arm,label='initial' if call==1 else f'pre{call-1}',update=25*(call-1),**b(rr)))
  continue
 for k in range(1,5):
  before=val[(f'{arm}s{k}',2)];after=val[(f'{arm}s{k+1}',1)];assert before.keys()==after.keys() and len(before)==64
  if k==1:diag.append(dict(arm=arm,label='initial',update=0,**b(list(val[(f'{arm}s1',1)].values()))))
  for label,rows in [('pre',before),('post',after)]:diag.append(dict(arm=arm,label=f'{label}{k}',update=25*k,**b(list(rows.values()))))
  name=f'{arm}_s{k}';sft=j(ROOT/f'outputs/sft/{name}/sft_report.json');summary=j(ROOT/f'outputs/sft/{name}_data.jsonl.summary.json');per_sft[name]=summary['per_task']
  args=j(ROOT/f'outputs/sft/{name}/rft_args.json')
  sf.append(dict(arm=arm,consolidation=k,samples=sft['samples'],tasks=sft['tasks'],selected_success_episodes=sft['success_episodes'],max_length=sft['max_sequence_length'],truncated=sft['truncated_samples'],loss=sft['metrics']['train_loss'],sft_GPUh=sft['train_gpu_hours'],lr=args['lr'],epochs=args['epochs'],batch=sft['effective_batch_size']))
  for fam in FAMS:
   tt={t:x for t,x in per_sft[name].items() if CAT[t]==fam}
   sf_fam.append(dict(arm=arm,consolidation=k,family=fam,tasks=len(tt),samples=sum(x['selected_rows'] for x in tt.values()),successful_episodes=sum(x['successful_episodes'] for x in tt.values())))
  if arm=='ec1':
   c=j(A/f'ec1_s{k}_data_check.json');assert c['accepted'];checks.append(dict(consolidation=k,**{x:c[x] for x in ['samples','tasks','max_sequence_length','truncated_samples','prompt_token_ids_equal','pixels_equal','action_labels_match_meta','train_test_disjoint']},checked_examples=len(c['checks'])))
  pp=[]
  for key,br in before.items():
   ar=after[key];assert not br.get('eval_invalid') and not ar.get('eval_invalid');assert br['task_config_sha256']==ar['task_config_sha256']
   pp.append(dict(task=key[0],seed=key[1],family=CAT[key[0]],before=int(br['won']),after=int(ar['won']),delta=int(ar['won'])-int(br['won']),config_match=True,state_match=br['initial_state_sha256']==ar['initial_state_sha256'],sft_rows=per_sft[name].get(key[0],{}).get('selected_rows',0)))
  pairs[name]=pp;csvout(f'{name}_pairs.csv',pp)
  for fam in ['ALL',*FAMS]:
   rr=pp if fam=='ALL' else [p for p in pp if p['family']==fam]
   cons.append(dict(arm=arm,consolidation=k,family=fam,pairs=len(rr),before=sum(p['before'] for p in rr),after=sum(p['after'] for p in rr),lost=sum(p['delta']==-1 for p in rr),gained=sum(p['delta']==1 for p in rr),state_mismatch=sum(not p['state_match'] for p in rr)))
for file,rows in [('stages.csv',stages),('training_families.csv',families),('coverage.csv',coverage),('diagnostics.csv',diag),('consolidations.csv',cons),('sft.csv',sf),('sft_families.csv',sf_fam)]:csvout(file,rows)
# Follow the 14 episodes lost at SFT2, rather than inferring recovery from total wins.
lost=[(p['task'],p['seed']) for p in pairs['ec1_s2'] if p['delta']==-1]
follow=[]
for key in lost:
 z=dict(task=key[0],seed=key[1],family=CAT[key[0]])
 for label,k,call in [('pre2',2,2),('post2',3,1),('pre3',3,2),('post3',4,1),('pre4',4,2),('post4',5,1)]:z[label]=int(V['ec1'][(f'ec1s{k}',call)][key]['won'])
 follow.append(z)
csvout('sft2_lost_followup.csv',follow)
# Health points are not interventions that isolate the long-term causal effect of each component.
trajectory={}
for arm in ['ec0','ec1']:
 points={x['label']:x['wins'] for x in diag if x['arm']==arm}
 rl=sum(points[f'pre{k}']-points['initial' if k==1 else f'post{k-1}'] for k in range(1,5))
 sft=sum(points[f'post{k}']-points[f'pre{k}'] for k in range(1,5))
 trajectory[arm]=dict(initial=points['initial'],post4=points['post4'],rl_interval_net=rl,sft_interval_net=sft)
 assert points['post4']==points['initial']+rl+sft
# Exact matching of completed EC1 schedule and group exclusion flags.
schedule={(r['round'],r['env_id']):r for r in j(A/'paired_schedule.json')};exclusions=jl(A/'ec1_infra_groups.jsonl');ex={(r['round'],r['group_id']) for r in exclusions}
assert all((r['task'],r['seed'])==(schedule[(r['round'],r['env_id'])]['task'],schedule[(r['round'],r['env_id'])]['seed']) for r in alltrain['ec1'])
assert all(bool(r.get('excluded_from_update'))==((r['round'],r['group_id']) in ex) for r in alltrain['ec1'])
freeze=j(A/'launch_acceptance.json')['files'];bad=[p for p,h in freeze.items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h];assert not bad
health={p.stem:j(p) for p in sorted((A/'ec_health').glob('*.json'))};events=jl(A/'events.jsonl');cost=[dict(name=e['name'],hours=e['wall_seconds']/3600,GPUh=e['allocated_GPU_hours']) for e in events if e.get('event')=='stage_complete' and e.get('allocated_GPU_hours',0)>0]
now=datetime.now(timezone.utc);status=j(A/'status.json')
report=dict(snapshot_UTC=now.isoformat(),snapshot_PST=now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),through_update=N,status=status,totals=totals,stages=stages,training_families=families,coverage=coverage,diagnostics=diag,consolidations=cons,sft=sf,sft_families=sf_fam,sft2_lost_followup=follow,diagnostic_trajectory=trajectory,health=health,data_checks=checks,frozen_verified=len(freeze),frozen_mismatches=bad,schedule_mismatches=0,exclusions=exclusions,disk_TiB=shutil.disk_usage(ROOT).free/2**40,cost_completed_gpu_stages=cost,entropy_definition=ENTROPY_NOTE)
save(OUT/'comparison.json',report)
print(json.dumps({k:report[k] for k in ['snapshot_PST','through_update','totals','stages','diagnostic_trajectory','disk_TiB']},ensure_ascii=False))
print('LOST14_RECOVERY',{k:sum(p[k] for p in follow) for k in ['pre2','post2','pre3','post3','pre4','post4']})
print('STAGE4_FAMILIES',[r for r in families if r['stage']==4])
print('SFT4_FAMILIES',[r for r in sf_fam if r['consolidation']==4])
print('DIAGNOSTIC_ALL',[r for r in cons if r['family']=='ALL'])
