#!/usr/bin/env python3
"""Reviewed 664-file handoff. Dry-run by default; no generic cleanup glob."""
import argparse, collections, datetime, hashlib, json, os, pathlib, re, stat, sys
R=pathlib.Path.cwd().resolve()
O=R/'outputs/analysis/cleanup_tier1_execution_20261211'
INPUT=R/'outputs/analysis/claude_cleanup_tier1_20261211'
OLD=R/'outputs/analysis/checkpoint_components_20261211'
Q=R/'outputs/rl_runs/_launch/ec_remaining_20261210'
EXPECTED_BYTES=2454332010736
MARKER='CHECKPOINT_RETENTION_STATUS.json'
KEEP=['outputs/rl_runs/e4/ckpt/global_step_150','outputs/rl_runs/e4b/ckpt/global_step_150','outputs/rl_runs/e4L/ckpt/global_step_250']
STEP1=['c0g','c0gb','c2g','c2gb','e4','e4b']+[f'ec{s}s{i}' for s in [0,1] for i in range(1,7)]
EXPECTED={}
def add(rule,run,step,kinds):
 for kind in kinds:
  for rank in range(8):
   rel=f'outputs/rl_runs/{run}/ckpt/global_step_{step}/actor/{kind}_world_size_8_rank_{rank}.pt'
   assert rel not in EXPECTED
   EXPECTED[rel]=rule
for run in STEP1: add('R1_step1_model_optim',run,1,['model','optim'])
for run in ['c0g','c2g','c2gb','e4','e4b']:
 for step in [25,50,75,100,125]: add('R2a_intermediate_optimizer',run,step,['optim'])
for step in [172,175,200,225]: add('R2a_intermediate_optimizer','e4L',step,['optim'])
add('R2a_intermediate_optimizer','c0gb',25,['optim'])
for run in [f'ec{s}s{i}' for s in [0,1] for i in range(1,7)]: add('R2b_EC_segment_final_optimizer',run,25,['optim'])
for run,step in [('c0g',150),('c2g',150),('c2gb',150),('rl5_v1',150),('c0gb',50)]: add('R2c_retired_run_final_optimizer',run,step,['optim'])
ROOTS=sorted({str(pathlib.PurePosixPath(p).parent.parent) for p in EXPECTED})
assert len(EXPECTED)==664 and len(ROOTS)==65

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_at(path,obj):
 tmp=path.with_name(path.name+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)
def write(name,obj): write_at(O/name,obj)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def identity(p):
 s=p.lstat()
 return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'device':s.st_dev,'inode':s.st_ino,'hardlink_count':s.st_nlink}
def capacity():
 s=os.statvfs(R)
 return {'available_bytes':s.f_bavail*s.f_frsize,'free_bytes':s.f_bfree*s.f_frsize,'total_bytes':s.f_blocks*s.f_frsize}
def queue_state():
 s=json.loads((Q/'status.json').read_text()); p=json.loads((Q/'process.json').read_text())
 try: start=(pathlib.Path('/proc')/str(p['pid'])/'stat').read_text().rsplit(')',1)[1].split()[19]
 except FileNotFoundError: start=None
 log=R/'outputs/rl_runs/eor/train.log'; ls=log.stat()
 return {'observed_utc':now(),'phase':s.get('phase'),'controller_pid':p['pid'],'controller_alive_with_same_start':start==str(p['proc_start_ticks']),'eor_log_bytes':ls.st_size,'eor_log_mtime_ns':ls.st_mtime_ns}
def frozen_check():
 files=json.loads((Q/'launch_acceptance.json').read_text())['files']; bad=[]
 for rel,h in files.items():
  try: actual=digest(R/rel)
  except OSError as e: actual=type(e).__name__
  if actual!=h: bad.append(rel)
 return {'checked':len(files),'mismatches':bad}
def complete_check():
 results=[]
 for rel in KEEP:
  p=R/rel; errors=[]
  for kind in ['model','optim','extra_state']:
   want={f'{kind}_world_size_8_rank_{i}.pt' for i in range(8)}
   got={f.name for f in (p/'actor').glob(kind+'_world_size_*.pt') if f.is_file() and f.stat().st_size>0}
   if want!=got: errors.append('incomplete '+kind)
  for f in ['data.pt','actor/config.json','actor/tokenizer.json','actor/preprocessor_config.json']:
   if not (p/f).is_file() or not (p/f).stat().st_size: errors.append('missing '+f)
  if rel.endswith('e4L/ckpt/global_step_250'):
   for f in ['continuation_driver_rng.pt','continuation_checkpoint.json']:
    if not (p/f).is_file(): errors.append('missing '+f)
  results.append({'path':rel,'errors':errors})
 return results

def process_check():
 ignore=set(); pid=os.getpid()
 while pid>0 and pid not in ignore:
  ignore.add(pid)
  try: pid=int((pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[1])
  except (OSError,ValueError): break
 # Absolute physical and logical paths both contain these project-relative roots.
 pattern=re.compile('|'.join(re.escape(p)+r'(?=/|\s|\x00|$)' for p in ROOTS))
 counts=collections.Counter(); hits=[]; denied=[]
 def match(value,pid,kind):
  found=sorted(set(pattern.findall(value)))
  if found: hits.append({'pid':pid,'kind':kind,'candidate_roots':found})
 for proc in pathlib.Path('/proc').iterdir():
  if not proc.name.isdecimal() or int(proc.name) in ignore: continue
  pid=int(proc.name); counts['processes']+=1
  for name in ['cmdline','maps']:
   try: match(proc.joinpath(name).read_bytes().decode('utf8','replace'),pid,name)
   except PermissionError: denied.append({'pid':pid,'kind':name})
   except (FileNotFoundError,ProcessLookupError): pass
  try: match(os.readlink(proc/'cwd'),pid,'cwd')
  except PermissionError: denied.append({'pid':pid,'kind':'cwd'})
  except (FileNotFoundError,ProcessLookupError): pass
  try:
   with os.scandir(proc/'fd') as it:
    for f in it:
     counts['fds']+=1
     try: match(os.readlink(f.path),pid,'fd')
     except PermissionError: denied.append({'pid':pid,'kind':'fd'})
     except (FileNotFoundError,ProcessLookupError): pass
  except PermissionError: denied.append({'pid':pid,'kind':'fd_dir'})
  except (FileNotFoundError,ProcessLookupError): pass
 return {'observed_utc':now(),**counts,'references':hits,'permission_denied':denied,'scope':'visible proc namespace only; point-in-time scan'}

def static_snapshot():
 paths=set(); rows=json.loads((OLD/'checkpoints.json').read_text())
 for row in rows:
  if row['protected_current_queue']: continue
  paths.update(f['path'] for f in row['files'] if f['path'] not in EXPECTED)
 hf=json.loads((R/'outputs/analysis/checkpoint_retention_20261211/models.json').read_text())
 for row in hf:
  if row['path'] in ['outputs/sft/ec_smoke','outputs/sft/ec_smoke2','outputs/rl_runs/esmk1/hf/step_1']: continue
  paths.update(f['path'] for f in row['files'])
 paths.update(str(p.relative_to(R)) for p in (R/'outputs/rl_runs').glob('*/ckpt/latest_checkpointed_iteration.txt') if p.parent.parent.name!='eor' and not p.parent.parent.name.startswith('ecLs'))
 out={}
 for rel in sorted(paths):
  p=R/rel; item=identity(p)
  out[rel]={'identity':item,'sha256':digest(p) if item['bytes']<=2*1024*1024 else None}
 return out

def preflight():
 supplied=(INPUT/'paths.txt').read_text().splitlines()
 assert len(supplied)==len(set(supplied))==664 and set(supplied)==set(EXPECTED), 'Supplied list differs from the exact allowed scope'
 table={}
 for line in (INPUT/'paths_sizes.tsv').read_text().splitlines():
  n,category,rel=line.split('\t'); assert rel not in table
  table[rel]={'bytes':int(n),'supplied_category':category}
 assert set(table)==set(EXPECTED)
 oldrows=json.loads((OLD/'checkpoints.json').read_text()); oldfiles={f['path']:f for row in oldrows for f in row['files']}
 first=json.loads((R/'outputs/analysis/disposable_payload_audit_20261211/candidate_payload_files.json').read_text())
 assert not set(EXPECTED).intersection(x['path'] for x in first), 'Overlap with already deleted first batch'
 protected=(R/'outputs/analysis/checkpoint_retention_20261211/protected_checkpoint_roots.txt').read_text().splitlines()+KEEP
 assert not [(rel,p) for rel in EXPECTED for p in protected if rel==p or rel.startswith(p+'/')], 'Protected checkpoint overlap'
 frozen=json.loads((Q/'launch_acceptance.json').read_text())['files']
 assert not set(EXPECTED).intersection(frozen), 'Frozen payload overlap'
 rows=[]; seen=set(); totals=collections.Counter(); counts=collections.Counter()
 for rel in supplied:
  p=R/rel; assert p.relative_to(R).as_posix()==rel and '..' not in p.relative_to(R).parts
  current=R
  for part in p.relative_to(R).parts:
   current=current/part
   assert not current.is_symlink(), 'Symlink in candidate path '+rel
  assert stat.S_ISREG(p.lstat().st_mode), rel
  item=identity(p); original=oldfiles[rel]
  assert item=={k:original[k] for k in item}, 'File identity differs from prior audit '+rel
  assert item['bytes']==table[rel]['bytes'] and item['hardlink_count']==1
  ino=(item['device'],item['inode']); assert ino not in seen; seen.add(ino)
  row={'path':rel,'rule':EXPECTED[rel],**item,'content_sha256':None}
  rows.append(row); totals[row['rule']]+=row['bytes']; counts[row['rule']]+=1
 assert sum(r['bytes'] for r in rows)==EXPECTED_BYTES
 for rel in ROOTS:
  marker=R/rel/MARKER
  assert not os.path.lexists(marker) and str(marker.relative_to(R)) not in frozen, 'Existing/frozen status marker'
 deps=[]
 # Parse exact checkpoint mentions with a boundary: step_1 must not match step_150.
 dep_pattern=re.compile('|'.join(re.escape(p)+r'(?=/|[\s\x00"\x27]|$)' for p in ROOTS))
 for p in [Q/'plan.json',Q/'status.json',Q/'source_model_metadata.json']+list((R/'outputs/sft').glob('*/rft_args.json')):
  if p.exists() and dep_pattern.search(p.read_text()): deps.append(str(p.relative_to(R)))
 assert not deps, 'Current plan/SFT dependencies '+repr(deps)
 keep=complete_check(); assert not any(x['errors'] for x in keep), 'Required full checkpoint incomplete'
 f=frozen_check(); assert not f['mismatches'], 'Frozen input mismatch'
 q=queue_state(); assert q['controller_alive_with_same_start'], 'Controller changed'
 snapshot=static_snapshot()
 processes=process_check(); assert not processes['references'] and not processes['permission_denied'], 'Process references/incomplete scan'
 report={'utc':now(),'status':'preflight_passed','file_count':len(rows),'logical_bytes':EXPECTED_BYTES,'rules':{k:{'files':counts[k],'bytes':v} for k,v in totals.items()},'affected_checkpoint_roots':len(ROOTS),'source_manifest_sha256':digest(INPUT/'paths.txt'),'source_sizes_sha256':digest(INPUT/'paths_sizes.tsv'),'frozen_check':f,'queue':q,'complete_resume_checkpoints':keep,'process_check':processes,'static_files_preserved_count':len(snapshot),'capacity':capacity(),'protected_conflicts':[],'active_dependencies':[],'first_batch_overlap':[]}
 return rows,report,snapshot

def make_status_markers(rows):
 results=[]
 for rel in ROOTS:
  p=R/rel
  deleted=[r for r in rows if str(pathlib.PurePosixPath(r['path']).parent.parent)==rel]
  model=sorted(str(x.relative_to(R)) for x in (p/'actor').glob('model_world_size_8_rank_*.pt'))
  optim=sorted(str(x.relative_to(R)) for x in (p/'actor').glob('optim_world_size_8_rank_*.pt'))
  expected_model=0 if p.name=='global_step_1' else 8
  assert len(model)==expected_model and not optim, 'Unexpected checkpoint contents '+rel
  status={'utc':now(),'checkpoint':rel,'status':'metadata_only_model_and_optimizer_removed' if not model else 'model_only_optimizer_removed','can_resume_with_existing_FSDP_loader':False,'model_shards_remaining':len(model),'optimizer_shards_remaining':0,'HF_export_possible_from_remaining_model':bool(model),'deleted_file_count':len(deleted),'removed_logical_bytes':sum(x['bytes'] for x in deleted),'receipt':'outputs/analysis/cleanup_tier1_execution_20261211/receipt.json','journal':'outputs/analysis/cleanup_tier1_execution_20261211/deletion_journal.jsonl','note':'Original optimizer state cannot be reconstructed from HF weights. Metadata-only step-1 directories cannot load a model. Trackers and historical logs were deliberately preserved.'}
  write_at(p/MARKER,status); results.append(status)
 write('affected_checkpoint_status.json',results)
 return results

parser=argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true'); args=parser.parse_args()
assert R==pathlib.Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
if args.execute: assert not (O/'deletion_journal.jsonl').exists(), 'Existing journal; review before any rerun'
rows,report,before=preflight()
write('execution_preflight.json' if args.execute else 'preflight.json',report)
write('verified_files.json',rows)
if not args.execute:
 print(json.dumps(report,ensure_ascii=False)); sys.exit(0)
write('static_files_before.json',before)
write('authorization_scope.json',{'utc':now(),'scope':'First tier in user-supplied Claude handoff: exactly 664 files, 18 step-1 model sets and 65 optimizer sets. Second tier excluded.','source_manifest_sha256':report['source_manifest_sha256'],'protected_complete_resume_points':KEEP,'capability_tradeoff':'Removes unique step-1 models and selected original optimizer states; compatible with the current queue plan, not zero loss of every hypothetical research capability.'})
deleted=[]
try:
 with (O/'deletion_journal.jsonl').open('x') as journal:
  assert digest(INPUT/'paths.txt')==report['source_manifest_sha256'] and digest(INPUT/'paths_sizes.tsv')==report['source_sizes_sha256'], 'Manifest changed'
  for row in rows:
   p=R/row['path']; item=identity(p)
   assert item=={k:row[k] for k in item} and not p.is_symlink(), 'Candidate changed during cleanup '+row['path']
   p.unlink()
   event={'utc':now(),'path':row['path'],'rule':row['rule'],'removed_logical_bytes':row['bytes'],'identity_before':item}
   deleted.append(event); journal.write(json.dumps(event,ensure_ascii=False)+'\n'); journal.flush(); os.fsync(journal.fileno())
   if len(deleted)%100==0: print(json.dumps({'deleted_files':len(deleted),'target_files':664}),flush=True)
 remaining=[r['path'] for r in rows if os.path.lexists(R/r['path'])]
 assert not remaining, 'Selected files remain'
 statuses=make_status_markers(rows)
 after=static_snapshot(); changed=[rel for rel,v in before.items() if after.get(rel)!=v]
 frozen=frozen_check(); queue=queue_state(); keep=complete_check()
 problems={'static_files_changed':changed,'remaining_selected_files':remaining,'frozen_mismatches':frozen['mismatches'],'complete_checkpoint_errors':[x for x in keep if x['errors']],'controller_changed':not queue['controller_alive_with_same_start']}
 receipt={'status':'complete' if not any(problems.values()) else 'removed_with_postcheck_issue','utc':now(),'removed_file_count':len(deleted),'removed_logical_bytes':sum(r['removed_logical_bytes'] for r in deleted),'other_files_deleted':0,'affected_checkpoint_roots':len(statuses),'metadata_only_checkpoints':sum(not x['model_shards_remaining'] for x in statuses),'model_only_checkpoints':sum(bool(x['model_shards_remaining']) for x in statuses),'per_directory_marker':MARKER,'static_files_preserved_count':len(before),'complete_resume_checkpoints':keep,'research_HF_models_retained':47,'frozen_check_after':frozen,'queue_after':queue,'postcheck':problems,'capacity_before':report['capacity'],'capacity_after':capacity(),'space_note':'Removed logical bytes are exact. Shared filesystem free-space delta also reflects concurrent writes and storage semantics.','payload_verification':'File identity and metadata only; no full tensor hashes or GPU load.'}
 write('receipt.json',receipt)
 print(json.dumps(receipt,ensure_ascii=False),flush=True)
except BaseException as e:
 write('partial_failure.json',{'utc':now(),'removed_file_count':len(deleted),'removed_logical_bytes':sum(x['removed_logical_bytes'] for x in deleted),'error_type':type(e).__name__,'error':str(e),'note':'Stop; inspect journal before any retry. No automatic widening of scope.'})
 raise
