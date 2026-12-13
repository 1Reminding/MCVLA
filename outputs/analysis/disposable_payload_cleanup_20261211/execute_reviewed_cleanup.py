#!/usr/bin/env python3
"""Execute only the 76 payload removals explicitly approved in this conversation."""
import argparse, collections, datetime, hashlib, json, os, pathlib, re, stat, sys
R = pathlib.Path.cwd().resolve()
A = R/'outputs/analysis/disposable_payload_audit_20261211'
O = R/'outputs/analysis/disposable_payload_cleanup_20261211'
Q = R/'outputs/rl_runs/_launch/ec_remaining_20261210'
EXPECTED_BYTES = 248755810152
FSDP = [
 'outputs/rl_runs/_attempts/ec_phase1/20261202T113445Z/e4/ckpt/global_step_1',
 'outputs/rl_runs/_attempts/ec_phase1/20261202T130742Z/e4/ckpt/global_step_1',
 'outputs/rl_runs/esmk1/ckpt/global_step_1',
 'outputs/rl_runs/esmk2/ckpt/global_step_1',
]
HF = ['outputs/rl_runs/esmk1/hf/step_1','outputs/sft/ec_smoke','outputs/sft/ec_smoke2']
ROOTS = FSDP + HF

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(name, obj):
 p=O/name
 tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
 tmp.replace(p)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
 return h.hexdigest()
def under(p,r): return p==r or p.startswith(r+'/')
def file_identity(p):
 s=p.lstat()
 return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'device':s.st_dev,'inode':s.st_ino,'hardlink_count':s.st_nlink}
def capacity():
 s=os.statvfs(R)
 return {'available_bytes':s.f_bavail*s.f_frsize,'free_bytes':s.f_bfree*s.f_frsize,'total_bytes':s.f_blocks*s.f_frsize}
def queue_state():
 s=json.loads((Q/'status.json').read_text()); p=json.loads((Q/'process.json').read_text())
 pid=p['pid']; proc=pathlib.Path('/proc')/str(pid)
 try: start=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]
 except FileNotFoundError: start=None
 return {'phase':s.get('phase'),'controller_pid':pid,'controller_alive_with_same_start':start==str(p.get('proc_start_ticks')),'observed_utc':now()}
def frozen_check():
 files=json.loads((Q/'launch_acceptance.json').read_text())['files']; bad=[]
 for rel,expected in files.items():
  p=R/rel
  try: actual=digest(p)
  except OSError as e: actual=type(e).__name__
  if actual!=expected: bad.append(rel)
 return {'checked':len(files),'mismatches':bad}
def process_check():
 ignore=set(); pid=os.getpid()
 while pid>0 and pid not in ignore:
  ignore.add(pid)
  try: pid=int((pathlib.Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[1])
  except (OSError,ValueError): break
 needles={r for r in ROOTS}
 for prefix in [str(R),'/mnt/liyang/xingqinghua/MCVLA']:
  needles.update(prefix+'/'+r for r in ROOTS)
 counts=collections.Counter(); hits=[]; denied=[]
 def match(value,pid,kind):
  found=sorted({n for n in needles if n in value})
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
 return {'observed_utc':now(),**counts,'references':hits,'permission_denied':denied,'scope':'visible proc namespace, point-in-time snapshot'}
def metadata_snapshot(selected):
 out={}
 for root in ROOTS:
  for p in (R/root).rglob('*'):
   rel=str(p.relative_to(R))
   if p.is_file() and rel not in selected:
    out[rel]={'identity':file_identity(p),'sha256':digest(p) if p.stat().st_size<32*1024*1024 else None}
 return out

def preflight():
 rows=json.loads((A/'candidate_payload_files.json').read_text())
 expected={f'{r}/actor/{kind}_world_size_8_rank_{i}.pt' for r in FSDP for kind in ['model','optim'] for i in range(8)}
 for root in HF:
  ix=json.loads((R/root/'model.safetensors.index.json').read_text())
  shards=set(ix['weight_map'].values())
  assert len(shards)==4 and all(re.fullmatch(r'model-\d{5}-of-\d{5}\.safetensors',x) for x in shards)
  expected.update(root+'/'+x for x in shards)
 selected={x['path'] for x in rows}
 assert len(rows)==len(selected)==76 and selected==expected, 'Manifest outside approved scope'
 assert sum(x['bytes'] for x in rows)==EXPECTED_BYTES
 protected=(R/'outputs/analysis/checkpoint_retention_20261211/protected_checkpoint_roots.txt').read_text().splitlines()
 assert not [(p,r) for p in selected for r in protected if under(p,r) or under(r,p)], 'Protected overlap'
 frozen=json.loads((Q/'launch_acceptance.json').read_text())['files']
 assert not selected.intersection(frozen), 'Frozen input overlap'
 seen=set()
 for row in rows:
  rel=row['path']; p=R/rel
  assert p.relative_to(R).as_posix()==rel and '..' not in p.relative_to(R).parts
  current=R
  for part in p.relative_to(R).parts:
   current=current/part
   assert not current.is_symlink(), 'Symlink in candidate path: '+rel
  assert stat.S_ISREG(p.lstat().st_mode), rel
  identity=file_identity(p)
  assert identity=={k:row[k] for k in identity}, 'Candidate changed: '+rel
  assert identity['hardlink_count']==1
  inode=(identity['device'],identity['inode']); assert inode not in seen; seen.add(inode)
 deps=[]
 for p in (R/'outputs/sft').glob('*/rft_args.json'):
  if str(p.parent.relative_to(R)) in HF: continue
  contents=p.read_text()
  if any(r in contents for r in ROOTS): deps.append(str(p.relative_to(R)))
 assert not deps, 'New SFT dependencies: '+repr(deps)
 for name in ['plan.json','status.json','source_model_metadata.json']:
  p=Q/name
  if p.exists(): assert not any(r in p.read_text() for r in ROOTS), 'Current queue dependency'
 f=frozen_check(); assert not f['mismatches'], 'Frozen inputs changed'
 q=queue_state(); assert q['controller_alive_with_same_start'], 'Controller changed; review before cleanup'
 processes=process_check()
 assert not processes['references'] and not processes['permission_denied'], 'Candidate process references or incomplete scan'
 snapshot=metadata_snapshot(selected)
 report={'utc':now(),'files':len(rows),'logical_bytes':EXPECTED_BYTES,'manifest_sha256':digest(A/'candidate_payload_files.json'),'frozen_check':f,'queue':q,'process_check':processes,'protected_conflicts':[],'capacity':capacity(),'preserved_metadata_count':len(snapshot),'status':'preflight_passed'}
 return rows,report,snapshot

parser=argparse.ArgumentParser(); parser.add_argument('--execute',action='store_true'); args=parser.parse_args()
assert R.name=='MCVLA'
if args.execute: assert not (O/'deletion_journal.jsonl').exists(), 'Journal already exists: review before rerun'
rows,check,metadata=preflight()
write('execution_preflight.json' if args.execute else 'preflight.json',check)
if not args.execute:
 print(json.dumps(check,ensure_ascii=False)); sys.exit(0)
write('preserved_metadata_before.json',metadata)
write('authorization.json',{'utc':now(),'user_instruction':'先删掉这些别的先不删，然后再看一下还能删什么','scope':'Exactly 76 payload files from disposable_payload_audit_20261211; no other removals','approved_logical_bytes':EXPECTED_BYTES})
deleted=[]
try:
 with (O/'deletion_journal.jsonl').open('x') as journal:
  for row in rows:
   p=R/row['path']; identity=file_identity(p)
   assert identity=={k:row[k] for k in identity} and not p.is_symlink(), 'File changed during cleanup'
   p.unlink()
   event={'utc':now(),'path':row['path'],'removed_logical_bytes':row['bytes'],'identity_before':identity}
   deleted.append(event); journal.write(json.dumps(event,ensure_ascii=False)+'\n'); journal.flush(); os.fsync(journal.fileno())
  remaining=[x['path'] for x in rows if os.path.lexists(R/x['path'])]
  metadata_after=metadata_snapshot({x['path'] for x in rows})
  preserved_changed=[p for p,v in metadata.items() if metadata_after.get(p)!=v]
  after_frozen=frozen_check(); after_queue=queue_state()
  receipt={'status':'complete','utc':now(),'removed_file_count':len(deleted),'removed_logical_bytes':sum(x['removed_logical_bytes'] for x in deleted),'remaining_selected_files':remaining,'preserved_metadata_changed':preserved_changed,'preserved_metadata_count':len(metadata),'frozen_check_after':after_frozen,'queue_after':after_queue,'capacity_before':check['capacity'],'capacity_after':capacity(),'physical_space_note':'Shared filesystem free-space changes include concurrent activity; removed logical bytes are exact, physical reclaimed space is not directly attributable.','model_roots_now_metadata_only':ROOTS,'other_files_deleted':0}
  if remaining or preserved_changed or after_frozen['mismatches'] or not after_queue['controller_alive_with_same_start']: receipt['status']='removed_with_postcheck_issue'
  write('receipt.json',receipt); print(json.dumps(receipt,ensure_ascii=False))
except BaseException as e:
 write('partial_failure.json',{'utc':now(),'removed_file_count':len(deleted),'removed_logical_bytes':sum(x['removed_logical_bytes'] for x in deleted),'error_type':type(e).__name__,'error':str(e)})
 raise
