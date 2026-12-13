#!/usr/bin/env python3
"""Read-only component inventory. Writes reports only; never removes checkpoints."""
import collections, datetime, hashlib, json, math, os, pathlib, pickletools, re, stat, struct, zipfile
R=pathlib.Path.cwd().resolve()
O=R/'outputs/analysis/checkpoint_components_20261211'
PRIOR=R/'outputs/analysis/checkpoint_retention_20261211'
Q=R/'outputs/rl_runs/_launch/ec_remaining_20261210'

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,obj): (O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def file_record(p):
 s=p.lstat(); n=p.name
 part='model' if re.fullmatch(r'model_world_size_\d+_rank_\d+\.pt',n) else 'optimizer' if re.fullmatch(r'optim_world_size_\d+_rank_\d+\.pt',n) else 'extra_state' if n.startswith('extra_state_world_size_') else 'metadata'
 return {'path':str(p.relative_to(R)),'component':part,'bytes':s.st_size,'allocated_bytes':s.st_blocks*512,'mtime_ns':s.st_mtime_ns,'device':s.st_dev,'inode':s.st_ino,'hardlink_count':s.st_nlink,'is_regular':stat.S_ISREG(s.st_mode),'is_symlink':stat.S_ISLNK(s.st_mode),'delete_authorized':False}
def pickle_metadata(p):
 with zipfile.ZipFile(p) as z:
  info=next(x for x in z.infolist() if x.filename.endswith('/data.pkl'))
  assert info.file_size<16*1024*1024
  ops=list(pickletools.genops(z.read(info)))
  strings={a for op,a,_ in ops if op.name in ['BINUNICODE','SHORT_BINUNICODE','UNICODE'] and isinstance(a,str)}
  return {'path':str(p.relative_to(R)),'pickle_bytes_read':info.file_size,'tensor_payload_bytes_read':0,'pickle_executed':False,'globals':sorted({a for op,a,_ in ops if op.name=='GLOBAL'}),'parameter_keys':sorted(x for x in strings if x.startswith(('visual.','model.','lm_head.'))),'selected_keys':sorted(strings.intersection({'state','param_groups','exp_avg','exp_avg_sq','step','lr','betas','eps','weight_decay','lr_scheduler','rng','cpu','cuda','numpy','random'}))}
def hf_header(p):
 ix=json.loads((p/'model.safetensors.index.json').read_text()); wm=ix['weight_map']; keys={}; errors=[]; types=collections.Counter(); payload=0
 for name in sorted(set(wm.values())):
  shard=p/name
  if shard.parent!=p or shard.is_symlink(): errors.append('invalid shard path '+name); continue
  with shard.open('rb') as f:
   n=struct.unpack('<Q',f.read(8))[0]
   assert n<16*1024*1024
   header=json.loads(f.read(n))
  spans=[]
  for key,value in header.items():
   if key=='__metadata__': continue
   a,b=value['data_offsets']; spans.append((a,b)); keys[key]=value; types[value['dtype']]+=1; payload+=b-a
   if wm.get(key)!=name: errors.append('index/header mismatch '+key)
   if not 0<=a<=b<=shard.stat().st_size-8-n: errors.append('offset mismatch '+key)
   dtype_bytes={'BF16':2,'F16':2,'F32':4,'F64':8,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1}.get(value['dtype'])
   if dtype_bytes and math.prod(value['shape'])*dtype_bytes!=b-a: errors.append('tensor size mismatch '+key)
  spans.sort(); end=0
  for a,b in spans:
   if a!=end: errors.append('non-contiguous tensor offsets '+name)
   end=b
  if end+8+n!=shard.stat().st_size: errors.append('file size mismatch '+name)
 if set(keys)!=set(wm): errors.append('incomplete index coverage')
 if ix.get('metadata',{}).get('total_size')!=payload: errors.append('index total size mismatch')
 return {'path':str(p.relative_to(R)),'shards':len(set(wm.values())),'tensor_count':len(keys),'tensor_dtypes':dict(types),'tensor_payload_bytes':payload,'errors':errors,'keys':sorted(keys),'validation':'index, headers, datatype, tensor shape/offsets/file size; not tensor values'}

old=json.loads((PRIOR/'training_states.json').read_text()); paths={r['path'] for r in old}
paths.update(str(p.relative_to(R)) for p in (R/'outputs/rl_runs').glob('*/ckpt/global_step_*') if p.is_dir())
rows=[]; symlinks=[]; empty=[]
for rel in sorted(paths):
 p=R/rel
 if p.is_symlink(): symlinks.append({'path':rel,'target':os.readlink(p),'counted_bytes':0}); continue
 if not p.is_dir(): continue
 files=[file_record(x) for x in sorted(p.rglob('*')) if x.is_file()]
 totals=collections.Counter()
 for f in files: totals[f['component']]+=f['bytes']
 if not totals['model']:
  empty.append({'path':rel,'remaining_metadata_bytes':sum(totals.values()),'reason':'authorized smoke/abandoned payload cleanup'}); continue
 run=p.parent.parent.name; step=int(p.name.removeprefix('global_step_'))
 active=run=='eor' or run.startswith('ecLs')
 hf=p.parent.parent/'hf'/f'step_{step}'
 rows.append({'path':rel,'run':run,'step':step,'protected_current_queue':active,'has_same_step_HF_index':(hf/'model.safetensors.index.json').exists(),'same_step_HF':str(hf.relative_to(R)) if (hf/'model.safetensors.index.json').exists() else None,'component_bytes':dict(totals),'files':files})
old_rows=[x for x in rows if not x['protected_current_queue']]
latest={run:max(x['step'] for x in old_rows if x['run']==run) for run in {x['run'] for x in old_rows}}
resume_insurance={'outputs/rl_runs/e4/ckpt/global_step_150','outputs/rl_runs/e4L/ckpt/global_step_250'}
A=[]; B=[]; C=[]; latest_roots=[]; trackers=[]; by_run=[]
for x in old_rows:
 last=x['step']==latest[x['run']]; x['latest_saved_step_in_run']=last
 if last: latest_roots.append(x['path'])
 if x['path'] in resume_insurance: continue
 if last: B.extend(f for f in x['files'] if f['component']=='optimizer')
 else: A.extend(f for f in x['files'] if f['component']=='optimizer')
 if x['has_same_step_HF_index']: C.extend(f for f in x['files'] if f['component']=='model')
for run in sorted(latest):
 group=[x for x in old_rows if x['run']==run]
 tracker=R/'outputs/rl_runs'/run/'ckpt/latest_checkpointed_iteration.txt'
 value=tracker.read_text().strip() if tracker.exists() else None
 trackers.append({'run':run,'path':str(tracker.relative_to(R)),'value':value,'matches_highest_saved_step':value==str(latest[run])})
 by_run.append({'run':run,'all_saved_steps':[x['step'] for x in sorted(group,key=lambda x:x['step'])],'retain_complete_latest_step':latest[run],'tier_A_optimizer_steps':[x['step'] for x in sorted(group,key=lambda x:x['step']) if not x['latest_saved_step_in_run'] and x['component_bytes'].get('optimizer',0)],'tier_A_optimizer_bytes':sum(f['bytes'] for f in A if f['path'].startswith(f'outputs/rl_runs/{run}/')),'tier_B_optimizer_bytes':sum(f['bytes'] for f in B if f['path'].startswith(f'outputs/rl_runs/{run}/'))})
protected=(PRIOR/'protected_checkpoint_roots.txt').read_text().splitlines()
frozen=json.loads((Q/'launch_acceptance.json').read_text())['files']
for name,files in [('A_older_optimizer',A),('B_additional_last_optimizer',B),('C_same_step_exported_FSDP_model',C)]:
 assert all(not any(f['path']==p or f['path'].startswith(p+'/') for p in protected) for f in files)
 assert all(f['path'] not in frozen and f['is_regular'] and not f['is_symlink'] and f['hardlink_count']==1 for f in files)
 save(name+'_files.json',files)
 (O/(name+'_paths.txt')).write_text(''.join(f['path']+'\n' for f in files))
 with (O/(name+'_files.tsv')).open('w') as out:
  out.write('path\tbytes\tmtime_ns\tinode\tdelete_authorized\n')
  for f in files: out.write(f"{f['path']}\t{f['bytes']}\t{f['mtime_ns']}\t{f['inode']}\tfalse\n")
assert len(A)==384 and len(B)==144 and len(C)==144
assert len(latest_roots)==20
exports=[]
for x in old_rows:
 if x['path'] in resume_insurance or not x['has_same_step_HF_index']: continue
 h=hf_header(R/x['same_step_HF']); source=[]
 for f in x['files']:
  if f['component']=='model': source.append(pickle_metadata(R/f['path']))
 missing=[s['path'] for s in source if s['parameter_keys']!=h['keys']]
 dtype_issues=[s['path'] for s in source if 'torch BFloat16Storage' not in s['globals'] or 'torch FloatStorage' in s['globals'] or 'torch DoubleStorage' in s['globals']]
 exports.append({'checkpoint':x['path'],'HF':{k:v for k,v in h.items() if k!='keys'},'source_shard_count':len(source),'source_keys_differ_from_HF':missing,'source_dtype_metadata_issues':dtype_issues,'source_pickle_headers':[{k:v for k,v in s.items() if k!='parameter_keys'} for s in source],'tensor_value_equality_verified':False,'deletion_precondition':'Validate full export tensors/loading and accept loss of this FSDP resume point before removing source model shards.'})
samples=[]
for rel in ['outputs/rl_runs/e4/ckpt/global_step_150/actor/model_world_size_8_rank_0.pt','outputs/rl_runs/e4/ckpt/global_step_150/actor/optim_world_size_8_rank_0.pt','outputs/rl_runs/e4/ckpt/global_step_150/actor/extra_state_world_size_8_rank_0.pt','outputs/rl_runs/e4/ckpt/global_step_150/data.pt']:
 samples.append({k:v for k,v in pickle_metadata(R/rel).items() if k!='parameter_keys'})
components=collections.Counter()
for x in rows: components.update(x['component_bytes'])
size=lambda f:sum(x['bytes'] for x in f)
status=json.loads((Q/'status.json').read_text())
summary={'observed_utc':now(),'authorized_cleanup_receipt':'outputs/analysis/disposable_payload_cleanup_20261211/receipt.json','new_deletions':0,'old_research_FSDP_states_with_model':len(old_rows),'current_queue_FSDP_states_observed':len(rows)-len(old_rows),'remaining_component_bytes_all_observed_states':dict(components),'existing_HF_model_directories_retained':47,'tier_A':{'checkpoint_count':len(A)//8,'file_count':len(A),'optimizer_bytes':size(A),'keep_all_model_weights':True,'keep_latest_complete_snapshot_per_old_run':len(latest_roots),'lost_capability':'Resume an older intermediate checkpoint with its original Adam moments/steps. HF export and model-only use remain possible.'},'tier_B_additional':{'checkpoint_count':len(B)//8,'file_count':len(B),'optimizer_bytes':size(B),'cumulative_optimizer_bytes_with_A':size(A+B),'lost_capability':'Original-optimizer continuation from 18 additional historical final/latest points. Only e4/150,e4L/250 plus all current queue states stay complete.'},'tier_C_conditional':{'checkpoint_count':len(C)//8,'file_count':len(C),'FSDP_model_bytes':size(C),'cumulative_bytes_with_A_B':size(A+B+C),'requires':'Same-step HF value/load verification; also removes FSDP resume ability if optimizer had otherwise been kept. Not recommended on top of A alone.'},'HF_correspondences':len(exports),'export_header_errors':[e['checkpoint'] for e in exports if e['HF']['errors'] or e['source_keys_differ_from_HF'] or e['source_dtype_metadata_issues']],'current_queue_phase':status.get('phase'),'all_new_candidates_delete_authorized':False,'limits':['No tensors loaded; no GPU work; no payload equality/full hashes','Metadata-only smoke directories are not loadable','Current ecL/eor states, all research HF models, all frames/logs/results remain protected','Scope is existing old inventory; new queue saves may appear after observation']}
save('summary.json',summary); save('checkpoints.json',rows); save('same_step_HF_correspondence.json',exports); save('serialization_metadata_samples.json',samples); save('latest_trackers.json',trackers); save('per_experiment.json',by_run); save('checkpoint_symlinks.json',symlinks); save('removed_payload_roots.json',empty)
(O/'tier_A_keep_complete_latest_roots.txt').write_text(''.join(x+'\n' for x in sorted(latest_roots)))
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('TRACKER_MISMATCHES',json.dumps([x for x in trackers if not x['matches_highest_saved_step']]))
