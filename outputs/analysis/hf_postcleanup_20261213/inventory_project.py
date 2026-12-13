"""Stable code, results and CKP inventory. Never upload, delete, start a job or import the project."""
import collections, csv, datetime,hashlib,os,pathlib,re,stat,struct,json,sys
from pathlib import Path
from measure_trees import R,P,D,put,now
assert R.name=='MCVLA' and D.parent==R/'outputs/analysis'
Q='outputs/rl_runs/_launch/ec_remaining_20261210'
H='third_party/GROW/third_party/OpenHA/outputs'
CURRENT='outputs/eval/ec_robust_20261213'
DEFER_RE=re.compile(r'(^|[_.\-/])eor(?=[_.\-/]|$)',re.I)
CKP=re.compile(r'^(outputs/(?:rl_runs/(?:[^/]+|_attempts/.+?)/ckpt/global_step_\d+|rl_runs/[^/]+/hf/step_\d+|sft/[^/]+))/')
SENSITIVE={'.env','token','stored_tokens','APIKEY.md','.netrc','credentials','id_rsa','id_ed25519','auth.json','credentials.json','.pypirc'}
IGNORE_DIRS={'__pycache__','.git','.hg','.aws','.codex','.claude','.agents','.ssh','node_modules','.cache','.pytest_cache','wandb','.venv','.backup_staging','chat_backups','API'}
def under(rel,root):
    return rel==root or rel.startswith(root+'/')
def write_table(name,records,columns):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,delimiter='\t',lineterminator='\n',extrasaction='ignore')
        w.writeheader();w.writerows(records)
def deferred(rel):
    if rel.startswith('outputs/') and (DEFER_RE.search(rel) or re.search(r'(^|/)eor\d',rel)):return 'eor'
    if under(rel,Q):
        suffix=rel[len(Q)+1:]
        if suffix.startswith(('final/','final_')) or suffix in ['complete.json','controller.log','status.json','report_acceptance.json','events.jsonl']:return 'eor'
    if under(rel,H):
        when=rel[len(H)+1:].split('/')
        if len(when)>=2 and (when[0],when[1])>=('2026-12-12','02-52-24'):return 'eor'
    if rel.startswith(('outputs/eval/ec_robust_', 'outputs/analysis/ec_hard_', 'outputs/analysis/ec_robust_')):return 'current_eval'
    return 'now'
def sha(p):
    obj=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''): obj.update(buf)
    return obj.hexdigest()
def hf_check(root,files):
    names={Path(x['source']).name for x in files}
    ix=json.loads((root/'model.safetensors.index.json').read_text());wm=ix['weight_map']
    shards=set(wm.values()); issues=[]
    if not any(n.endswith('.safetensors') for n in names):
        return 'metadata_only',0,[] if root.relative_to(R).as_posix() in ('outputs/sft/ec_smoke','outputs/sft/ec_smoke2','outputs/rl_runs/esmk1/hf/step_1') else ['no tensor shards']
    if not {'config.json','tokenizer.json','preprocessor_config.json'}.issubset(names): issues.append('missing support files')
    if shards!={n for n in names if n.endswith('.safetensors')} or len(shards)!=4: issues.append('incorrect shard set')
    total=0
    for name in sorted(shards):
        if name not in names or Path(name).name!=name: issues.append('missing or invalid shard '+name); continue
        p=root/name
        with p.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0]
            if not 0<n<32*1024*1024:issues.append('header size '+name);continue
            obj=json.loads(f.read(n))
        obj.pop('__metadata__',None)
        if set(obj)!=set(k for k,v in wm.items() if v==name):issues.append('index mismatch '+name)
        end=0
        for a,b in sorted(v['data_offsets'] for v in obj.values()):
            if a!=end or b<a:issues.append('offset mismatch '+name);break
            end=b
        if end+n+8!=p.stat().st_size:issues.append('length mismatch '+name)
        total+=end
    if ix.get('metadata',{}).get('total_size')!=total:issues.append('total size mismatch')
    return 'HF',len(shards),issues
def fsdp_check(root,files):
    names={Path(x['source']).name for x in files}
    issues=[]; counts=[]
    for x in ['model','optim','extra_state']:
        actual={n for n in names if n.startswith(x+'_world_size_')}
        if actual and actual!={f'{x}_world_size_8_rank_{i}.pt' for i in range(8)}:issues.append('rank set '+x)
        counts.append(len(actual))
    model,opt,extra=counts
    kind=('complete_FSDP' if opt else 'model_only_FSDP') if model else 'metadata_only'
    if opt and not model:issues.append('optimizer only')
    if model and not {'config.json','tokenizer.json','preprocessor_config.json'}.issubset(names):issues.append('missing model support')
    if opt and (extra!=8 or 'data.pt' not in names):issues.append('incomplete resume state')
    if opt and 'e4L' in root.parts and not {'continuation_driver_rng.pt','continuation_checkpoint.json'}.issubset(names):issues.append('missing continuation files')
    if 'CHECKPOINT_RETENTION_STATUS.json' in names:
        mark=json.loads((root/'CHECKPOINT_RETENTION_STATUS.json').read_text())
        if mark.get('model_shards_remaining')!=model or mark.get('can_resume_with_existing_FSDP_loader')!=bool(opt):issues.append('cleanup marker mismatch')
    return kind,model,issues
def simple_row(rel,path,category,repo,batch,package='direct'):
    s=path.lstat()
    return dict(source=rel,bytes=s.st_size,mtime_ns=s.st_mtime_ns,mode=oct(stat.S_IMODE(s.st_mode)),category=category,repository=repo,batch=batch,package=package)
def main():
    recently=[]; direct=[]; links=[]; skipped=[]; byroot=collections.defaultdict(list); errors=[]
    def skip(rel,why):skipped.append(dict(source=rel,reason=why))
    def record_link(p):
        links.append(dict(source=str(p.relative_to(P)),target=os.readlink(p),resolved=str(p.resolve()),target_exists=p.exists()))
    def onerror(err):errors.append([err.filename, type(err).__name__])
    for top in [R,R/H]:
        for here, dirs, files in os.walk(top,followlinks=False,onerror=onerror):
            base=Path(here); new=[]
            for name in sorted(dirs):
                p=base/name; rel=p.relative_to(R).as_posix()
                if p==D:skip(rel,'manifest_control_files_listed_separately');continue
                if p.is_symlink():record_link(p);continue
                if name in IGNORE_DIRS: skip(rel,'private_cache_or_vcs');continue
                if rel in ['runtime','third_party','assets','.venv-rl','outputs/probe_v2','outputs/probe_v3','outputs/_probe_info_failed_132049','outputs/_probe_v3_argfail'] or (p.parent==R/'outputs/rl_runs' and name.endswith('_frames')):
                    skip(rel,'selective_archives_or_model_links_see_other_tables');continue
                if rel=='outputs/eval/ec_robust_20261213' or rel.startswith(('outputs/analysis/ec_hard_', 'outputs/analysis/ec_robust_', 'outputs/eval/ec_robust_')):
                    skip(rel,'defer_active_evaluation_whole_tree');continue
                new.append(name)
            dirs[:]=new
            for name in sorted(files):
                p=base/name; rel=p.relative_to(R).as_posix()
                if p.is_symlink():record_link(p);continue
                if not stat.S_ISREG(p.lstat().st_mode):skip(rel,'special_file');continue
                if name in SENSITIVE or name.startswith('.env.') or name.endswith(('.sqlite','.sqlite3','.pyc','.pyo','.lock')) or rel in ['results_20261124.tgz','logs/xvfb_server.log','--help','outputs/_v2a_du.txt','outputs/eval/ec_phase2_all/control/lock']:
                    skip(rel,'credentials_cache_live_lock_or_review_separately');continue
                batch=deferred(rel); ck=CKP.match(rel)
                cat='code_docs' if rel.split('/')[0] in ['src','scripts','tools','configs','docs','README.md','.gitignore','.gitattributes'] else ('SFT_inputs' if rel.startswith('outputs/sft/') and not ck else ('hydra_logs' if rel.startswith(H+'/') else 'results'))
                if '/ckpt/' in rel and not ck:cat='ckpt_trackers'
                row=simple_row('MCVLA/'+rel,p,cat,'workspace',batch)
                if ck:byroot[ck[1]].append(row)
                else:direct.append(row)
    for p in [P/'V2A/.conda',P/'V2A/.cache',P/'V2A/repos',*sorted((R/'assets/models').iterdir())]:
        if p.is_symlink():record_link(p)
    for p in [R/'chat_backups/backup.py']:
        if p.is_file():direct.append(simple_row('MCVLA/'+str(p.relative_to(R)),p,'code_docs','workspace','now'))
    locked=json.loads((R/'outputs/analysis/migration_review_20261211/base_models_lock.json').read_text())
    public=[]
    for b in locked:
        p=(R/b['local_path']).resolve()
        assert p.parent==P/'V2A/.storage/models'
        rows=[simple_row(q.relative_to(P).as_posix(),q,'CrossAgent','ckpts','now') for q in sorted(p.iterdir()) if q.is_file() and not q.is_symlink()]
        kind,n,issues=hf_check(p,rows)
        if issues:errors.append([str(p),issues])
        if b['weight_revision'] is None:
            assert p.name=='CrossAgent-qwen2vl-7b'
            direct.extend(rows)
        else:
            for f,h in b['local_metadata_sha256'].items():
                if sha(p/f)!=h:errors.append([str(p/f),'metadata differs from pinned base'])
            public.append(dict(source=p.relative_to(P).as_posix(),repo=b['hf_repo'],revision=b['weight_revision'],logical_bytes=sum(f['bytes'] for f in rows),files=len(rows),local_alias=b['local_path'],local_metadata_sha256=b['local_metadata_sha256']))
    checkpoints=[]
    for rel,files in sorted(byroot.items()):
        root=R/rel;fsdp='/ckpt/' in rel
        kind,n,issues=(fsdp_check if fsdp else hf_check)(root,files)
        if issues:errors.append([rel,issues])
        batch=deferred(rel)
        if fsdp:
            run=root.parent.parent; step=root.name.replace('global_step_','')
            other=run/'hf'/('step_'+step)
            hf=str(other.relative_to(R)) if (other/'model-00001-of-00004.safetensors').is_file() else ''
        else: hf=''
        is_ecl=bool(re.search(r'/(ecLs\d+|ecL_s\d+)(/|$)',rel))
        cat={'HF':'HF_ecL' if is_ecl else 'HF_research','complete_FSDP':'FSDP_ecL' if is_ecl else 'FSDP_resume','model_only_FSDP':'FSDP_model_exported' if hf else 'FSDP_model_unique','metadata_only':'historical_metadata'}[kind]
        if kind=='metadata_only' and fsdp and not (root/'CHECKPOINT_RETENTION_STATUS.json').exists() and ('_attempts/' not in rel and '/esmk' not in rel):errors.append([rel,'unexplained metadata-only state'])
        for f in files:
            f['category']=cat;f['repository']='workspace' if kind=='metadata_only' else 'ckpts'
            if f['batch']!=batch:errors.append([rel,'inconsistent scope'])
            direct.append(f)
        checkpoints.append(dict(source='MCVLA/'+rel,kind=kind,category=cat,batch=batch,files=len(files),bytes=sum(f['bytes'] for f in files),model_shards=n,same_step_HF=('MCVLA/'+hf if hf else ''),optimizer_shards=sum(1 for x in files if '/optim_world_size_' in x['source']),issues=','.join(issues)))
    cols=['source','bytes','mtime_ns','mode','category','repository','batch','package']
    direct.sort(key=lambda x:x['source'])
    assert len({x['source'] for x in direct})==len(direct)
    for batch in ['now','eor','current_eval']:
        write_table('files_'+batch+'.tsv',[x for x in direct if x['batch']==batch],cols)
    write_table('checkpoint_roots.tsv',checkpoints,['source','kind','category','batch','files','bytes','model_shards','optimizer_shards','same_step_HF','issues'])
    write_table('project_omissions.tsv',skipped,['source','reason'])
    put(D/'project_links.json',links);put(D/'pinned_downloads.json',public)
    counts=collections.defaultdict(lambda:dict(files=0,bytes=0));big=[]
    for f in direct:
        k=f['batch']+'/'+f['category'];counts[k]['files']+=1;counts[k]['bytes']+=f['bytes']
        if f['bytes']>=100000000 and f['category'] in ['results','code_docs','hydra_logs']:big.append([f['source'],f['bytes']])
        if f['source'].endswith(('.safetensors','.pt','.ckpt')) and f['category'] in ['results','code_docs','hydra_logs']:errors.append([f['source'],'unaccounted weight'])
    stats=dict(observed_utc=now(),groups=dict(counts),checkpoint_roots=collections.Counter(x['batch']+'/'+x['category'] for x in checkpoints),errors=errors,links=len(links),public_base_bytes=sum(x['logical_bytes'] for x in public),large_results=big)
    put(D/'project_stats.json',stats)
    print(json.dumps({k:v for k,v in stats.items() if k!='large_results'},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
