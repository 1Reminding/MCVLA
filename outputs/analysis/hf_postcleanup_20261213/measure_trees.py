"""Collect regular-file logical bytes, file modes and link recipes without opening payloads."""
import csv, os, time, gzip, stat, json, datetime, collections, sys
from pathlib import Path
R = Path.cwd().resolve()
P = R.parent
D = Path(__file__).resolve().parent
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(path, value):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)
def items(group):
    if group=='images':
        for p in sorted((R/'outputs/rl_runs').glob('*_frames'),key=lambda p:(p.name not in ['ecL_frames','ec0_frames','ec1_frames','e4b_frames'],p.name)):
            if p.is_dir() and not p.is_symlink() and not 'eor' in p.name.lower(): yield p,'frame_archive'
        for name in ['probe_v2','probe_v3','_probe_info_failed_132049','_probe_v3_argfail']:
            yield R/'outputs'/name,'probe_archive'
    if group=='runtime':
        for name in ['third_party/GROW','.venv-rl','runtime/render','runtime/cuda_stub','runtime/minestudio/engine']:
            yield R/name,'vendor_source' if name.startswith('third_party') else 'runtime'
        for name in ['.storage/.conda/envs/v2a-openha','.storage/.conda/envs/v2a-jarvis','.storage/.conda/envs/v2a-uitars-sft64','.storage/.conda/envs/v2a-uitars','.storage/.cache/render','.storage/repos/OpenHA','.storage/repos/JarvisVLA']:
            yield P/'V2A'/name, 'external_editable_source' if '/repos/' in name else 'plot_env' if 'uitars' in name else 'external_runtime'
def scan(group):
    manifest=D/(group+'_members.tsv.gz')
    assert not manifest.exists()
    totals=[]; errors=[]; excluded=[]; links=[]; case=0; progress=0; stamp=time.monotonic()
    with gzip.open(manifest,'xt',encoding='utf-8',compresslevel=1,newline='') as output:
        writer=csv.writer(output,delimiter='\t',lineterminator='\n')
        writer.writerow(['root','member','bytes','mtime_ns','mode'])
        for root,category in items(group):
            name=root.relative_to(P).as_posix(); start=time.monotonic()
            count=logical=tar_est=ndirs=0; large=[]; types=collections.Counter()
            latest=0; skipped_before=len(excluded); errors_before=len(errors)
            todo=[(root.as_posix(),'')]
            while todo:
                path, prefix=todo.pop()
                try:
                    with os.scandir(path) as entries:
                        ndirs+=1
                        for entry in entries:
                            sub=prefix+entry.name
                            if group=='runtime' and (entry.name in ('.git','.hg','.svn','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.cache','.ssh','wandb','.aws','.netrc','.env','stored_tokens','credentials','APIKEY.md','token') or entry.name.endswith(('.pyc','.pyo','.pem.key')) or (category=='external_editable_source' and sub=='logs')):
                                if entry.name not in ['__pycache__'] and not entry.name.endswith(('.pyc','.pyo')): excluded.append([name,sub,'runtime_cache_vcs_or_credentials'])
                                continue
                            try:
                                if entry.is_symlink():
                                    links.append([name,sub,os.readlink(entry.path)]); continue
                                if entry.is_dir(follow_symlinks=False):
                                    todo.append((entry.path,sub+'/')); continue
                                info=entry.stat(follow_symlinks=False)
                                if not stat.S_ISREG(info.st_mode):
                                    excluded.append([name,sub,'special']); continue
                                mode=stat.S_IMODE(info.st_mode)
                                writer.writerow((name,sub,info.st_size,info.st_mtime_ns,oct(mode)))
                                count+=1; progress+=1; logical+=info.st_size; latest=max(latest,info.st_mtime_ns); tar_est+=512+(-info.st_size)%512
                                if info.st_size>150_000_000: large.append([sub,info.st_size])
                                types[entry.name.rsplit('.',1)[-1].lower() if '.' in entry.name else '_no_extension_']+=info.st_size
                                if progress%1024==0:
                                    time.sleep(.006)
                                    if time.monotonic()-stamp>=12:
                                        put(D/(group+'_progress.json'),dict(observed=now(),root=name,files_in_root=count,files_total=progress,logical_bytes_in_root=logical,root_elapsed_seconds=round(time.monotonic()-start,1),errors=len(errors)))
                                        stamp=time.monotonic()
                            except OSError as e: errors.append([name,sub,type(e).__name__])
                except OSError as e: errors.append([name,path,type(e).__name__])
            totals.append(dict(root=name,category=category,files=count,dirs=ndirs,logical_bytes=logical,tar_min_member_overhead_bytes=tar_est,latest_mtime_ns=latest,skipped_count=len(excluded)-skipped_before,error_count=len(errors)-errors_before,largest_types_bytes=types.most_common(12),large=large,elapsed_seconds=round(time.monotonic()-start,2),observed=now()))
            put(D/(group+'_trees.json'),totals)
            print(name,count,logical,'elapsed',totals[-1]['elapsed_seconds'],flush=True)
    for key,val in [('errors',errors),('skips',excluded),('links',links)]: put(D/(group+'_'+key+'.json'),val)
    put(D/(group+'_progress.json'),dict(completed=True,observed=now(),files_total=progress,logical_bytes=sum(r['logical_bytes'] for r in totals),errors=len(errors)))
if __name__=='__main__':
    assert R.name=='MCVLA' and D.parent==R/'outputs/analysis'
    scan(sys.argv[1])
