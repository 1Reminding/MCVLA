"""Low-priority metadata inventory. Each root can be counted independently. No payload reads."""
import os,sys,time,stat,csv,collections,itertools,gzip,json,datetime,concurrent.futures,threading
from pathlib import Path
from measure_trees import R,P,D,items,now,put
from collections import deque
def rootlist():
    yield from items('images')
    yield from items('runtime')
    yield R/'third_party/GROW/third_party/OpenHA/logs','historical_engine_logs'
def skip_runtime(root,category,sub):
    if category in ('frame_archive','probe_archive','historical_engine_logs'): return None
    base=sub.rsplit('/',1)[-1]
    if base in ('__pycache__','.mypy_cache','.pytest_cache','.ruff_cache','.cache','.ipynb_checkpoints') or base.endswith(('.pyc','.pyo')): return 'cache'
    if base in ('.git','.hg','.svn'): return 'vcs'
    if sub in {'lib/python3.10/site-packages/anthropic/lib/credentials','lib/python3.10/site-packages/jedi/third_party/typeshed/stubs/docker/docker/credentials'}:return None
    if base in ('.ssh','.aws','APIKEY.md','.netrc','.env','.credentials','stored_tokens','id_rsa','id_ed25519','token','credentials') or base.endswith('.pem.key'): return 'sensitive_name'
    if category=='external_editable_source' and sub in ['logs','outputs','wandb']: return 'external_service_outputs'
    if category=='vendor_source' and sub in ['third_party/OpenHA/logs','third_party/OpenHA/outputs']:return 'engine_logs_or_hydra_counted_separately'
    return None
def scan_one(job):
    root,category,subpath,subset=job
    stats=[]; links=[]; skipped=[]; dirs=[]; errors=[]
    prefix=subpath+'/' if subpath else ''
    try:
        with (os.scandir(root/subpath) if subset is None else __import__('contextlib').nullcontext(subset)) as entries:
            for entry in entries:
                sub=prefix+entry.name
                why=skip_runtime(root,category,sub)
                if why:
                    if why!='cache':skipped.append((sub,why))
                    continue
                try:
                    if entry.is_symlink():
                        links.append([sub,os.readlink(entry.path)]);continue
                    if entry.is_dir(follow_symlinks=False):
                        dirs.append(sub);continue
                    info=entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode):
                        skipped.append([sub,'special']);continue
                    if category=='historical_engine_logs' and info.st_mtime_ns>=EOR_START_NS:
                        skipped.append([sub,'generated_during_eor_or_later',info.st_size]);continue
                    stats.append((sub,info.st_size,info.st_mtime_ns,oct(stat.S_IMODE(info.st_mode))))
                except OSError as e: errors.append([sub,type(e).__name__])
    except OSError as e: errors.append([subpath,type(e).__name__])
    time.sleep(.002)
    return stats,links,skipped,dirs,errors
EOR_START_NS=round(datetime.datetime.fromisoformat('2026-12-11T18:52:24.012061+00:00').timestamp()*1e9)
def root_scan(root,category,i,pool):
    rootname=root.relative_to(P).as_posix(); short=f'{i:02d}_{root.name.lstrip(chr(46))}'; outfile=out/(short+'.tsv.gz')
    if (out/(short+'.json')).exists(): return
    assert not outfile.exists()
    errors=[]; links=[]; skips=[];types=collections.Counter();size=count=overhead=latest=ndirs=0;large=[]; empties=[]
    todo=deque(['']); work=set()
    start=last=time.monotonic()
    def handle(batch):
        nonlocal size,count,overhead,latest,ndirs,last
        rows,ln,ex,ds,errs=batch
        links.extend(ln);skips.extend(ex);errors.extend(errs)
        todo.extend(ds)
        ndirs+=len(ds)
        writer.writerows(rows)
        for sub,n,mtime,mode in rows:
            size+=n;count+=1;overhead+=512+(-n)%512;latest=max(latest,mtime)
            if n>150_000_000:large.append((sub,n))
            ext=sub.rsplit('/',1)[-1].rsplit('.',1)
            types[ext[1].lower() if len(ext)==2 else 'no_extension']+=n
        if time.monotonic()-last>=15:
            put(D/'archive_progress.json',dict(observed=now(),root=rootname,files_in_root=count,logical_bytes_in_root=size,elapsed=round(time.monotonic()-start,2),error_count=len(errors)))
            last=time.monotonic()
    with gzip.open(outfile,'xt',compresslevel=1,encoding='utf-8',newline='') as dest:
        writer=csv.writer(dest,delimiter='\t',lineterminator='\n')
        writer.writerow(['member','bytes','mtime_ns','mode'])
        if category=='historical_engine_logs':
            todo.clear()
            with os.scandir(root) as it:
                while True:
                    part=list(itertools.islice(it,160))
                    if not part:break
                    work.add(pool.submit(scan_one,(root,category,'',part)))
                    if len(work)>=10:
                        done,work=concurrent.futures.wait(work,return_when=concurrent.futures.FIRST_COMPLETED)
                        for task in done:handle(task.result())
        while todo or work:
            while todo and len(work)<14:
                work.add(pool.submit(scan_one,(root,category,todo.popleft(),None)))
            done,work=concurrent.futures.wait(work,return_when=concurrent.futures.FIRST_COMPLETED)
            for task in done:handle(task.result())
    put(out/(short+'.links.json'),links)
    put(out/(short+'.skips.json'),skips)
    meta=dict(root=rootname,category=category,regular_files=count,dirs_including_root=ndirs+1,logical_bytes=size,symlink_count=len(links),observed_utc=now(),elapsed_seconds=round(time.monotonic()-start,1),latest_mtime_ns=latest,errors=errors,skips_recorded=len(skips),tar_min_member_overhead_bytes=overhead,largest_types_bytes=types.most_common(12),large_files=large,member_table=str(outfile.relative_to(D)),link_table=str((out/(short+'.links.json')).relative_to(D)),skip_table=str((out/(short+'.skips.json')).relative_to(D)))
    put(out/(short+'.json'),meta)
    print(short,count,size,len(errors),meta['elapsed_seconds'],flush=True)
if __name__=='__main__':
    out=D/'archives'
    out.mkdir(exist_ok=True)
    assert R.name=='MCVLA' and D.parent==R/'outputs/analysis'
    roots=list(rootlist())
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for i,(root,category) in enumerate(roots):
            if root.name=='e4b_frames' and (out/(f'{i:02d}_e4b_frames.json')).exists():continue
            root_scan(root,category,i,pool)
    put(D/'archive_progress.json',dict(completed=True,observed=now(),roots=len(roots)))
