"""Dry-run deterministic independent tar shard layout from the measured file tables."""
from pathlib import Path
import csv, json, os, sys, itertools, collections, gzip, hashlib, tarfile, time
from measure_trees import R,P,D,put,now
from inventory_project import write_table,sha
CAP=4_000_000_000
def roundup(n,m):return (n+m-1)//m*m
def final(n): return roundup(n+1024,10240)
def header(ln):
    return 512 if ln<=100 else 1024+roundup(ln+1,512)
def meta_paths():
    return [p for p in sorted((D/'archives').glob('*.json')) if not p.name.endswith(('.links.json','.skips.json'))]
def index_tree(meta):
    filename=D/meta['member_table']; stem=filename.name.split('.tsv.gz')[0]
    root=meta['root']; category=meta['category']; rlen=len(root.encode())+1
    archive_parts=[]; part_size=part_files=logical=part_logical=seen=0
    prefix='_archives/'+root+'/'
    def finish():
        nonlocal part_size,part_files,part_logical
        if part_files:
            archive_parts.append(dict(remote=prefix+f'part-{len(archive_parts)+1:04d}.tar',root=root,category=category,table=meta['member_table'],first_record=seen-part_files+1,last_record=seen,regular_files=part_files,source_bytes=part_logical,estimated_tar_bytes=final(part_size)))
        part_size=part_files=part_logical=0
    prior_dirs=set(); examples_checked=0
    def groups():
        nonlocal examples_checked
        last=None; b=n=l=0
        with gzip.open(filename,'rt',encoding='utf8',newline='') as f:
            reader=csv.reader(f,delimiter='\t')
            assert next(reader)==['member','bytes','mtime_ns','mode']
            for rel,sz,mtime,mode in reader:
                if rel.startswith('/') or '/../' in '/'+rel+'/' or not rel or '\x00' in rel:raise ValueError((root,rel))
                nbytes=int(sz)
                if category=='frame_archive':
                    parent=rel.split('/',1)[0]
                    if last is not None and parent!=last:
                        if last in prior_dirs:raise ValueError(('noncontiguous episode',root,last))
                        prior_dirs.add(last)
                        yield b,n,l
                        b=n=l=0
                    last=parent
                hd=header(rlen+len(rel.encode('utf8')))
                if examples_checked<3:
                    t=tarfile.TarInfo(root+'/'+rel); t.size=nbytes; t.mtime=int(mtime)//10**9; t.mode=int(mode,8)
                    assert len(t.tobuf(format=tarfile.GNU_FORMAT,encoding='utf-8'))==hd
                    examples_checked+=1
                b+=hd+roundup(nbytes,512);n+=1;l+=nbytes
                if category!='frame_archive':
                    yield b,n,l
                    b=n=l=0
        if n:yield b,n,l
    for size,n,data in groups():
        if final(part_size+size)>CAP and part_files:finish()
        part_size+=size;part_files+=n;part_logical+=data;logical+=data;seen+=n
    finish()
    assert seen==meta['regular_files'] and logical==meta['logical_bytes'] and not meta['errors']
    assert sum(x['regular_files'] for x in archive_parts)==seen
    if archive_parts:assert archive_parts[0]['first_record']==1 and archive_parts[-1]['last_record']==seen
    return dict(root=root,category=category,files=seen,logical_bytes=logical,parts=len(archive_parts),estimated_tar_bytes=sum(x['estimated_tar_bytes'] for x in archive_parts),links=meta['symlink_count'],member_table=meta['member_table'],member_table_sha256=sha(filename),link_table=meta['link_table'],skip_table=meta['skip_table']),archive_parts
def main():
    all_parts=[];all_roots=[];done=set()
    while True:
        paths=meta_paths()
        for p in paths:
            if p.name in done:continue
            meta=json.loads(p.read_text())
            row,parts=index_tree(meta)
            done.add(p.name);all_parts.extend(parts);all_roots.append(row)
            print(row['root'],row['files'],row['parts'],row['logical_bytes'],flush=True)
            put(D/'archive_plan_progress.json',dict(observed=now(),roots_finished=len(done),source_bytes=sum(x['logical_bytes'] for x in all_roots)))
        progress=json.loads((D/'archive_progress.json').read_text())
        if progress.get('completed') and len(done)==progress['roots']:break
        time.sleep(5)
    write_table('archive_roots.tsv',all_roots,list(all_roots[0]))
    write_table('archive_parts.tsv',all_parts,list(all_parts[0]))
    assert len({x['remote'] for x in all_parts})==len(all_parts)
    put(D/'archive_plan.json',dict(planned_only=True,total_files=sum(x['files'] for x in all_roots),total_source_bytes=sum(x['logical_bytes'] for x in all_roots),total_tar_bytes_estimate=sum(x['estimated_tar_bytes'] for x in all_parts),parts=len(all_parts),roots=len(all_roots),oversized_parts=[x['remote'] for x in all_parts if x['estimated_tar_bytes']>CAP],format='GNU tar, regular files only, uncompressed, root/member paths, whole episodes in each frame shard, no directory headers, no hardlink coalescing. Separate link maps. 1-based inclusive data records after TSV header. 10,240-byte block rounding. Does not include control manifests or HF server-side overhead.'))
if __name__=='__main__':main()
