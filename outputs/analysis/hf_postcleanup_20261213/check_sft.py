"""Stream SFT references into a compact set, then compare to measured image members."""
from pathlib import Path
import time,json,gzip,hashlib,collections,os,sys,csv,re
from measure_trees import R,D,put,now
PAT=re.compile(rb'"([^"\n]*?/(?:[^"\n/]+)_frames/[^"\n]*?\.(?:jpg|png|jpeg))"')
def collect():
    refs=set(); stats=[]; prefixes=collections.Counter(); errors=[]; total_read=0; when=time.monotonic()
    for p in sorted((R/'outputs/sft').glob('*.jsonl')):
        s=p.stat(); h=hashlib.sha256(); counts=collections.Counter(); rows=0; missing=0; bytepos=0
        with p.open('rb') as f:
            for line in f:
                rows+=1;h.update(line);bytepos+=len(line);total_read+=len(line)
                matches=PAT.findall(line)
                if not matches:
                    missing+=1
                for m in matches:
                    prefix,sep,rel=m.partition(b'/MCVLA/')
                    if not sep or prefix not in (b'/mnt/liyang/xingqinghua',b'/mnt/chenhanting/liyang/xingqinghua') or not rel.startswith(b'outputs/rl_runs/'):
                        errors.append([p.name,rows,'unexpected image prefix']); continue
                    prefixes[prefix.decode()]+=1; counts[rel.split(b'/',3)[2].decode()]+=1;refs.add(rel)
                if rows%2048==0:
                    wait=total_read/(22*1024**2)-(time.monotonic()-when)
                    if wait>0:time.sleep(wait)
        if bytepos!=s.st_size or p.stat().st_mtime_ns!=s.st_mtime_ns:errors.append([p.name,'changed'])
        stats.append(dict(path=p.relative_to(R).as_posix(),bytes=bytepos,sha256=h.hexdigest(),rows=rows,references=dict(counts),rows_without_image=missing))
        put(D/'sft_progress.json',dict(completed_files=len(stats),bytes_scanned=total_read,unique_refs=len(refs),observed=now()))
    with gzip.open(D/'sft_unique_images.txt.gz','wb',compresslevel=1) as f:
        for row in sorted(refs):f.write(row+b'\n')
    report=dict(observed_utc=now(),files=stats,total_files=len(stats),total_rows=sum(s['rows'] for s in stats),total_bytes=total_read,prefixes=dict(prefixes),rows_without_image=sum(s['rows_without_image'] for s in stats),unique_referenced_images=len(refs),errors=errors[:30],error_count=len(errors),method='All JSONL lines scanned for quoted absolute JPG/PNG references, no frame content read')
    put(D/'sft_references.json',report)
    print({k:v for k,v in report.items() if k!='files'})
def verify():
    with gzip.open(D/'sft_unique_images.txt.gz','rb') as f: remaining={line.rstrip(b'\n') for line in f}
    before=len(remaining); found=collections.Counter()
    for p in sorted((D/'archives').glob('*.json')):
        if p.name.endswith(('.links.json','.skips.json')):continue
        tree=json.loads(p.read_text())
        if tree['category']!='frame_archive':continue
        root=tree['root'].removeprefix('MCVLA/'); prefix=(root+'/').encode()
        with gzip.open(D/tree['member_table'],'rb') as f:
            next(f)
            for line in f:
                rel=prefix+line.split(b'\t',1)[0]
                if rel in remaining:
                    remaining.remove(rel);found[root]+=1
    results=dict(observed_utc=now(),distinct=before,matched=before-len(remaining),matches_by_tree=dict(found),missing_count=len(remaining),missing_examples=[p.decode() for p in sorted(remaining)[:12]],method='Joined SFT reference paths to ordinary files recorded in archive tables. No image decoding.')
    put(D/'sft_frame_coverage.json',results)
    print(json.dumps(results,indent=2))
if __name__=='__main__': (collect if sys.argv[1]=='collect' else verify)()
