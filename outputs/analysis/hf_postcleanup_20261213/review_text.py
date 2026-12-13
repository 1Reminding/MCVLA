"""Review static code and small text records. Never print credentials or matching lines."""
import collections,csv,json,hashlib,re,os,time
from pathlib import Path
from measure_trees import P,D,put,now
tests={
 'token_hf':re.compile(rb'\bhf_[A-Za-z0-9]{28,}\b'),
 'token_other':re.compile(rb'\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{30,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16})\b'),
 'private_key':re.compile(rb'-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----'),
 'credential_url':re.compile(rb'https?://[^/\s:@\x22\x27]{1,80}:[^/\s@\x22\x27]{6,120}@'),
 'authorization':re.compile(rb'(?i)authorization[\x22\x27 ]{0,3}[:=][\x22\x27 ]{0,3}bearer[ ]+[a-z0-9_.=+-]{25,}'),
 'explicit_key':re.compile(rb'(?im)(?:api[_-]?key|hf[_-]?token|access[_-]?token|secret[_-]?key)[\x22\x27 ]{0,3}[:=][\x22\x27 ]{0,3}[a-z0-9_-]{25,}')
}
rows=list(csv.DictReader((D/'files_now.tsv').open(),delimiter='\t'))
scope=[]; hits=[]; changed=[]; start=time.monotonic(); size=0
for r in rows:
    s=r['source'];p=P/s;n=int(r['bytes'])
    if not (r['category']=='code_docs' or (p.suffix in ('.py','.txt','.sh','.yaml','.yml','.json','.md','.cfg','.conf','.ini','.ipynb','.toml','.html','.tsv','.csv','.log','.jsonl','.diff') and n<=2000000)):continue
    if p.name in ['tokenizer.json','vocab.json','merges.txt']:continue
    raw=p.read_bytes();size+=n
    if n!=len(raw) or p.stat().st_mtime_ns!=int(r['mtime_ns']):changed.append(s)
    for key,pattern in tests.items():
        if pattern.search(raw):hits.append([s,key])
    scope.append((s,hashlib.sha256(raw).hexdigest()))
    delay=size/(20*1024**2)-(time.monotonic()-start)
    if delay>.06:time.sleep(delay)
with (D/'static_text_sha256.tsv').open('w',newline='') as f:
    w=csv.writer(f,delimiter='\t',lineterminator='\n')
    w.writerow(('source','sha256'));w.writerows(scope)
obj=dict(observed_utc=now(),files_scanned=len(scope),bytes_scanned=size,flagged_files_and_types=hits,changed_while_reading=changed,limits='Static project files and direct text records up to 2,000,000 bytes. Filename exclusions and pattern matches are a preliminary check only. Large logs, archived members and binary payloads are not cleared for publication.')
put(D/'static_text_review.json',obj)
print(json.dumps(obj,ensure_ascii=False)[:900])
