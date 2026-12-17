"""Independent paired MineDojo-300 audit. Run in the project environment."""
from pathlib import Path
import os,sys,json,csv,hashlib
from collections import Counter,defaultdict
from itertools import combinations
from datetime import datetime,timezone
out=Path(__file__).resolve().parent
root=out.parents[2]
prior=root/'outputs/eval/ec_minedojo300_20261214r1'
extra=root/'outputs/eval/ec_minedojo300_extra_20261215r1'
sys.path.insert(0,str(root/'scripts/eval'))
models=['GROW','e4','e4b','ec0','ec1','ecL']
baseline=['GROW','ec1','ecL']
def source(m):
    return (prior if m in baseline else extra)/'minedojo300'/m
def load(p):return json.loads(p.read_text())
def save(name,data):
    (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
plan=load(extra/'preparation/plan.json')
ref=load(extra/'minedojo300/analysis.json')

import math
from concurrent.futures import ThreadPoolExecutor
def part(rank):
    per_model={}
    prompts=defaultdict(set)
    turns=plan['trials'][rank::8]
    controlled={t['trial_id']:t for t in turns}
    for m in models:
        d=source(m)/f'worker{rank}'
        n,finish=Counter(),Counter()
        h=hashlib.sha256()
        with (d/'requests.jsonl').open('rb') as f:
            for line in f:
                r=json.loads(line)
                k=r['trial_id']
                t=controlled[k]
                assert r['attempt']==0 and r['turn']==n[k]
                assert r['sampling_seed']==t['inference_seed']+2394*n[k]
                assert r['image_size']==[640,360] and 0<len(r['output_token_ids'])<=1024 and r['prompt_token_ids']
                prompts[k].add(r['prompt_sha256'])
                finish[r['finish_reason']]+=1
                h.update(line)
                n[k]+=1
        rr={v['trial_id']:v['inference_calls'] for v in map(json.loads,(d/'results.jsonl').open())}
        assert n==rr and set(rr)==set(controlled)
        digest=h.hexdigest()
        if m in baseline:
            audit=load(root/'outputs/analysis/ec_minedojo_final_20261215T0323Z/requests_audit.json')
            assert digest==audit['workers'][rank]['checks'][m]['request_digest']
        per_model[m]=dict(requests=sum(n.values()),sha256=digest,finish_reasons=finish)
    assert len(prompts)==len(turns) and all(len(p)==1 for p in prompts.values())
    return dict(rank=rank,trials=len(turns),models=per_model)
with ThreadPoolExecutor(3) as pool:
    workers=list(pool.map(part,range(8)))
counts={m:sum(w['models'][m]['requests'] for w in workers) for m in models}
print('verified',counts,sum(counts.values()))
save('request_checks.json',dict(requests=counts,all=sum(counts.values()),matched_prompts=900,workers=workers))

