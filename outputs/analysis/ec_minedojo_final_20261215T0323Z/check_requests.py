import os,json,csv,sys,hashlib,time
from collections import Counter,defaultdict
from pathlib import Path
out=Path(__file__).resolve().parent
project=out.parents[2]
base=project/'outputs/eval'
sys.path.insert(0,str(project/'scripts/eval'))
root=base/'ec_minedojo300_20261214r1'
old=base/'ec_minedojo300_20261213'
folder=root/'minedojo300'
models=['GROW','ec1','ecL']
def read(p):return json.loads(p.read_text())
plan=read(old/'preparation/plan.json')
rep=read(folder/'analysis.json')

def save_table(filepath,rows):
 with (out/filepath).open('w',newline='') as f:
  w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
  w.writeheader()
  w.writerows(rows)
def dump(name,data):
 (out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

from concurrent.futures import ThreadPoolExecutor
import math,itertools
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(rank):
 rows={};positions=defaultdict(list)
 for m in models:
  w=folder/m/f'worker{rank}'
  trials=plan['trials'][rank::8]
  tt={t['trial_id']:t for t in trials}
  expected={}; special={}; flagged=[]; finish=Counter(); sizes=Counter()
  for line in (w/'results.jsonl').open():
   r=json.loads(line)
   assert r['inference_calls']<=r['environment_action_steps']<=4*r['inference_calls']
   if r['inference_calls']!=(r['environment_action_steps']+3)//4: special[r['trial_id']]=r['environment_action_steps']
   expected[r['trial_id']]=r['inference_calls']
   pos=r['final_info']['initial']['initial_state']['player_pos']
   positions[r['trial_id']].append([pos['x'],pos['y'],pos['z']])
  calls=Counter()
  ps={}
  h=hashlib.sha256()
  with (w/'requests.jsonl').open('rb') as f:
   for ln in f:
    r=json.loads(ln)
    k=r['trial_id']; t=tt[k]
    assert calls[k]==r['turn'] and r['attempt']==0
    assert r['sampling_seed']==t['inference_seed']+2394*calls[k] and r['image_size']==[640,360]
    assert r['prompt_token_ids'] and 1<=len(r['output_token_ids'])<=1024
    if k not in ps:ps[k]=r['prompt_sha256']
    assert ps[k]==r['prompt_sha256']
    finish[r["finish_reason"]]+=1
    sizes[len(r['output_token_ids'])]+=1
    if k in special or r['output_text'].count('<|reserved_special_token_179|>')!=4:
     flagged.append((k,r['turn'],r['output_text']))
    h.update(ln)
    calls[k]+=1
  assert calls==expected
  if m=='GROW':assert h.hexdigest()==read(w/'complete.json')['requests_sha256']
  rows[m]=dict(count=sum(calls.values()),flagged=flagged,special=special,finish_reasons=dict(finish),output_lengths=dict(sizes),prompt_hashes=ps,request_digest=h.hexdigest())
 assert rows['GROW']['prompt_hashes']==rows['ec1']['prompt_hashes']==rows['ecL']['prompt_hashes']
 max_dist=max(math.dist(a,b) for vals in positions.values() for a,b in itertools.combinations(vals,2))
 for m in models:del rows[m]['prompt_hashes']
 return dict(rank=rank,checks=rows,max_initial_distance=max_dist)
with ThreadPoolExecutor(3) as pool:
 results=list(pool.map(check,range(8)))
decode=[]
for s in results:
 for m,meta in s['checks'].items():
  decode.extend([[m,meta['special'].get(key,0),key,idx,txt] for key,idx,txt in meta.pop('flagged')])
print(len(decode),'extra decoder requests',flush=True)
dump('decode_sample.json',decode)
cert=dict(workers=results,max_initial_distance=max(row['max_initial_distance'] for row in results),
          requests={m:sum(row['checks'][m]['count'] for row in results) for m in models},
          trial_prompts_consistent=900)
print(cert['requests'],cert['max_initial_distance'])
dump('requests_audit.json',cert)

