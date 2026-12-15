"""Check live model inputs and reset identity. Uses no GPU."""
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import os,sys,json
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
sys.argv=['audit','minedojo300']
import ec_benchmark_queue as q
new=root/'outputs/eval/ec_minedojo300_20261214r1'
folder=new/'remainder'/q.NAME/'GROW'
plan=q.load_plan()
rec=q.read(new/'recovery.json')
assert q.sha(q.PLAN)==rec['plan_sha256']
from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained(q.MODELS['GROW'],trust_remote_code=True)
os.chdir(q.ec.OPENHA)
report=[]
for rank,skip in enumerate(rec['skips']):
 w=folder/f'worker{rank}'
 engine=q.read(w/'engine.json')
 assert engine['options']==q.read(q.OUT/q.NAME/'GROW'/f'worker{rank}'/'engine.json')['options']
 assert engine['plan_sha256']==rec['plan_sha256'] and engine['gpu']==rank
 tt=plan['trials'][rank::8][skip:skip+8]
 init=q.prefix(w/'initializations.jsonl',8)
 req=q.prefix(w/'requests.jsonl',8)
 assert len(tt)==len(init)==len(req)==8
 for t,i,r in zip(tt,init,req):
  assert r['trial_id']==i['trial_id']==t['trial_id'] and r['turn']==0
  assert r['sampling_seed']==t['inference_seed'] and r['image_size']==[640,360]
  q.suite.verify_initial(t,i['info'])
  assert i['info']['rgb_std']>0 and not i['info'].get('infra_error')
  item=q.ec.policy_input(tokenizer,t['instruction'],np.zeros((360,640,3),dtype='uint8'))
  h=q.ec.signature(item['prompt'])
  assert h==r['prompt_sha256']
  report.append(dict(gpu=rank,task=t['task_name'],id=t['trial_id'],prompt=h,
    rgb_std=i['info']['rgb_std'],seed=t['inference_seed'],configuration=t['plan_sha256']))
print('Verified engine and prompt on all',len(report),'starts. RGB std',min(s['rgb_std'] for s in report),max(s['rgb_std'] for s in report))
q.write(out/'startup_verification.json',dict(utc=datetime.now(timezone.utc).isoformat(),checks=report))

