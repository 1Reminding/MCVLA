from pathlib import Path
import json,sys,os
from collections import Counter,defaultdict
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
import ec_all as ec
os.chdir(ec.OPENHA)
from mcvla.rl.grow_io import get_decoder
decode=get_decoder()
byid=defaultdict(dict)
expected={}
observed=Counter()
samples=json.loads((out/'decode_sample.json').read_text())
cache={}
for m,total,k,idx,txt in samples:
 if txt not in cache:
  actions,ok=decode(txt)
  assert ok and 1<=len(actions)<=4
  cache[txt]=len(actions)
 observed[cache[txt]]+=1
 if total:
  byid[m,k][idx]=cache[txt]
  expected[m,k]=total
cases=[]
for (m,k),mapping in byid.items():
 lengths=[mapping[i] for i in range(len(mapping))]
 assert sum(lengths[:-1])<expected[m,k]<=sum(lengths)
 cases.append(dict(model=m,id=k,inference_calls=len(mapping),actions_predicted=sum(lengths),decoded_lengths=dict(Counter(lengths)),ticks=expected[m,k]))
print('cases',len(cases), 'distrib',dict(observed),'checked',len(samples),flush=True)
print([(r['model'],r['inference_calls'],r['actions_predicted'],r['ticks']) for r in cases])
assert len(cases)==7
ec.write(out/'decode_check.json',dict(verified=True,short_or_exceptional_counts=observed,cases=cases))

