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

import numpy as np
rs=list(csv.DictReader((out/'task_hits.csv').open()))
delta={r['task']:int(r['EC_net_hits_out_of_6']) for r in rs}
rng=np.random.default_rng(20261215)
info={}
tot=np.zeros(10000)
for group,weight in [('combat',2/3),('harvest',1/3)]:
    by_goal=defaultdict(set)
    for t in plan['trials']:
        if t['report_group']==group:
            by_goal[tuple(sorted(t['goal']['objects']))].add(t['task_name'])
    x=np.array([[sum(delta[t] for t in tasks),len(tasks)] for _,tasks in sorted(by_goal.items())])
    assert x[:,1].sum()==round(300*weight)
    draw=x[rng.integers(0,len(x),size=(10000,len(x)))].sum(1)
    rates=100*draw[:,0]/(draw[:,1]*6)
    tot+=weight*rates
    loo=x.sum(0)-x
    d=100*loo[:,0]/(loo[:,1]*6)
    info[group]=dict(goal_sets=len(x),net_wtl=[int((x[:,0]>0).sum()),int((x[:,0]==0).sum()),int((x[:,0]<0).sum())],
                      ci95=np.quantile(rates,[.025,.975]).tolist(),leave_one_goal_out=[d.min(),d.max()])
info['fixed_2_to_1_ci']=np.quantile(tot,[.025,.975]).tolist()
print(info)
save('goal_sensitivity.json',info)

