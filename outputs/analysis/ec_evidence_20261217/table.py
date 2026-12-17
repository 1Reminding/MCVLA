"""Collect frozen suite results and verify them against the independent paired recomputation."""
from pathlib import Path
import csv,json
out=Path(__file__).resolve().parent
root=out.parents[2]
mc=out.parent/'ec_eval_review_20261214T1431Z'
md=out.parent/'ec_minedojo_six_20261215T1101Z'
audit=out.parent/'ec_paper_audit_20261215'
mini=out/'mini_six'
read=lambda p:json.loads(p.read_text())
def rows(f):
    with f.open() as h:return list(csv.DictReader(h))
def save(name,allrows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
r=read(root/'outputs/rl_runs/_launch/ec_remaining_20261210/final/paper_metrics.json')
D={}
for m,a in r['models'].items():
    key='e4bF' if m=='ebf' else m
    for s,k in [('dev137','unseen'),('train138','trained')]:
        D[key,s]=100*a[k]['benchmark_weighted']['ASR']
for x in rows(mc/'metrics.csv'):
    if x['cohort'] in ['zero','hard']:D[x['model'],x['cohort']]=float(x['macro'])
for x in rows(md/'models.csv'):
    if x['group']=='overall':D[x['model'],'MineDojo']=float(x['asr'])
for x in rows(mini/'summary.csv'):
    if x['subset']=='all':D[x['method'],'mini']=float(x['asr'])
seven=[x for x in rows(out/'final/all_scores.csv') if x['cohort']=='all7']
assert len(seven)==9
for x in seven:
    m=x['model']
    if m=='e4L':
        D[m,'zero']=float(x['macro'])
    else:
        assert abs(D[m,'zero']-float(x['macro']))<1e-7
suites=['dev137','zero','hard','mini','MineDojo']
for k in ['dev137','train138']+suites[1:]:
    for t,a,b in [('RL150','e4','e4b'),('EC150','ec0','ec1')]:
        avg=(D[a,k]+D[b,k])/2
        assert abs(D.get((t,k),avg)-avg)<1.e-7
        D[t,k]=avg
models=['GROW','e4','e4b','ec0','ec1','RL150','EC150','ecL','e4L','eor','e4bF','e4c']
tab=[dict(model=m,**{k:D.get((m,k),'') for k in suites+['train138']}) for m in models]
save('scores.csv',tab)
mcint=read(mc/'paired_intervals.json')['tests']
A=rows(audit/'reliability.csv')[0]
ci={'dev137':(float(A['lo']),float(A['hi']))}
for k in ['zero','hard']:ci[k]=mcint[k]['EC150-RL150']['macro'][1:]
M=next(t for t in rows(md/'contrasts.csv') if t['group']=='overall' and t['contrast']=='EC150-RL150')
ci['MineDojo']=float(M['ci_lower']),float(M['ci_upper'])
v=next(t for t in rows(mini/'contrasts.csv') if t['metric']=='asr' and t['subset']=='all' and t['contrast']=='EC150-RL150')
ci['mini']=float(v['low']),float(v['high'])
s=[]
for k in suites:
    a,b=D['RL150',k],D['EC150',k]
    d0=D['ec0',k]-D['e4',k]
    d1=D['ec1',k]-D['e4b',k]
    assert abs((b-a)-(d0+d1)/2)<1e-7
    x=next(t for t in rows(out/'budget_check.csv') if t['suite']==k)
    assert abs(float(x['RL'])-a)<1.e-6 and abs(float(x['EC'])-b)<1.e-6
    s.append(dict(suite=k,RL=a,EC=b,seq0=d0,seq1=d1,delta=b-a,low=ci[k][0],high=ci[k][1]))
save('primary.csv',s)
print('\n'.join('| '+' | '.join(f'{x:.2f}' if isinstance(x,float) else x or '—' for x in t.values())+' |' for t in tab+s))

