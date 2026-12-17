from pathlib import Path
import csv, json, collections, itertools, sys
D=Path(__file__).resolve().parent
R=D.parents[2]
runs=R/'outputs/rl_runs'
def write(file,rows):
    with open(D/file,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(file):
    with open(D/file,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load(names):
    xs={}
    for name in names:
        for q in map(json.loads,(runs/name/'episodes.jsonl').open()):
            if q['split']!='train': continue
            k=(q['round'],q['env_id'])
            assert k not in xs
            xs[k]=q
    return xs
def seq(s):
    if not s:return ''
    return ' '.join(f'{k}/{len(list(g))}' for k,g in itertools.groupby(s))
def make():
    a=load(['e4b']);b=load(['ec1s'+str(i) for i in range(1,7)])
    assert set(a)==set(b)
    rows=[]
    for (r,e),x in sorted(a.items()):
        y=b[r,e]
        assert all(x[k]==y[k] for k in ['task','seed','train_seq','fam','group_id'])
        d=x['task'].replace(':','__')+f"_r{r:04d}_e{e:04d}_s{x['seed']}"
        ck=['task_config_sha256','effective_reset_seed','initial_state_sha256']
        match=all(x.get(k)!=None and x.get(k)==y.get(k) for k in ck)
        valid=not any(q[k] for q in [x,y] for k in ['excluded_from_update','infra_error','eval_invalid','hinted','steps_lower_bound'])
        p=dict(id=f'{r:03d}-{e:02d}',task=x['task'],family=x['fam'],rnd=r,env=e,seed=x['seed'],match=int(match),valid=int(valid),prior_EC=r//25,outcome=str(int(x['won']))+str(int(y['won'])),rl=x['steps'],ec=y['steps'],diff=x['steps']-y['steps'],rl_end=x['terminal_reason'],ec_end=y['terminal_reason'],folder=d)
        for t,q in [('a',x),('b',y)]:
            p[t]=seq(q.get('ms'))
            p[t+'wrong']=(q.get('stage') or {}).get('diag',{}).get('frac_wrong_station','')
        rows.append(p)
    write('work/pairs.csv',rows)
    good=[q for q in rows if q['match'] and q['valid'] and q['prior_EC']]
    print(len(rows),len(good),collections.Counter((q['family'],q['outcome']) for q in good))
    for fam in ['smelt','craft','mine','kill']:
        print(fam)
        for c in ['01','11','10','00']:
            tmp=[q for q in good if q['outcome']==c and q['family']==fam and q['rnd']>=75]
            if fam=='smelt' and c=='01':tmp.sort(key=lambda x:(-float(x['awrong'] or 0),x['ec']))
            elif c=='11':tmp.sort(key=lambda x:-x['diff'])
            print(c,len(tmp),' '.join('%s=%s/%d/%d'%(q['id'],q['task'].split(':')[-1],q['rl'],q['ec']) for q in tmp[:(16 if c in ['01','11'] else 6)]))
def getpairs():return {p['id']:p for p in read('work/pairs.csv')}
def src(p,arm):return runs/('e4b_frames' if arm=='rl' else 'ec1_frames')/p['folder']
def meta(p,arm):return json.load(open(src(p,arm)/'meta.json'))
if __name__=='__main__':make()

