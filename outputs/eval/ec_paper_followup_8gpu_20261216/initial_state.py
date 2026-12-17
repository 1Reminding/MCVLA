"""Count initial-state differences separately from protocol/seed agreement on Mini."""
import sys,json,itertools,math
from pathlib import Path
from collections import Counter
dest=Path(__file__).resolve().parent
base=dest.parents[2]/'outputs/eval'
old=base/'ec_mcu_mini_20261213'
extra=base/'ec_mcu_mini_extra_20261215'
roster=['GROW','ec1','ecL']+sys.argv[1:]
plan=json.loads((old/'preparation/plan.json').read_text())
byid={t['trial_id']:t for t in plan['trials'][:64]}

def load(m):
    out={}
    for i in range(8):
        path=(old if m in roster[:3] else extra)/'mini'/m/f'worker{i}/initializations.jsonl'
        with path.open() as f:
            for line in f:
                if not line.endswith('\n'):break
                r=json.loads(line)
                if r['trial_id'] not in byid:break
                item=r['info']
                t=byid[r['trial_id']]
                if item.get('infra_error'):continue
                assert t['trial_index']%8==i and item['paired_init'] and item['effective_reset_seed']==item['callback_rng_seed']==t['reset_seed']
                assert item['task_config_sha256']==t['expected_task_config_sha256']
                assert item['requested_init_summary']==t['expected_init_summary']
                out[r['trial_id']]=item
    assert len(out)==64,(m,len(out))
    return out

rows={m:load(m) for m in roster}
results=[]
for a,b in itertools.combinations(roster,2):
    change=Counter()
    distance=[]
    for k in byid:
        x,y=rows[a][k],rows[b][k]
        assert all(x[f]==y[f] for f in ('effective_reset_seed','task_config_sha256','task_name','requested_init_summary','callback_rng_seed','task_description'))
        s,t=x['initial_state'],y['initial_state']
        assert set(s)==set(t)
        change['any']+=int(x['initial_state_sha256']!=y['initial_state_sha256'])
        for f in s:
            if f!='player_pos':change[f]+=int(s[f]!=t[f])
        v,w=s['player_pos'],t['player_pos']
        for f in v:change[f]+=int(v[f]!=w[f])
        distance.append(math.sqrt(sum((w[c]-v[c])**2 for c in 'xyz')))
    results.append(dict(models=[a,b],n=len(distance),different_fields=dict(change),max_position_delta_blocks=max(distance)))
print(json.dumps(results,indent=2))
if len(roster)>3:
    f=dest/('initial_state_'+'_'.join(roster[3:])+'.json')
    with f.open('x') as fp:
        json.dump(results,fp,indent=2)

