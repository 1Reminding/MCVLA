"""Inspect only the first 64 pre-assigned trials, including all calls for completed trials."""
from pathlib import Path
import json,hashlib,collections,itertools,sys,datetime
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
import ec_all_e4L as e
base=e.BASE
ext=e.OUT
read=e.read
plan=read(e.PLAN)
arms=['e4L','e4','ec0','ecL']
compared=matching=finished=valid=tries=bad=nc=0
seen=collections.Counter()
def rows(path,end=None):
    with path.open() as h:
        for raw in itertools.islice(h,end):
            if raw.endswith('\n'):yield json.loads(raw)
for rank in range(8):
    expected=plan['trials'][rank::8][:8]
    ids={t['trial_id']:t for t in expected}
    requests={};states={}
    for m in arms:
        d=base/m/f'worker{rank}'
        init={};req={}
        for z in rows(d/'initializations.jsonl'):
            k=z['trial_id']
            if k in ids and k not in init:
                p=z['info']
                e.ec.init_accept(ids[k],p)
                assert p['effective_reset_seed']==ids[k]['reset_seed']
                init[k]=p
                if len(init)==8:break
        for a in rows(d/'requests.jsonl'):
            k=a['trial_id']
            if k in ids and k not in req and a['turn']==0:
                e.check_request(a,ids[k])
                req[k]=[a[s] for s in ['sampling_seed','prompt_sha256','prompt_token_ids','image_size']]
                if len(req)==8:break
        assert set(init)==set(req)==set(ids),(m,rank,len(init),len(req))
        states[m]=init;requests[m]=req
    for m in arms[1:]:
        for k in ids:
            assert requests[m][k]==requests['e4L'][k]
            p,r=states[m][k],states['e4L'][k]
            for c in ['effective_reset_seed','task_config_sha256','requested_init_summary','terminal_protocol_version']:
                assert p[c]==r[c],(k,c)
            compared+=1
            matching+=p['initial_state_sha256']==r['initial_state_sha256']
            for tag in r['initial_state']:
                if p['initial_state'][tag]!=r['initial_state'][tag]:seen[tag]+=1
    child=base/'e4L'/f'worker{rank}'
    results=list(rows(child/'results.jsonl',8))
    done={z['trial_id']:z for z in results}
    assert len(results)==len(done) and set(done)<=set(ids)
    per=collections.Counter()
    for a in rows(child/'requests.jsonl'):
        if a['trial_id'] not in ids:continue
        e.check_request(a,ids[a['trial_id']])
        nc+=1
        per[a['trial_id'],a['attempt']]+=1
    for k,r in done.items():
        assert r['model_id']=='e4L' and r['trial_index']==ids[k]['trial_index']
        e.ec.terminal_accept(ids[k],r['final_info'])
        finished+=1
        valid+=int(r['status']=='complete')
        tries+=r['attempt_count']-1
        bad+=r['invalid_action_calls']
        if r['attempt_count']==1:assert per[k,0]==r['inference_calls']
receipt=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model='e4L',peers=arms[1:],workers=8,expected=64,
             first_requests_matched=compared,identical_initial_states=matching,field_mismatch=dict(seen),requests_checked=nc,
             completed=finished,valid=valid,retries=tries,invalid_action_calls=bad,plan_sha256=e.sha(e.PLAN))
print(receipt)
if finished==64 and (ext/'first_batch_acceptance.json').is_file():
    assert read(ext/'first_batch_acceptance.json')['accepted']
    (out/'all_first64.json').write_text(json.dumps(receipt,indent=2))

