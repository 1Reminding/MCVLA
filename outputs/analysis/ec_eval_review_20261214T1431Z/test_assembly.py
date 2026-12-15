"""Test resume coverage and merge assembly using synthetic results in an isolated temp directory."""
import sys, tempfile,json,shutil
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'scripts/eval'))
sys.argv=['test','minedojo300']
import ec_dojo_resume as resume
q=resume.q
plan=q.load_plan()
rec=resume.check_inputs()
with tempfile.TemporaryDirectory(prefix="ec_merge_test_") as temp:
    td=Path(temp)
    resume.OUT=td/'run'
    resume.SEG=td/'segments'
    dest=resume.OUT/q.NAME/'GROW'
    dest.mkdir(parents=True)
    seg=resume.SEG/q.NAME/'GROW'
    for rank,n in enumerate(rec['skips']):
        name=f'worker{rank}'
        s=seg/name
        s.mkdir(parents=True)
        shutil.copyfile(resume.OLD/name/'engine.json',s/'engine.json')
        subset=resume.allocation(plan,rec['skips'],rank)['trials'][rank::8]
        with (s/'results.jsonl').open('x') as stream:
            for t in subset:
                # Explicitly synthetic invalid outcomes, never written to the project run.
                st=dict(t,model_id='GROW',suite=q.NAME,task=t['task_name'],status='invalid',success=False,
                        environment_action_steps=0,attempt_count=2,final_info=dict(
                          eval_retry_count=1,eval_invalid=True,error_reason='unit_test_only',infra_error=True,
                          won=False,step_count=0,terminal_reason='infra_error'))
                stream.write(json.dumps(st)+'\n')
        for name2 in ('requests.jsonl','initializations.jsonl'):
            (s/name2).write_text('')
        q.write(s/'complete.json',dict(episodes=len(subset),plan_sha256=q.sha(q.PLAN),
            results_sha256=q.sha(s/'results.jsonl'),init_sha256=q.sha(s/'initializations.jsonl')))
    for name in ('startup.json','first_batch.json'):
        (seg/name).write_text('{}')
    rows=resume.combine(plan,rec)
    assert set(rows)=={t['trial_id'] for t in plan['trials']}
    expected={tid for tid,r in rows.items() if r['status']=='complete'}
    assert len(expected)==496 and set(rows)-expected==set(rec['remainder_ids'])
    count=0
    for p in dest.glob('worker?/requests.jsonl'):
        for line in p.open():
            assert json.loads(line)['trial_id'] in expected
            count+=1
    assert count==89840
q.write(out/'assembly_test.json',dict(utc=q.ec.stamp(),is_test=True,retained=496,synthetic_placeholders=404,
                                       total_keys=len(rows),verified_original_requests=count,
                                       uncommitted_old_requests_included=0))
print('Merge simulation OK. Original inputs unchanged.')

