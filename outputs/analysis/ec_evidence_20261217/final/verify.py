"""Verify signed input schedules, six-model Mini and all seven MCU All histories. No changes to inputs."""
from pathlib import Path
import sys, csv, json, hashlib
out=Path(__file__).resolve().parent
root=out.parents[3]
sys.path.insert(0,str(root/'scripts/eval'))
import ec_all_e4L as a
read=a.read
mini=a.BASE.parent/'ec_mcu_mini_extra_20261215'
rec=a.BASE.parent/'ec_paper_resume_20261217'
origin=read(a.OUT/'complete.json')
assert origin['analysis_sha256']==a.sha(a.OUT/'analysis.json') and origin['plan_sha256']==a.sha(a.PLAN)
assert read(mini/'complete.json')['analysis_sha256']==a.sha(mini/'mini/analysis.json')
plan=read(a.PLAN)
reported=read(a.OUT/'analysis.json')
assert origin['scheduled']==origin['completed']==2394 and list(origin['children'].values())==[0]*8
assert read(rec/'complete.json')['scheduled']==3294
assert read(rec/'all_e4L_done.json')['completion']==origin and (rec/'all_e4L_guard_restored.json').is_file()
assert read(rec/'mini_done.json')['completion']==read(mini/'complete.json')
data=a.old_data(plan)
data['e4L']=a.rows_for(a.BASE,plan,'e4L',zero=True)
four,mask4=a.metrics.common_cohort({m:data[m] for m in a.ARMS})
seven,mask7=a.metrics.common_cohort(data)
assert mask4==reported['exclusions'] and mask7==reported['seven_model_supplement']['exclusions']
assert mask4['union_trials']==0 and mask7['union_trials']==1
s4=a.table(four)
s7=a.table(seven)
assert all(abs(s['macro_ASR']-reported['models'][m]['macro_ASR'])<1e-9 for m,s in s4.items())
assert all(abs(s['macro_ASR']-reported['seven_model_supplement']['models'][m]['macro_ASR'])<1e-9 for m,s in s7.items())
req=a.verify_requests(plan,data['e4L'])
assert req==reported['requests_checked']
print('verified',req,mask4,mask7)
outcome=[]
for name,table in [('all4',s4),('all7',s7)]:
    for m,q in table.items():
        values={cat: 100*q['groups'][cat]['ASR'] for cat in ('collection','gui','combat')} if 'groups' in q else {}
        outcome.append(dict(cohort=name,model=m,macro=100*q['macro_ASR'],**values))
with (out/'all_scores.csv').open('w') as h:
    w=csv.DictWriter(h,fieldnames=list(outcome[0]))
    w.writeheader()
    w.writerows(outcome)
audit=dict(plan_sha=origin['plan_sha256'],all_sha=origin['analysis_sha256'],mini_sha=read(mini/'complete.json')['analysis_sha256'],new_episodes=3294,
           mini_combined=read(mini/'complete.json')['combined'],requests_e4L=req,mask4=mask4,mask7=mask7,
           retry_episodes=reported['retry_episodes'],invalid_actions=reported['invalid_actions'],
           ended=origin['utc'],guard_resumed=read(rec/'all_e4L_guard_restored.json')['utc'])
(out/'check.json').write_text(json.dumps(audit,indent=2))
print(audit)

