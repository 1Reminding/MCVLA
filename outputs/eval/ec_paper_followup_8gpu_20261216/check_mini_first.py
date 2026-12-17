"""Read-only Mini audit. Compare real first batches against all three original policies."""
from collections import Counter
from itertools import islice
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0, str(root/'scripts/eval'))
import ec_mini as mini
from ec_all import sha, stamp, request_seed, signature, require
from ec_robust_worker import verify_initial

prior=root/'outputs/eval/ec_mcu_mini_20261213'
current=root/'outputs/eval/ec_mcu_mini_extra_20261215'
read=lambda p: json.loads(p.read_text())
def records(f):
    with f.open() as h:
        for line in h:
            if not line.endswith('\n'):
                break
            yield json.loads(line)

def audit(model):
    test=model in ('GROW','ec1','ecL')
    base=prior if test else current
    receipt=read(here/'preflight_inputs.json')
    plan=read(base/'preparation/plan.json')
    require(plan==dict(read(prior/'preparation/plan.json'),models=plan['models']), 'Changed Mini plan')
    require(signature(plan['trials'])==receipt['mini_trials'], 'Wrong trial digest')
    folder=base/'mini'/model
    start=read(folder/'start.json')
    verify=read(base/'preparation/models.json')['models'][model]
    require(start['checkpoint']==verify['path']==str(mini.MODELS[model]),'Checkpoint identity')
    require(test or receipt['models'][model]==verify['weights'],'Checkpoint digest')
    require(start['plan']==sha(base/'preparation/plan.json'),'Engine plan changed')
    require((folder/'first_batch.json').is_file(),'Awaiting first 64 completions')
    metrics=Counter()
    changes=Counter()
    trials_seen=set()
    for rank in range(8):
        path=folder/f'worker{rank}'
        engine=read(path/'engine.json')
        require(engine['model']==model and engine['gpu']==rank and engine['plan_sha256']==start['plan'],'Wrong rank/plan')
        first=plan['trials'][rank::8][:8]
        trials={t['trial_id']:t for t in first}
        trials_seen.update(trials)
        result=list(islice(records(path/'results.jsonl'),8))
        require([r['trial_id'] for r in result]==list(trials),'Wrong terminal IDs')
        inits={}
        for r in records(path/'initializations.jsonl'):
            key=r['trial_id']
            if key not in trials: break
            verify_initial(trials[key],r['info'])
            inits[key]=r['info']
        require(set(inits)==set(trials),'Incomplete starts')
        prompts={}
        calls=Counter()
        for r in records(path/'requests.jsonl'):
            key=r['trial_id']
            if key not in trials:break
            if r['turn']==0:
                calls[key]=0
                prompts[key]=r
            require(r['turn']==calls[key] and r['sampling_seed']==request_seed(trials[key],calls[key])
                and r['image_size']==[640,360] and 0<len(r['output_token_ids'])<=1024
                and len(r['prompt_token_ids'])>0, 'Request mismatch '+key)
            calls[key]+=1
            metrics['checked_requests']+=1
        for r in result:
            tid=r['trial_id']
            t=trials[tid]
            require(r['model_id']==model and r['task']==t['task_name'] and r['suite']=='mini'
                    and all(r[k]==t[k] for k in ['reset_seed','inference_seed','record_id',
                                'trial_index','repeat_index','report_group','report_category']), 'Bad task or seed')
            mini.terminal(t,r['final_info'])
            require(r['success']==bool(r['final_info']['won']) and r['environment_action_steps']==r['final_info']['step_count'],'Score mismatch')
            if r['status']=='complete':
                require(calls[tid]==r['inference_calls']>0,'Request count discrepancy')
                metrics['valid']+=1
            else:
                require(r['status']=='invalid' and r['final_info']['eval_invalid'],'Unexpected status')
                metrics['invalid']+=1
            metrics['retries']+=r['attempt_count']-1
            metrics['invalid_actions']+=r['invalid_action_calls']
            metrics['successes']+=int(r['success'])
        for label in ('GROW','ec1','ecL'):
            old=prior/'mini'/label/f'worker{rank}'
            reference=read(old/'engine.json')['options']
            require(engine['options']==dict(reference,model=start['checkpoint']),'Engine drift')
            metrics['engine_matches']+=1
            oldinit={x['trial_id']:x['info'] for x in islice(records(old/'initializations.jsonl'),8)}
            firstcalls={x['trial_id']:x for x in islice(records(old/'requests.jsonl'),8) if x['turn']==0}
            require(set(firstcalls)==set(trials)==set(oldinit),'Original trials not available')
            for key,item in inits.items():
                if item.get('infra_error'):continue
                require(all(item[k]==oldinit[key][k] for k in ('effective_reset_seed','callback_rng_seed','task_config_sha256',
                            'requested_init_summary','task_description','task_name')), 'Prior-task drift '+key)
                require(all(prompts[key][k]==firstcalls[key][k] for k in ('sampling_seed','image_size','prompt_sha256','prompt_token_ids')), 'Reference request mismatch '+key)
                metrics['paired_inputs']+=1
                for k,v in item['initial_state'].items():
                    if oldinit[key]['initial_state'][k]!=v:changes[k]+=1
                metrics['identical_initial_state']+=int(item['initial_state_sha256']==oldinit[key]['initial_state_sha256'])
    require(len(trials_seen)==64 and metrics['valid']+metrics['invalid']==64, 'Missing trials')
    return dict(utc=stamp(),model=model,reference_test=test,workers=8,
                trials=len(trials_seen),checkpoint=start['checkpoint'],weights_sha=verify['weights'],
                plan_sha=start['plan'],metrics=dict(metrics),initial_field_differences=dict(changes),
                provisional=True)
if __name__=='__main__':
    a=audit(sys.argv[1])
    print(json.dumps(a,indent=2))
    if not a['reference_test'] and '--save' in sys.argv[2:]:
        with (here/(a['model']+'_first64.json')).open('x') as h:
            json.dump(a,h,indent=2);h.write('\n')

