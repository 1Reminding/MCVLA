"""GameWAM MCU Mini on the project's frozen OpenHA zero protocol."""
from collections import Counter, defaultdict
import csv
import os
import random
from pathlib import Path
import sys

from ec_robust_plan import ROOT, MODELS, base, ec, sha, read, require, write
from ec_robust_worker import verify_initial
from ec_robust_report import table, metrics

SELECTED = ['GROW','ec1','ecL']

SUITE = 'mini'
OUT = ROOT / 'outputs/eval/ec_mcu_mini_20261213'
PRE = OUT / 'preparation'
AUDIT = ROOT / 'outputs/analysis/ec_benchmark_audit_20261213'
PRIOR = ROOT / 'outputs/eval/ec_robust_20261213'
COUNT, LIMIT = 300, 600


def compile_plan():
    import numpy as np
    from mcvla.rl.paired_init import jsonable, requested_summary, signature
    from openagents.envs.tasks.task_manager import gen_task_config

    zero = base.frozen_check()
    require(zero['manifest_sha256'] == sha(ec.MANIFEST) and ec.N_TRIALS == 2394, "Zero plan")
    by_name = defaultdict(list)
    for t in zero['trials'][::3]:
        by_name[t['task_name']].append(t)
    with (AUDIT/'mini_mapping.csv').open() as f:
        mapping = list(csv.DictReader(f))
    sources = read(AUDIT/'sources.json')
    require(sources['yunncheng/GameWAM']['commit'] == 'e3a3d29a1eef4bc1f51ec161652bcc158f908321', 'GameWAM')
    cross = ec.OPENHA/'CrossAgent/STRL/data_processor/utils/task_list.json'
    order = read(cross)
    require(sha(cross) == '1c79f3947d071886b1e9d517e9a0d4f779b4e71fe9d13c08b4849432cf1c4dae'
            and len(mapping) == len(set(order)) == 30, 'GameScaling membership')
    groups = Counter()
    tasks = []
    for item in mapping:
        name = item['openha_task']
        key = item['gamewam_task']
        if key.startswith('smelt_item:'):
            require(key.split(':')[1] in ('cooked_cod','cooked_salmon','netherite_scrap'), 'Smelting alias')
        require(name == key.replace('smelt_item:', 'craft_item:') == order[int(item['gamescaling_index_0based'])]
                and item['same_spawn_json'] == 'True', 'Wrong task mapping')
        old, = by_name[name]
        require(old['record_id'] == item['record_id'] and old['report_group'] == item['group']
                and old['actual_dispatch_family'] == item['dispatch'] == key.split(':')[0]
                and old['seen_in_current_rl_pool'] == (item['in_rl_pool']=='True'), 'Mini record mismatch')
        groups[item['group']] += 1
        tasks.append((key,old))
    require(len({t['task_name'] for _,t in tasks}) == 30 and sum(t['seen_in_current_rl_pool'] for _,t in tasks)==15
            and groups == dict(collection=10,gui=10,combat=10), 'Mini scope')
    trials = []
    cwd = Path.cwd()
    try:
        os.chdir(ec.OPENHA)
        # One pass over every target before the next repeat, same ordering for all models.
        for rep in range(10):
            for key,ref in tasks:
                i = len(trials)
                t = dict(ref, trial_id=f"mini_{ref['record_id']}_r{rep}", repeat_index=rep, trial_index=i,
                         source_task=key, difficulty='zero', reset_seed=1220000019+i, inference_seed=2020000019+i)
                random.seed(t['reset_seed'])
                np.random.seed(t['reset_seed'])
                cfg = gen_task_config(t['task_name'], difficulty='zero')
                old = ref['expected_initial_config']
                require(cfg['seed'] == ref['world_seed'] and cfg['task_name']==t['task_name']
                        and cfg['maximum_steps']==600 and cfg['rewards']==old['rewards']
                        and cfg['callback']['init_inventory']['inventory_distraction_level']=='zero'
                        and cfg['callback']['commands']==old['callback']['commands']
                        and cfg['callback'].get('mobs')==old['callback'].get('mobs')
                        and cfg['init_actions']==old['init_actions'], 'World / event / GUI changed '+key)
                t.update(expected_task_config_sha256=signature(cfg),expected_initial_config=jsonable(cfg),
                         expected_init_summary=requested_summary(cfg),warmup_steps=len(cfg['init_actions'])+1)
                trials.append(t)
    finally:
        os.chdir(cwd)
    require(len(trials)==COUNT and all(len(set(t[k] for t in trials))==COUNT for k in
            ('reset_seed','inference_seed','trial_id')), 'Mini trial identity')
    require(len({ec.request_seed(t,n) for t in trials for n in range(600)}) == COUNT*600, 'Request overlap')
    recipe = {k:zero[k] for k in ('workers','environments_per_worker','tensor_parallel_size','max_model_len',
            'image_limit','model_history','action_chunk_len','whole_episode_retry_limit','request_seed_formula')}
    return dict(suite=SUITE, difficulty='zero', models=SELECTED, source=sources['yunncheng/GameWAM']['commit'],
        group_counts=dict(groups), zero_plan_sha256=sha(ec.AUDIT/'plan.json'), repeats=10,
        maximum_steps=LIMIT, episodes_per_model=COUNT, sampling=ec.sampling_kwargs(trials[0],0),
        recipe=recipe, trials_sha256=ec.signature(trials),trials=trials)


def worker(folder, plan, rank, engine, tokenizer, pool, save_batch, record_request, record_initial):
    from mcvla.rl.grow_env import GrowMultiProcessEnv, ProcWorker, grow_projection
    from mcvla.rl.grow_manager import GrowEnvironmentManager
    from omegaconf import OmegaConf

    class Assigned(GrowMultiProcessEnv):
        def __init__(self):
            self.env_num, self.group_n, self.is_train, self.sched = ec.N_ENVS, 1, False, None
            self.env_round, self.env_seed, self.env_reset_kwargs, self.assigned = {}, {}, {}, {}
            self._workers = []
            try:
                for slot in range(ec.N_ENVS):
                    self._workers.append(ProcWorker(slot))
            except BaseException:
                self.close()
                raise

        def reset_single(self, slot, env_kwargs=None):
            t = self.assigned[slot]
            return super().reset_single(slot, dict(task_name=t['task_name'],seed=t['reset_seed'],max_steps=LIMIT))

    envs = Assigned()
    try:
        manager = GrowEnvironmentManager(envs, grow_projection, OmegaConf.create({}))
        selected = plan['trials'][rank::ec.N_WORKERS]
        for start in range(0,len(selected),ec.N_ENVS):
            trials = selected[start:start+ec.N_ENVS]
            envs.assigned = dict(enumerate(trials))
            save_batch(ec.batch(manager,engine,tokenizer,trials,pool,record_request,record_initial))
    finally:
        envs.close()


def terminal(t,info):
    ec.terminal_accept(t,info)
    if not info.get("infra_error"):
        verify_initial(t,info)


def summarize(data):
    kept, mask = metrics.common_cohort(data)
    require(len({r['task'] for r in kept['GROW'].values()})==30, 'Lost a task')
    def score(rows):
        stats = table(rows)
        for result in stats.values():
            for d in [*result['groups'].values(),result['overall']]:
                d.pop('pass_at_8_note')
                d.pop('pass_at_8')
        return stats
    require(list(data)==SELECTED,'Wrong models')
    return dict(models=score(kept),invalid=mask,retained_per_model=len(kept['GROW']),
        vs_GROW={m:metrics.comparison(kept['GROW'],kept[m]) for m in SELECTED[1:]},
        pool={k:score({m:{i:r for i,r in rows.items() if r['seen_in_current_rl_pool']==seen}
              for m,rows in kept.items()}) for k,seen in [('in_pool',True),('outside_pool',False)]})


if __name__ == '__main__':
    require(os.environ['PYTHONHASHSEED']=='0', 'Hash seed')
    plan = compile_plan()
    if sys.argv[1:] == ['prepare']:
        require(not (PRE/'plan.json').exists(), 'Existing plan')
        write(PRE/'plan.json',plan)
    else:
        require(sys.argv[1:]==['replay'] and plan==read(PRE/'plan.json'), 'Changed CPU replay')
    print(plan['group_counts'],plan['trials_sha256'],len(plan['trials']))

