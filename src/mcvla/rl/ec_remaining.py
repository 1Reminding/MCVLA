"""Opt-in runtime for ecL and the optimizer-only eor ablation.

The frozen trainer, sampler, SFT recipe and original health module stay intact.
Hooks are installed inside assigned Ray actors, never in worker setup hooks.
"""
from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime, timezone
import functools
import json
import math
import os
from pathlib import Path
import pickle
import random


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def context():
    directory = Path(os.environ['MCVLA_REMAINING_AUDIT'])
    plan = json.loads((directory / 'plan.json').read_text())
    name = os.environ['MCVLA_RUN_TAG']
    require(name in plan['jobs'], 'Runtime used for an unplanned experiment')
    return directory, name, plan['jobs'][name]


def extended_health_context():
    stage = int(os.environ['MCVLA_EC_HEALTH_STAGE'])
    require(7 <= stage <= 11, 'ecL health stage must be 7..11')
    directory = Path(os.environ['MCVLA_EC_HEALTH_DIR'])
    directory.mkdir(parents=True, exist_ok=True)
    return stage, directory, Path(os.environ['MCVLA_EPISODE_LOG'])


def extended_health_update(metrics, step):
    from mcvla.rl import ec_health as health
    stage, directory, episodes = extended_health_context()
    step = int(step)
    require(stage != 11 and 1 <= step <= 25, 'Unexpected ecL training stage/update')
    if step <= 5:
        path = directory / f'stage{stage}_first5.json'
        rows = json.loads(path.read_text())['updates'] if path.exists() else []
        require(len(rows) == step - 1, 'Repeated or missing health update')
        row = dict(step=step, entropy=float(metrics['actor/entropy_loss']),
                   train_success_rate=float(metrics['episode/success_rate']))
        require(all(math.isfinite(row[k]) for k in ('entropy', 'train_success_rate')),
                'Nonfinite health metric')
        rows.append(row)
        record = dict(stage=stage, updates=rows, complete=step == 5,
                      entropy_mean=sum(r['entropy'] for r in rows) / len(rows),
                      train_success_mean=sum(r['train_success_rate'] for r in rows) / len(rows),
                      entropy_definition='actor/entropy_loss; unchanged original diagnostic')
        result = (health._report if step == 5 else health._save)(path, record)
        if step == 5 and result['entropy_mean'] < .30:
            health._stop(directory, f'Stage{stage} first5 mean entropy is below0.30', result)
    if step == 25:
        health._report(directory / f'stage{stage}_before_sft.json', dict(
            stage=stage, validation=health.validation_summary(health.validation_rows(episodes))))


def install_health():
    from mcvla.rl import ec_health as health
    # The original pre/post comparison already supports arbitrary consolidation
    # numbers and inherits the preceding consecutive-drop counter.
    health._context = extended_health_context
    health.after_update = extended_health_update


def reset_adam_only(optimizer):
    """Clear Adam moments/counters without touching weights, groups, or RNG."""
    import numpy as np
    import torch
    require(isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)), 'Expected Adam/AdamW')
    require(optimizer.state, 'Cannot reset an optimizer without populated state')
    params = [p for group in optimizer.param_groups for p in group['params']]
    signature = [(id(p), p.data_ptr(), p._version, tuple(p.shape)) for p in params]
    groups = copy.deepcopy([{k: v for k, v in g.items() if k != 'params'} for g in optimizer.param_groups])
    rng = (pickle.dumps(random.getstate()), pickle.dumps(np.random.get_state()), torch.get_rng_state())
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
    states = list(optimizer.state.values())
    require(all('exp_avg' in s and 'exp_avg_sq' in s and 'step' in s for s in states),
            'Unexpected Adam state layout')
    steps = [int(s['step'].item()) if torch.is_tensor(s['step']) else int(s['step']) for s in states]
    require(min(steps) > 0, 'Adam counters were not advanced before reset')
    optimizer.state.clear()
    require(not optimizer.state, 'Adam state reset failed')
    require(signature == [(id(p), p.data_ptr(), p._version, tuple(p.shape)) for p in params],
            'Parameter identity/version changed during optimizer reset')
    require(groups == [{k: v for k, v in g.items() if k != 'params'} for g in optimizer.param_groups],
            'Optimizer parameter groups or learning rate changed')
    require(rng[0] == pickle.dumps(random.getstate()) and rng[1] == pickle.dumps(np.random.get_state())
            and torch.equal(rng[2], torch.get_rng_state()), 'CPU RNG changed during reset')
    require(all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all()))
            if cuda_rng else True, 'CUDA RNG changed during reset')
    return dict(state_entries_before=len(states), state_entries_after=0,
                adam_step_min_before=min(steps), adam_step_max_before=max(steps),
                weights_unchanged=True, parameter_groups_unchanged=True, rng_unchanged=True)


_ACTOR_INSTALLED = False


def install_actor():
    global _ACTOR_INSTALLED
    if _ACTOR_INSTALLED:
        return
    directory, name, job = context()
    if name != 'eor':
        return
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    original = DataParallelPPOActor.update_policy

    @functools.wraps(original)
    def update(actor, data):
        completed = getattr(actor, '_mcvla_completed_updates', 0)
        require(0 <= completed < 150, 'Unexpected eor actor update counter')
        rank = int(os.environ['RANK'])
        if completed in job['reset_after_updates']:
            dest = directory / f'eor_resets/after{completed}_rank{rank}.json'
            require(not dest.exists(), 'Optimizer boundary repeated')
            result = reset_adam_only(actor.actor_optimizer)
            write(dest, dict(rank=rank, after_update=completed, before_update=completed + 1,
                             utc=datetime.now(timezone.utc).isoformat(), **result))
        result = original(actor, data)
        actor._mcvla_completed_updates = completed + 1
        write(directory / f'eor_actor/rank{rank}.json', dict(
            rank=rank, completed_updates=completed + 1,
            reset_after_updates=[s for s in job['reset_after_updates'] if s < completed + 1]))
        return result

    DataParallelPPOActor.update_policy = update
    _ACTOR_INSTALLED = True


def validate_config(config, job, *, runtime=False):
    from omegaconf import OmegaConf
    expected = {
        'algorithm.adv_estimator': 'grow', 'algorithm.max_update_rows': 4096,
        'algorithm.filter_groups.enable': False, 'algorithm.filter_groups.max_num_gen_batches': 1,
        'data.train_batch_size': 8, 'data.val_batch_size': 64,
        'data.max_prompt_length': 1536, 'data.max_response_length': 64,
        'actor_rollout_ref.actor.optim.lr': 2e-6,
        'actor_rollout_ref.actor.ppo_mini_batch_size': 256,
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': 8,
        'actor_rollout_ref.actor.entropy_coeff': .001,
        'actor_rollout_ref.actor.clip_ratio': .2,
        'actor_rollout_ref.rollout.temperature': 1., 'actor_rollout_ref.rollout.top_p': .99,
        'actor_rollout_ref.rollout.tensor_model_parallel_size': 1,
        'env.max_steps': 600, 'env.rollout.n': 8,
        'trainer.resume_mode': 'disable', 'trainer.n_gpus_per_node': 8,
        'trainer.total_epochs': job['updates'] or 1,
        'trainer.val_before_train': job['initial_validation'],
        'trainer.test_freq': 25 if job['updates'] else -1,
        'trainer.save_freq': 25 if job['updates'] else -1,
    }
    for key, value in expected.items():
        require(OmegaConf.select(config, key) == value, f'Unexpected config {key}: {OmegaConf.select(config, key)}')
    cfg = OmegaConf.to_container(config, resolve=True)
    require('seed' not in cfg['actor_rollout_ref']['rollout'], 'Do not set a rollout sampling seed')
    require(Path(cfg['actor_rollout_ref']['model']['path']).resolve() == Path(job['model']).resolve(),
            'Wrong initial model')
    require(Path(cfg['env']['task_path']).resolve() == Path(job['train_pool']).resolve(), 'Wrong task pool')
    if not job['updates']:
        require(cfg['trainer'].get('val_only') is True, 'Final health job must be validation-only')
    if runtime:
        for key, value in {'MCVLA_TRAIN_SEQ': '0', 'MCVLA_START_ROUND': str(job['offset']),
                           'MCVLA_SEGMENT_BASE_ROUND': str(job['offset']), 'MCVLA_TRAJ_NORM': '1',
                           'MCVLA_INFRA_POLICY': 'exclude_group', 'MCVLA_PAIRED_INIT': '1'}.items():
            require(os.environ.get(key) == value, f'Unexpected environment {key}')
    return cfg


class Boundaries:
    def __init__(self, directory, name, job):
        self.directory, self.name, self.job = directory, name, job
        self.previous = 0
        self.position = 0
        schedule = json.loads((directory / 'paired_schedule.json').read_text())
        self.expected = {(r['round'], r['env_id']): (r['task'], r['seed']) for r in schedule}
        self.reference = {}
        for source in job['reference_episodes']:
            for r in map(json.loads, Path(source).read_text().splitlines()):
                if r['split'] == 'train':
                    self.reference[r['round'], r['env_id']] = r
        self.rows = []

    def after_update(self, metrics, step):
        from scripts.rl.run_ec_pipeline import valid_terminal
        require(step == self.previous + 1 and step <= self.job['updates'], 'Repeated/missing update')
        global_step = self.job['offset'] + step
        require(int(metrics['training/global_step']) == step, 'Wrong local update index')
        require(int(metrics['mcvla/actor_sampling_seed']) == global_step, 'Actor sampling seed not global')
        selected = {key: float(metrics[key]) for key in ('actor/entropy_loss', 'actor/pg_loss',
                    'actor/grad_norm', 'actor/lr', 'episode/success_rate')}
        require(all(math.isfinite(v) for v in selected.values()), 'Nonfinite actor metric')
        require(math.isclose(selected['actor/lr'], 2e-6, rel_tol=0, abs_tol=1e-15), 'Learning rate changed')
        with Path(os.environ['MCVLA_EPISODE_LOG']).open() as stream:
            stream.seek(self.position)
            lines = stream.read()
            self.position = stream.tell()
        records = list(map(json.loads, lines.splitlines()))
        train = [r for r in records if r['split'] == 'train']
        val = [r for r in records if r['split'] == 'val']
        require(len(train) == 64 and len({r['env_id'] for r in train}) == 64, 'Update must have64 distinct slots')
        groups = list(map(json.loads, Path(os.environ['MCVLA_INFRA_GROUP_LOG']).read_text().splitlines()))
        excluded = {(r['round'], r['group_id']) for r in groups}
        require(len(excluded) == len(groups) <= 36 and max(Counter(r for r,g in excluded).values(), default=0) <= 2,
                'Infrastructure exclusion limit exceeded')
        valid = []
        for r in train:
            key = r['round'], r['env_id']
            require(r['round'] == global_step - 1 and r['train_seq'] == 0, 'Wrong training round/sequence')
            require((r['task'], r['seed']) == self.expected[key], 'Actual task/seed mismatch')
            require(not r.get('hinted'), 'Unexpected hinted training')
            dropped = (key[0], key[1] // 8) in excluded
            require(bool(r.get('excluded_from_update')) == dropped, 'Partial group exclusion')
            if not r.get('infra_error'):
                require(valid_terminal(r), 'Invalid terminal semantics')
                require(r.get('paired_init') and r['effective_reset_seed'] == r['seed'] == r['callback_rng_seed'],
                        'Actual reset initialization is not paired')
                old = self.reference[key]
                if old.get('task_config_sha256'):
                    require(r['task_config_sha256'] == old['task_config_sha256'], 'Requested config differs from baseline')
            else:
                require(dropped and not r['won'] and r.get('error_reason'), 'Unexcluded infrastructure error')
            if not dropped:
                valid.append(r)
        expected_val = 64 * (int(step == 1 and self.job['initial_validation']) + int(step % 25 == 0))
        require(len(val) == expected_val, 'Diagnostic interaction budget changed')
        for r in val:
            require((r.get('eval_invalid') and r.get('infra_error') and r.get('eval_retry_count') == 1)
                    or valid_terminal(r), 'Invalid diagnostic termination')
        if self.name == 'eor':
            for rank in range(8):
                state = json.loads((self.directory / f'eor_actor/rank{rank}.json').read_text())
                require(state['completed_updates'] == step, 'Actor rank update count differs')
                require(state['reset_after_updates'] == [s for s in self.job['reset_after_updates'] if s < step],
                        'Actor reset boundary differs')
        row = dict(experiment=self.name, local_step=step, global_step=global_step, round=global_step - 1,
                   scheduled_training_slots=64, retained_training_slots=len(valid),
                   successes=sum(bool(r['won']) for r in valid), diagnostic_slots=len(val),
                   cumulative_excluded_groups=len(excluded), metrics=selected,
                   utc=datetime.now(timezone.utc).isoformat())
        self.rows.append(row)
        if self.name == 'eor' and (step - 1) % 25 == 4:
            mean = sum(r['metrics']['actor/entropy_loss'] for r in self.rows[-5:]) / 5
            write(self.directory / f'eor_health/first5_window{(step-1)//25+1}.json',
                  dict(entropy_mean=mean, passed=mean >= .30))
            require(mean >= .30, 'eor first-five mean entropy below0.30')
        with (self.directory / f'{self.name}_updates.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        write(self.directory / f'{self.name}_progress.json', row)
        if step == 1:
            write(self.directory / f'{self.name}_first_update_acceptance.json', dict(accepted=True, **row))
        self.previous = step


_TRAINER_INSTALLED = False


def install_trainer():
    global _TRAINER_INSTALLED
    if _TRAINER_INSTALLED:
        return
    directory, name, job = context()
    if name != 'eor':
        install_health()
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils import tracking
    original_load, original_fit = RayPPOTrainer._load_checkpoint, RayPPOTrainer.fit

    @functools.wraps(original_load)
    def load(trainer):
        cfg = validate_config(trainer.config, job, runtime=True)
        result = original_load(trainer)
        require(trainer.global_steps == 0, 'A new EC segment/eor must not resume an old RL optimizer')
        require(trainer.envs.envs._round == job['offset'], 'Environment started at wrong round')
        if job['updates']:
            require(trainer.total_training_steps == job['updates'], 'Wrong number of RL updates')
            trainer._remaining_boundaries = Boundaries(directory, name, job)
            for eid in range(64):
                require(trainer.envs.envs._task_for(eid, job['offset']) ==
                        trainer._remaining_boundaries.expected[job['offset'], eid][0], 'Wrong first-round task')
        bindings = [json.loads((directory / f'bindings/{name}_rank{i}.json').read_text()) for i in range(8)]
        require(len({r['device_uuid'] for r in bindings}) == 8, 'GPU workers do not have eight distinct bindings')
        write(directory / f'{name}_effective_config.json', cfg)
        write(directory / f'{name}_runtime_acceptance.json', dict(accepted=True, model=job['model'],
              first_global_update=job['offset'] + 1 if job['updates'] else None,
              first_round=job['offset'], updates=job['updates'], train_sequence=0,
              GPUs=8, optimizer='fresh at EC segment start' if name != 'eor' else 'five planned in-process Adam resets',
              rollout_seed_override=False, initial_validation=job['initial_validation']))
        return result

    @functools.wraps(original_fit)
    def fit(trainer):
        original_tracking = tracking.Tracking
        class BoundaryTracking(original_tracking):
            def log(self, data, step, *args, **kwargs):
                result = super().log(data, step, *args, **kwargs)
                if 'actor/pg_loss' in data:
                    trainer._remaining_boundaries.after_update(data, int(step))
                return result
        tracking.Tracking = BoundaryTracking
        try:
            return original_fit(trainer)
        finally:
            tracking.Tracking = original_tracking
    RayPPOTrainer._load_checkpoint, RayPPOTrainer.fit = load, fit
    _TRAINER_INSTALLED = True


def main():
    import hydra
    import ray
    from verl.trainer import main_ppo
    @ray.remote(num_cpus=1)
    class RemainingTaskRunner:
        def run(self, config):
            from mcvla.rl.ec_remaining import install_trainer
            install_trainer()
            from verl.trainer.main_ppo import TaskRunner as FrozenTaskRunner
            import verl.workers.fsdp_workers as workers
            original_worker = workers.ActorRolloutRefWorker
            class RemainingWorker(original_worker):
                def __init__(self, *args, **kwargs):
                    from mcvla.rl.ec_remaining import install_actor, context, require, write
                    install_actor()
                    import torch
                    import ray
                    directory, name, _ = context()
                    rank = int(os.environ['RANK'])
                    devices = ray.get_gpu_ids()
                    require(len(devices) == 1, 'FSDP rank must have one assigned GPU')
                    write(directory / f'bindings/{name}_rank{rank}.json', dict(rank=rank,
                          ray_gpu_ids=devices, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          device_uuid=str(torch.cuda.get_device_properties(0).uuid)))
                    super().__init__(*args, **kwargs)
            original_remote = ray.remote
            def remote_with_audit(*args, **kwargs):
                if len(args) == 1 and args[0] is original_worker:
                    return original_remote(RemainingWorker, **kwargs)
                return original_remote(*args, **kwargs)
            ray.remote = remote_with_audit
            try:
                return FrozenTaskRunner.__ray_metadata__.modified_class.run(self, config)
            finally:
                ray.remote = original_remote
    main_ppo.TaskRunner = RemainingTaskRunner
    hydra.main(config_path=str(Path(main_ppo.__file__).parent / 'config'),
               config_name='ppo_trainer', version_base=None)(main_ppo.run_ppo)()


if __name__ == '__main__':
    from mcvla.rl.ec_remaining import main as canonical_main
    canonical_main()
