"""Opt-in continuation accounting/auditing around the frozen MTRL trainer.

The original training loop, actor update, environment, sampler and checkpoint
loader remain unchanged. Hooks verify restored state, record update boundaries,
and save the first checkpoint meeting the predeclared compute budget.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import functools
import json
import math
import os
from pathlib import Path
import random
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def equal_state(a, b):
    """Exact comparison, including loaded optimizer tensors and RNG arrays."""
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


def compute_boundary(base_gpu_hours, target_gpu_hours, start_monotonic, now_monotonic):
    require(now_monotonic >= start_monotonic, 'Accounting clock moved backwards')
    elapsed = now_monotonic - start_monotonic
    total = base_gpu_hours + 8 * elapsed / 3600
    return dict(elapsed_wall_seconds=elapsed, cumulative_GPU_hours=total,
                target_GPU_hours=target_gpu_hours, reached=total >= target_gpu_hours)


class Boundaries:
    def __init__(self, trainer, directory):
        self.trainer = trainer
        self.directory = Path(directory)
        self.plan = json.loads((self.directory / 'plan.json').read_text())
        self.clock = json.loads((self.directory / 'train_clock.json').read_text())
        self.previous_step = 150
        self.previous_cost = self.plan['base_GPU_hours']
        self.offset = 0
        self.updates = []
        self.validation_calls = 0
        self.expected = {(r['round'], r['env_id']): (r['task'], r['seed'])
                         for r in json.loads((self.directory / 'paired_schedule.json').read_text())}

    def accounting(self):
        return compute_boundary(self.plan['base_GPU_hours'], self.plan['target_GPU_hours'],
                                self.clock['start_monotonic'], time.monotonic())

    def audit_rows(self, step):
        from mcvla.rl.infra_policy import enforce_exclusion_budget
        from scripts.rl.run_ec_pipeline import valid_terminal
        path = Path(os.environ['MCVLA_EPISODE_LOG'])
        with path.open() as stream:
            stream.seek(self.offset)
            lines = stream.readlines()
            self.offset = stream.tell()
        require(all(line.endswith('\n') for line in lines), 'Incomplete episode line at update boundary')
        rows = [json.loads(line) for line in lines if line.strip()]
        train = [r for r in rows if r['split'] == 'train']
        validation = [r for r in rows if r['split'] == 'val']
        expected = {k: v for k, v in self.expected.items() if k[0] == step - 1}
        actual = {(r['round'], r['env_id']): (r['task'], r['seed']) for r in train}
        require(len(train) == 64 and len(actual) == 64 and actual == expected, f'Wrong train schedule at update {step}')
        ledger = [json.loads(s) for s in Path(os.environ['MCVLA_INFRA_GROUP_LOG']).read_text().splitlines() if s.strip()]
        groups = {(r['round'], r['group_id']) for r in ledger}
        require(len(groups) == len(ledger) and (7, 6) in groups, 'Original e4 exclusion ledger was not continued')
        enforce_exclusion_budget(sum(r == step - 1 for r, g in groups), len(groups))
        retained = []
        for r in train:
            excluded = (r['round'], r['env_id'] // 8) in groups
            require(bool(r.get('excluded_from_update')) == excluded, 'Partial infrastructure-group exclusion')
            require(r['train_seq'] == 0 and not r.get('hinted'), 'Wrong sequence/hint recipe')
            if r.get('infra_error'):
                require(excluded and not r['won'] and r['terminal_reason'] == 'infra_error' and r.get('error_reason'), 'Bad infrastructure outcome')
            else:
                require(valid_terminal(r), 'Bad training terminal metadata')
                require(r.get('paired_init') and r['effective_reset_seed'] == r['seed'] == r['callback_rng_seed'], 'Bad reset seed')
            if not excluded:
                retained.append(r)
        diagnostic = None
        if step % 25 == 0:
            expected_val = Counter((x['task'], x['seed']) for x in self.plan['validation_schedule'])
            require(len(validation) == 64 and Counter((r['task'], r['seed']) for r in validation) == expected_val,
                    'Diagnostic coverage changed')
            for r in validation:
                require((r.get('eval_invalid') and r.get('eval_retry_count') == 1 and r.get('infra_error'))
                        or valid_terminal(r), 'Bad diagnostic terminal')
            valid = [r for r in validation if not r.get('eval_invalid')]
            diagnostic = dict(slots=64, valid=len(valid), successes=sum(bool(r['won']) for r in valid),
                              invalid=64-len(valid), retries=sum(r.get('eval_retry_count', 0) for r in validation))
            self.validation_calls += 1
        else:
            require(not validation, 'Unplanned diagnostic interactions')
        return dict(training_slots=64, retained=len(retained), excluded=64-len(retained),
                    successes=sum(bool(r['won']) for r in retained), cumulative_excluded_groups=len(groups),
                    diagnostic=diagnostic)

    def after_update(self, metrics, step):
        require(step == self.previous_step + 1 and 151 <= step <= 250, 'Repeated/skipped continuation update')
        require(int(metrics['training/global_step']) == step, 'Wrong trainer global step')
        require(int(metrics['mcvla/actor_sampling_seed']) == step, 'Actor row sampler restarted or offset twice')
        values = {k: float(metrics[k]) for k in ['actor/entropy_loss', 'actor/pg_loss', 'actor/grad_norm',
                                                'actor/lr', 'episode/success_rate']}
        require(all(math.isfinite(v) for v in values.values()), 'Nonfinite training metrics')
        require(math.isclose(values['actor/lr'], 2e-6, rel_tol=0, abs_tol=1e-15), 'Continuation LR changed')
        audit = self.audit_rows(step)
        cost = self.accounting()
        row = dict(global_step=step, collected_round=step-1, local_update=step-150,
                   metrics=values, **audit, **cost, utc=datetime.now(timezone.utc).isoformat())
        self.updates.append(row)
        window = (step - 151) // 25
        if (step - 151) % 25 == 4:
            first5 = self.updates[-5:]
            entropy = sum(r['metrics']['actor/entropy_loss'] for r in first5) / 5
            report = dict(updates=[r['global_step'] for r in first5], entropy_mean=entropy,
                          success_mean=sum(r['metrics']['episode/success_rate'] for r in first5)/5,
                          optimizer_reset=False, passed=entropy >= .30)
            write(self.directory / f'health/window{window+1}_first5.json', report)
            require(report['passed'], 'First-five entropy health guard below0.30')
        checkpoint = self.directory / 'e4c_checkpoint.json'
        if not checkpoint.exists() and cost['reached']:
            require(self.previous_cost < self.plan['target_GPU_hours'], 'Missed first compute-budget crossing')
            folder = Path(self.trainer.config.trainer.default_local_dir) / f'global_step_{step}'
            if not (folder / 'continuation_checkpoint.json').exists():
                self.trainer._save_checkpoint()
            receipt = dict(global_step=step, checkpoint=str(folder), previous_boundary_GPU_hours=self.previous_cost,
                           selection_boundary=cost, after_checkpoint=self.accounting(),
                           rule='First complete update boundary reaching cumulative207.1988GPUh; no scores used',
                           utc=datetime.now(timezone.utc).isoformat())
            write(checkpoint, receipt)
            print('[e4 continuation] e4c ' + json.dumps(receipt), flush=True)
        row['after_boundary_GPU_hours'] = self.accounting()['cumulative_GPU_hours']
        with (self.directory / 'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        write(self.directory / 'training_progress.json', row)
        if step % 25 == 0:
            write(self.directory / f'health/update{step}.json', row)
            print('[e4 continuation] update boundary ' + json.dumps(row), flush=True)
        self.previous_step = step
        self.previous_cost = row['after_boundary_GPU_hours']
        if step == 250:
            require(len(self.updates) == 100 and self.validation_calls == 4 and checkpoint.exists(), 'Final budget/coverage gate failed')
            write(self.directory / 'training_boundary_complete.json', dict(global_step=250, additional_updates=100,
                  new_training_slots=6400, new_diagnostic_slots=256, cumulative_training_slots=16000,
                  cumulative_GPU_hours=row['after_boundary_GPU_hours']))


_INSTALLED = False


def install():
    """Install in an assigned Ray actor, never in a process setup hook."""
    global _INSTALLED
    if _INSTALLED:
        return
    directory = Path(os.environ['MCVLA_E4_CONTINUATION_AUDIT'])
    plan = json.loads((directory / 'plan.json').read_text())
    require(plan['rng_policy'] == 'restore_saved_state_document_unpersisted_streams', 'RNG scope decision pending')
    require(os.environ.get('MCVLA_RUN_TAG') == 'e4L', 'Continuation hook used for wrong experiment')
    import numpy as np
    import torch
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
    from verl.utils import tracking

    original_worker_load = FSDPCheckpointManager.load_checkpoint

    @functools.wraps(original_worker_load)
    def worker_load(manager, local_path, *args, **kwargs):
        require(Path(local_path).resolve() == Path(plan['source_checkpoint']).resolve() / 'actor', 'Wrong source checkpoint')
        target = directory / f'restore_rank{manager.rank}.json'
        require(not target.exists(), 'This actor already attempted checkpoint restoration')
        result = original_worker_load(manager, local_path, *args, **kwargs)
        extra = torch.load(Path(local_path) / f'extra_state_world_size_8_rank_{manager.rank}.pt', weights_only=False, map_location='cpu')
        require(equal_state(manager.lr_scheduler.state_dict(), extra['lr_scheduler']), 'Scheduler state not restored exactly')
        require(equal_state(manager.get_rng_state(), extra['rng']), 'Saved training RNG not restored exactly')
        expected = torch.load(Path(local_path) / f'optim_world_size_8_rank_{manager.rank}.pt', weights_only=False, map_location='cpu', mmap=True)
        actual = manager.optimizer.state_dict()
        require(equal_state(actual, expected), 'Optimizer moments/steps/parameter groups differ after restore')
        steps = sorted({int(s['step']) for s in actual['state'].values()})
        require(steps == [2376] and manager.lr_scheduler.last_epoch == 150, 'Optimizer/scheduler reset detected')
        write(target, dict(rank=manager.rank, global_step=150, optimizer_states=len(actual['state']),
              optimizer_internal_steps=steps, all_optimizer_tensors_equal=True, scheduler_equal=True,
              saved_training_rng_equal=True, model_loaded_by_frozen_strict_FSDP_loader=True,
              rng_limitations=plan['rng_limitations'], utc=datetime.now(timezone.utc).isoformat()))
        return result

    FSDPCheckpointManager.load_checkpoint = worker_load
    original_load = RayPPOTrainer._load_checkpoint
    original_save = RayPPOTrainer._save_checkpoint
    original_fit = RayPPOTrainer.fit

    @functools.wraps(original_load)
    def load(trainer):
        from omegaconf import OmegaConf
        bindings = [json.loads((directory/f'worker_binding_rank{i}.json').read_text()) for i in range(8)]
        require(len({r['device_uuid'] for r in bindings}) == 8, 'FSDP ranks do not have eight distinct GPUs')
        config = OmegaConf.to_container(trainer.config, resolve=True)
        write(directory / 'effective_training_config.json', config)
        expected_settings = {
            'algorithm.adv_estimator': 'grow', 'algorithm.gamma': .995,
            'algorithm.max_update_rows': 4096, 'data.train_batch_size': 8,
            'actor_rollout_ref.actor.optim.lr': 2e-6,
            'actor_rollout_ref.actor.optim.lr_warmup_steps_ratio': 0.,
            'actor_rollout_ref.actor.ppo_epochs': 1,
            'actor_rollout_ref.actor.ppo_mini_batch_size': 256,
            'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': 8,
            'actor_rollout_ref.actor.entropy_coeff': .001,
            'actor_rollout_ref.actor.clip_ratio': .2,
            'actor_rollout_ref.rollout.temperature': 1.,
            'actor_rollout_ref.rollout.top_p': .99,
            'env.max_steps': 600, 'env.rollout.n': 8,
            'trainer.resume_mode': 'resume_path',
            'trainer.del_local_ckpt_after_load': False,
            'trainer.max_actor_ckpt_to_keep': None,
            'trainer.n_gpus_per_node': 8,
        }
        for key, value in expected_settings.items():
            require(OmegaConf.select(trainer.config, key) == value, f'Changed training setting: {key}')
        require('seed' not in config['actor_rollout_ref']['rollout'], 'Do not add a rollout sampling seed')
        for key, value in {'MCVLA_TRAIN_SEQ': '0', 'MCVLA_START_ROUND': '150',
                           'MCVLA_SEGMENT_BASE_ROUND': '0', 'MCVLA_TRAJ_NORM': '1'}.items():
            require(os.environ.get(key) == value, f'Changed continuation setting: {key}')
        result = original_load(trainer)
        require(trainer.global_steps == 150 and trainer.total_training_steps == 250, 'Wrong global update range')
        require(not trainer.config.trainer.val_before_train, 'Would repeat initial diagnostic')
        require(trainer.config.trainer.test_freq == 25 and trainer.config.trainer.save_freq == 25, 'Changed boundary cadence')
        require(trainer.envs.envs._round == 150, 'Environment task round did not resume at150')
        expected = torch.load(Path(plan['source_checkpoint']) / 'data.pt', weights_only=False, map_location='cpu')
        require(equal_state(trainer.train_dataloader.state_dict(), expected), 'Dataloader cursor was not restored')
        ranks = [json.loads((directory / f'restore_rank{i}.json').read_text()) for i in range(8)]
        require(all(r['all_optimizer_tensors_equal'] and r['saved_training_rng_equal'] for r in ranks), 'Incomplete rank restoration')
        trainer._mcvla_boundaries = Boundaries(trainer, directory)
        first = {k: v for k, v in trainer._mcvla_boundaries.expected.items() if k[0] == 150}
        require(all(trainer.envs.envs._task_for(env, 150) == value[0] for (_, env), value in first.items()), 'First task round differs from frozen schedule')
        write(directory / 'restore_complete.json', dict(source=plan['source_checkpoint'], global_step=150,
              next_update=151, next_round=150, end_update=250, ranks=8, dataloader_equal=True,
              prior_excluded_groups=1, repeated_initial_validation=False, rng_limitations=plan['rng_limitations']))
        print('[e4 continuation] full saved-state restoration accepted; next update151, round150', flush=True)
        return result

    @functools.wraps(original_save)
    def save(trainer):
        require(151 <= trainer.global_steps <= 250, 'Refuse overwriting original checkpoint150')
        result = original_save(trainer)
        folder = Path(trainer.config.trainer.default_local_dir) / f'global_step_{trainer.global_steps}'
        for rank in range(8):
            for kind in ['model', 'optim', 'extra_state']:
                require((folder / f'actor/{kind}_world_size_8_rank_{rank}.pt').stat().st_size > 0, 'Incomplete checkpoint shard')
        # Preserve the driver streams in new checkpoints; old checkpoint150 did
        # not contain them, and no invented state is substituted for that past.
        torch.save(dict(cpu=torch.get_rng_state(), numpy=np.random.get_state(), random=random.getstate()), folder / 'continuation_driver_rng.pt')
        write(folder / 'continuation_checkpoint.json', dict(global_step=trainer.global_steps,
              next_round=trainer.global_steps, source_step=150, optimizer_reset=False,
              inherited_exclusion_ledger=os.environ['MCVLA_INFRA_GROUP_LOG'], utc=datetime.now(timezone.utc).isoformat()))
        return result

    @functools.wraps(original_fit)
    def fit(trainer):
        original_tracking = tracking.Tracking

        class BoundaryTracking(original_tracking):
            def log(self, data, step, *args, **kwargs):
                result = super().log(data, step, *args, **kwargs)
                if 'actor/pg_loss' in data:
                    trainer._mcvla_boundaries.after_update(data, int(step))
                return result

        tracking.Tracking = BoundaryTracking
        try:
            return original_fit(trainer)
        finally:
            tracking.Tracking = original_tracking

    RayPPOTrainer._load_checkpoint = load
    RayPPOTrainer._save_checkpoint = save
    RayPPOTrainer.fit = fit
    _INSTALLED = True


def main():
    import hydra
    import ray
    from verl.trainer import main_ppo
    # A process setup hook runs BEFORE Ray binds an actor's CUDA visibility.
    # Installing after actor assignment avoids early CUDA initialization on
    # device0. Reuse the original runner body and worker implementation.
    @ray.remote(num_cpus=1)
    class ContinuationTaskRunner:
        def run(self, config):
            from mcvla.rl.e4_continuation import install as install_actor_audit
            install_actor_audit()
            from verl.trainer.main_ppo import TaskRunner as FrozenTaskRunner
            import verl.workers.fsdp_workers as workers
            original_worker = workers.ActorRolloutRefWorker

            class ContinuationWorker(original_worker):
                def __init__(self, *args, **kwargs):
                    # Import by canonical module name: never cloudpickle an
                    # already-True __main__._INSTALLED flag from the parent.
                    from mcvla.rl.e4_continuation import install as install_actor_audit
                    install_actor_audit()  # GPU assignment already happened.
                    import torch
                    import ray
                    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
                    require(hasattr(FSDPCheckpointManager.load_checkpoint, '__wrapped__'),
                            'Actor checkpoint audit hook missing before model initialization')
                    rank = int(os.environ['RANK'])
                    devices = ray.get_gpu_ids()
                    require(len(devices) == 1, 'Each FSDP rank must have exactly one assigned GPU')
                    write(Path(os.environ['MCVLA_E4_CONTINUATION_AUDIT']) / f'worker_binding_rank{rank}.json',
                          dict(rank=rank, ray_gpu_ids=devices,
                               cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                               device_uuid=str(torch.cuda.get_device_properties(0).uuid),
                               checkpoint_audit_installed=True))
                    super().__init__(*args, **kwargs)

            # Keep the original module attribute intact so cloudpickle imports
            # the frozen base class by reference in the GPU actor process.
            original_remote = ray.remote

            def remote_with_audit(*args, **kwargs):
                if len(args) == 1 and args[0] is original_worker:
                    return original_remote(ContinuationWorker, **kwargs)
                return original_remote(*args, **kwargs)

            ray.remote = remote_with_audit
            try:
                return FrozenTaskRunner.__ray_metadata__.modified_class.run(self, config)
            finally:
                ray.remote = original_remote

    main_ppo.TaskRunner = ContinuationTaskRunner
    # The original config directory is not a Python package: preserve the YAML
    # using its absolute filesystem path when invoking the imported runner.
    hydra.main(config_path=str(Path(main_ppo.__file__).parent/'config'),
               config_name='ppo_trainer', version_base=None)(main_ppo.run_ppo)()


if __name__ == '__main__':
    from mcvla.rl.e4_continuation import main as canonical_main
    canonical_main()
