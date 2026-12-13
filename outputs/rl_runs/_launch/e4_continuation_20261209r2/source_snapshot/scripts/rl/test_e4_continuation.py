"""CPU-only acceptance for continuation bookkeeping; no policy/environment calls."""
from __future__ import annotations
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mcvla.rl.e4_continuation import Boundaries, compute_boundary, equal_state, write

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT/'outputs/rl_runs/_launch/e4_continuation_20261209r2'


class ContinuationAcceptance(unittest.TestCase):
    def test_budget_boundary_not_a_timeout(self):
        base = 182.26698381745334
        target = 207.1988
        elapsed = (target-base)*3600/8
        self.assertFalse(compute_boundary(base,target,0,elapsed-.001)['reached'])
        self.assertTrue(compute_boundary(base,target,0,elapsed)['reached'])
        self.assertTrue(compute_boundary(base,target,0,elapsed+50000)['reached'])
        with self.assertRaises(RuntimeError):
            compute_boundary(base,target,10,9)

    def test_detect_reset_or_changed_rng(self):
        import numpy as np
        import torch
        state = dict(state={0:dict(step=torch.tensor(2376.), exp_avg=torch.tensor([1.,2.]),
                                  exp_avg_sq=torch.tensor([3.,4.]))}, rng=np.arange(10))
        self.assertTrue(equal_state(state,copy.deepcopy(state)))
        reset = copy.deepcopy(state)
        reset['state'][0]['step'].zero_()
        self.assertFalse(equal_state(state,reset))
        changed = copy.deepcopy(state)
        changed['rng'][0] += 1
        self.assertFalse(equal_state(state,changed))

    def test_real_scheduler_150_to249(self):
        from mcvla.rl.grow_env import GrowMultiProcessEnv, TRAIN_SEQ
        self.assertEqual(TRAIN_SEQ,0)
        env = object.__new__(GrowMultiProcessEnv)
        env.env_num=8; env.group_n=8; env.is_train=True; env.sched=None
        env.env_round={}; env.env_seed={}; env.max_steps=600
        env.tasks=json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
        random.Random(0).shuffle(env.tasks)
        env._call=lambda env_id,name,kw,**unused: kw
        observed=[]
        for r in range(150,250):
            env._round=r
            for e in range(64):
                kw=env.reset_single(e)
                observed.append(dict(round=r,env_id=e,task=kw['task_name'],seed=kw['seed']))
        self.assertEqual(observed,json.loads((AUDIT/'paired_schedule.json').read_text()))
        self.assertEqual(len(observed),6400)
        self.assertEqual(observed[0]['seed'],15000450)
        self.assertEqual(observed[-1]['seed'],24900754)

    def test_frozen_launcher_only_entrypoint_changed(self):
        original=(ROOT/'scripts/rl/train_grow.sh').read_text()
        generated=(AUDIT/'train_e4L.sh').read_text()
        self.assertEqual(generated,original.replace('python3 -m verl.trainer.main_ppo ',
                                                   'python3 -m mcvla.rl.e4_continuation '))
        self.assertNotIn('rollout.seed',generated)
        plan=json.loads((AUDIT/'plan.json').read_text())
        self.assertFalse(plan['rollout_sampling_seed_override'])
        self.assertIsNone(plan['elapsed_time_stop_limit'])
        self.assertEqual(plan['new_training_slots'],6400)

    def make_boundaries(self, directory):
        directory=Path(directory)
        plan=json.loads((AUDIT/'plan.json').read_text())
        plan['base_GPU_hours']=0.
        plan['target_GPU_hours']=2.5
        write(directory/'plan.json',plan)
        write(directory/'train_clock.json',dict(start_monotonic=0))
        (directory/'paired_schedule.json').write_bytes((AUDIT/'paired_schedule.json').read_bytes())
        trainer=SimpleNamespace(config=SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(directory/'ckpt'))),global_steps=150)
        trainer.saved=[]
        def save():
            trainer.saved.append(trainer.global_steps)
            write(directory/f'ckpt/global_step_{trainer.global_steps}/continuation_checkpoint.json',{})
        trainer._save_checkpoint=save
        return Boundaries(trainer,directory)

    @staticmethod
    def metrics(step):
        return {'training/global_step':step,'mcvla/actor_sampling_seed':step,'actor/entropy_loss':.5,
                'actor/pg_loss':.01,'actor/grad_norm':1.,'actor/lr':2e-6,'episode/success_rate':.7}

    def test_first_crossing_once_and_continue_to250(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            bounds=self.make_boundaries(temp)
            def audit(step):
                if step%25==0: bounds.validation_calls+=1
                return dict(training_slots=64,cumulative_excluded_groups=1)
            bounds.audit_rows=audit
            for step in range(151,251):
                bounds.trainer.global_steps=step
                with patch('mcvla.rl.e4_continuation.time.monotonic',return_value=450*(step-150)):
                    bounds.after_update(self.metrics(step),step)
            self.assertEqual(bounds.trainer.saved,[153])
            self.assertEqual(bounds.previous_step,250)
            self.assertEqual(bounds.validation_calls,4)
            self.assertTrue((Path(temp)/'training_boundary_complete.json').exists())
            receipt=json.loads((Path(temp)/'e4c_checkpoint.json').read_text())
            self.assertEqual(receipt['global_step'],153)
            self.assertLess(receipt['previous_boundary_GPU_hours'],2.5)
            self.assertEqual(len(bounds.updates),100)

    def test_reject_skipped_update_or_double_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            bounds=self.make_boundaries(temp)
            with self.assertRaises(RuntimeError): bounds.after_update(self.metrics(152),152)
            metrics=self.metrics(151);metrics['mcvla/actor_sampling_seed']=301
            with self.assertRaises(RuntimeError): bounds.after_update(metrics,151)

    def test_real_rows_and_inherited_fault_ledger(self):
        source=list(map(json.loads,(ROOT/'outputs/rl_runs/e4/episodes.jsonl').read_text().splitlines()))
        old=[r for r in source if r['split']=='train' and r['round']==0]
        expected=json.loads((AUDIT/'paired_schedule.json').read_text())[:64]
        expected={r['env_id']:r for r in expected}
        with tempfile.TemporaryDirectory() as temp:
            bounds=self.make_boundaries(temp)
            episodes=Path(temp)/'episodes.jsonl';ledger=Path(temp)/'ledger.jsonl'
            ledger.write_bytes((AUDIT/'original_e4_infra_groups.jsonl').read_bytes())
            for r in old:
                e=expected[r['env_id']];r.update(e)
                r.update(effective_reset_seed=e['seed'],callback_rng_seed=e['seed'])
            episodes.write_text(''.join(json.dumps(r)+'\n' for r in old))
            with patch.dict(os.environ,{'MCVLA_EPISODE_LOG':str(episodes),'MCVLA_INFRA_GROUP_LOG':str(ledger)}):
                self.assertEqual(bounds.audit_rows(151)['cumulative_excluded_groups'],1)
                bounds.offset=0
                ledger.write_text('')
                with self.assertRaises(RuntimeError): bounds.audit_rows(151)

    def test_entropy_guard_uses_continuation_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            bounds=self.make_boundaries(temp)
            bounds.audit_rows=lambda step: {}
            for step in range(151,155):
                metrics=self.metrics(step);metrics['actor/entropy_loss']=.1
                with patch('mcvla.rl.e4_continuation.time.monotonic',return_value=0):
                    bounds.after_update(metrics,step)
            metrics=self.metrics(155);metrics['actor/entropy_loss']=.1
            with patch('mcvla.rl.e4_continuation.time.monotonic',return_value=0),self.assertRaises(RuntimeError):
                bounds.after_update(metrics,155)
            health=json.loads((Path(temp)/'health/window1_first5.json').read_text())
            self.assertFalse(health['passed'])
            self.assertEqual(health['updates'],[151,152,153,154,155])


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContinuationAcceptance))
    write(AUDIT/'cpu_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
          errors=len(result.errors),failures=len(result.failures),policy_calls=0,environment_interactions=0))
    raise SystemExit(0 if result.wasSuccessful() else 1)
