"""CPU acceptance for extended EC health, Adam-only resets and actual schedules."""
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

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/'outputs/rl_runs/_launch/ec_remaining_20261210'

from mcvla.rl import ec_health as health
from mcvla.rl import ec_remaining as runtime
import run_ec_remaining as queue


def validation_rows(wins):
    return [dict(split='val',call=1,task=f'probe:{i}',seed=i,won=i<wins,
                 task_config_sha256=f'{i:064x}') for i in range(64)]


class RemainingTests(unittest.TestCase):
    def test_scale_and_launcher(self):
        plan=json.loads((AUDIT/'plan.json').read_text())
        self.assertEqual(sum(v['updates'] for k,v in plan['jobs'].items() if k.startswith('ecL')),100)
        self.assertEqual(plan['ecL']['new_training_slots'],6400)
        self.assertEqual(plan['ecL']['additional_diagnostic_slots'],512)
        self.assertEqual(plan['eor']['training_slots'],9600)
        self.assertEqual(plan['jobs']['eor']['reset_after_updates'],[25,50,75,100,125])
        self.assertIsNone(plan['elapsed_time_stop_limit'])
        original=(ROOT/'scripts/rl/train_grow.sh').read_text()
        self.assertEqual((AUDIT/'train_remaining.sh').read_text(),original.replace(
            'python3 -m verl.trainer.main_ppo ','python3 -m mcvla.rl.ec_remaining '))
        self.assertNotIn('actor_rollout_ref.rollout.seed',(AUDIT/'train_remaining.sh').read_text())
        self.assertEqual(queue.training_env('ecLs7')['MCVLA_START_ROUND'],'150')
        self.assertEqual(queue.training_env('ecLs7')['VAL_BEFORE'],'False')
        self.assertEqual(queue.training_env('eor')['MCVLA_DUMP_DIR'],'')

    def test_real_scheduler_all_250_rounds(self):
        from mcvla.rl.grow_env import GrowMultiProcessEnv,TRAIN_SEQ
        self.assertEqual(TRAIN_SEQ,0)
        env=object.__new__(GrowMultiProcessEnv)
        env.env_num=8;env.group_n=8;env.is_train=True;env.sched=None
        env.env_round={};env.env_seed={};env.max_steps=600
        env.tasks=json.loads((ROOT/'configs/ec_train_pool_tasks.json').read_text())
        random.Random(0).shuffle(env.tasks)
        env._call=lambda env_id,name,kw,**unused:kw
        observed=[]
        for r in range(250):
            env._round=r
            for e in range(64):
                kw=env.reset_single(e)
                self.assertEqual(kw['train_seq'],0)
                observed.append(dict(round=r,env_id=e,task=kw['task_name'],seed=kw['seed']))
        self.assertEqual(observed,queue.schedule())
        runtime.write(AUDIT/'schedule_acceptance.json',dict(accepted=True,slots_checked=len(observed),
            rounds=250,sequence=0,ecL_first=observed[9600],ecL_last=observed[-1],GPU_interactions=0))

    def test_extended_health_stages_and_inherited_streak(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp);current=root/'current.jsonl';previous=root/'previous.jsonl';directory=root/'health'
            directory.mkdir()
            def put(path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            put(current,validation_rows(40));put(previous,validation_rows(40))
            variables={'MCVLA_EC_HEALTH_DIR':str(directory),'MCVLA_EPISODE_LOG':str(current),
                       'MCVLA_EC_HEALTH_PREVIOUS_EPISODES':str(previous)}
            with patch.dict(os.environ,variables),patch.object(health,'_context',runtime.extended_health_context):
                for stage in range(7,11):
                    os.environ['MCVLA_EC_HEALTH_STAGE']=str(stage)
                    for step in range(1,26):
                        runtime.extended_health_update({'actor/entropy_loss':.30,'episode/success_rate':.5},step)
                    self.assertTrue(json.loads((directory/f'stage{stage}_first5.json').read_text())['complete'])
                runtime.write(directory/'consolidation6.json',dict(consecutive_large_drops=1))
                os.environ['MCVLA_EC_HEALTH_STAGE']='8';put(current,validation_rows(33))
                with self.assertRaisesRegex(RuntimeError,'Two consecutive SFT'):
                    health.after_initial_validation()
                self.assertEqual(json.loads((directory/'consolidation7.json').read_text())['consecutive_large_drops'],2)
                runtime.write(directory/'consolidation9.json',dict(consecutive_large_drops=0))
                os.environ['MCVLA_EC_HEALTH_STAGE']='11';put(current,validation_rows(42))
                health.after_initial_validation()
                self.assertEqual(json.loads((directory/'consolidation10.json').read_text())['paired_after_wins'],42)
                with self.assertRaisesRegex(RuntimeError,'Unexpected ecL'):
                    runtime.extended_health_update({},1)

    def test_entropy_stops_before_sixth_update(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            with patch.dict(os.environ,{'MCVLA_EC_HEALTH_STAGE':'7','MCVLA_EC_HEALTH_DIR':temp,
                                      'MCVLA_EPISODE_LOG':str(Path(temp)/'unused')}):
                for step in range(1,5):runtime.extended_health_update({'actor/entropy_loss':.299,'episode/success_rate':.5},step)
                with self.assertRaisesRegex(RuntimeError,'below0.30'):
                    runtime.extended_health_update({'actor/entropy_loss':.299,'episode/success_rate':.5},5)
                self.assertTrue((Path(temp)/'STOP.json').exists())

    def test_adam_reset_matches_fresh_optimizer_and_preserves_scheduler(self):
        import torch
        p=torch.nn.Parameter(torch.tensor([1.,2.]))
        optimizer=torch.optim.AdamW([p],lr=2e-6)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
        for i in range(4):
            p.grad=torch.tensor([float(i+1),-.5]);optimizer.step();scheduler.step()
        weights=p.detach().clone();schedule=copy.deepcopy(scheduler.state_dict())
        report=runtime.reset_adam_only(optimizer)
        self.assertEqual(report['state_entries_after'],0)
        self.assertTrue(torch.equal(weights,p));self.assertEqual(schedule,scheduler.state_dict())
        q=torch.nn.Parameter(weights.clone());fresh=torch.optim.AdamW([q],lr=2e-6)
        p.grad=torch.tensor([-.3,.8]);q.grad=p.grad.clone();optimizer.step();fresh.step()
        self.assertTrue(torch.equal(p,q));self.assertEqual(optimizer.state[p]['step'].item(),1)
        with self.assertRaisesRegex(RuntimeError,'Expected Adam'):
            runtime.reset_adam_only(torch.optim.SGD([p],lr=.1))

    def test_eor_five_reset_boundaries_in_actual_actor_hook(self):
        import torch
        from verl.workers.actor.dp_actor import DataParallelPPOActor
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            runtime.write(root/'plan.json',{'jobs':{'eor':queue.jobs()['eor']}})
            p=torch.nn.Parameter(torch.tensor([1.,2.]));optimizer=torch.optim.AdamW([p],lr=2e-6)
            actor=SimpleNamespace(actor_optimizer=optimizer)
            def small_update(self,data):
                p.grad=torch.ones_like(p);self.actor_optimizer.step();return {}
            with patch.dict(os.environ,{'MCVLA_REMAINING_AUDIT':temp,'MCVLA_RUN_TAG':'eor','RANK':'0'}),\
                 patch.object(runtime,'_ACTOR_INSTALLED',False),\
                 patch.object(DataParallelPPOActor,'update_policy',small_update):
                runtime.install_actor()
                for step in range(1,151):
                    DataParallelPPOActor.update_policy(actor,None)
                    self.assertEqual(optimizer.state[p]['step'].item(),(step-1)%25+1)
                files=list((root/'eor_resets').glob('*.json'))
                self.assertEqual(len(files),5)
                self.assertEqual(sorted(json.loads(p.read_text())['before_update'] for p in files),[26,51,76,101,126])
                with self.assertRaisesRegex(RuntimeError,'update counter'):
                    DataParallelPPOActor.update_policy(actor,None)

    def test_first_actual_continuation_batch_and_bad_schedule(self):
        source=[r for r in map(json.loads,(ROOT/'outputs/rl_runs/e4L/episodes.jsonl').read_text().splitlines())
                if r['split']=='train' and r['round']==150]
        self.assertEqual(len(source),64)
        metrics={'training/global_step':1,'mcvla/actor_sampling_seed':151,'actor/entropy_loss':.5,
                 'actor/pg_loss':.01,'actor/grad_norm':1.,'actor/lr':2e-6,'episode/success_rate':.7}
        for bad in (False,True):
            with tempfile.TemporaryDirectory() as temp:
                root=Path(temp);episodes=root/'episodes.jsonl';ledger=root/'ledger.jsonl'
                (root/'paired_schedule.json').write_bytes((AUDIT/'paired_schedule.json').read_bytes())
                ledger.write_bytes((AUDIT/'original_ec0_infra_groups.jsonl').read_bytes())
                rows=copy.deepcopy(source)
                if bad:rows[0]['seed']+=1
                episodes.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                with patch.dict(os.environ,{'MCVLA_EPISODE_LOG':str(episodes),'MCVLA_INFRA_GROUP_LOG':str(ledger)}):
                    audit=runtime.Boundaries(root,'ecLs7',queue.jobs()['ecLs7'])
                    if bad:
                        with self.assertRaisesRegex(RuntimeError,'task/seed mismatch'):audit.after_update(metrics,1)
                    else:
                        audit.after_update(metrics,1)
                        self.assertTrue(json.loads((root/'ecLs7_first_update_acceptance.json').read_text())['accepted'])
                        with self.assertRaisesRegex(RuntimeError,'Repeated/missing'):audit.after_update(metrics,1)

    def test_real_trainer_hook_checks_start_round_and_update_count(self):
        from omegaconf import OmegaConf
        previous=Path.cwd()
        try:
            os.chdir(ROOT/'third_party/GROW/third_party/OpenHA')
            from verl.trainer.ppo.ray_trainer import RayPPOTrainer
        finally:
            os.chdir(previous)
        cfg=OmegaConf.create(json.loads((AUDIT/'ecLs7_resolved_config.json').read_text()))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);job=queue.jobs()['ecLs7']
            runtime.write(root/'plan.json',{'jobs':{'ecLs7':job}})
            (root/'paired_schedule.json').write_bytes((AUDIT/'paired_schedule.json').read_bytes())
            for rank in range(8):
                runtime.write(root/f'bindings/ecLs7_rank{rank}.json',dict(rank=rank,device_uuid=f'CPU-test-device-{rank}'))
            wanted={(r['round'],r['env_id']):r['task'] for r in queue.schedule()}
            env=SimpleNamespace(_round=150,_task_for=lambda eid,r:wanted[r,eid])
            trainer=SimpleNamespace(config=cfg,global_steps=0,total_training_steps=25,
                                    envs=SimpleNamespace(envs=env))
            variables={**queue.core.CLEAN,**queue.training_env('ecLs7'),
                       'MCVLA_REMAINING_AUDIT':temp,'MCVLA_RUN_TAG':'ecLs7'}
            with patch.dict(os.environ,variables),patch.object(runtime,'_TRAINER_INSTALLED',False),\
                 patch.object(RayPPOTrainer,'_load_checkpoint',RayPPOTrainer._load_checkpoint),\
                 patch.object(RayPPOTrainer,'fit',RayPPOTrainer.fit),\
                 patch.object(health,'_context',health._context),\
                 patch.object(health,'after_update',health.after_update):
                runtime.install_trainer()
                RayPPOTrainer._load_checkpoint(trainer)
                self.assertTrue(json.loads((root/'ecLs7_runtime_acceptance.json').read_text())['accepted'])
                env._round=149
                with self.assertRaisesRegex(RuntimeError,'wrong round'):
                    RayPPOTrainer._load_checkpoint(trainer)
                env._round=150;trainer.total_training_steps=26
                with self.assertRaisesRegex(RuntimeError,'number of RL updates'):
                    RayPPOTrainer._load_checkpoint(trainer)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RemainingTests))
    runtime.write(AUDIT/'cpu_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),GPU_interactions=0))
    raise SystemExit(0 if result.wasSuccessful() else 1)
