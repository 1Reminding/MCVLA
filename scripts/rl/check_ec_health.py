"""CPU boundary/fault tests for the predeclared EC section8 health stops."""
from __future__ import annotations
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from mcvla.rl import ec_health as health


def episodes(wins, call=1):
    return [dict(split='val', call=call, task=f'probe:{i//2}', seed=i,
                 won=i < wins, task_config_sha256=f'{i:064x}') for i in range(64)]


class HealthTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.current = self.root/'current.jsonl'
        self.previous = self.root/'previous.jsonl'
        self.audit = self.root/'audit'
        self.env = patch.dict(os.environ, {
            'MCVLA_EC_HEALTH_STAGE': '1', 'MCVLA_EC_HEALTH_DIR': str(self.audit),
            'MCVLA_EPISODE_LOG': str(self.current),
            'MCVLA_EC_HEALTH_PREVIOUS_EPISODES': str(self.previous)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def write(self, path, rows):
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

    def first5(self, entropy):
        for step in range(1,6):
            health.after_update({'actor/entropy_loss': entropy, 'episode/success_rate': .5}, step)

    def consolidation(self, stage, before, after, *, invalid=False):
        os.environ['MCVLA_EC_HEALTH_STAGE'] = str(stage+1)
        # Earlier validation must not be mistaken for the pre-SFT endpoint.
        self.write(self.previous, episodes(1, call=1)+episodes(before, call=2))
        rows = episodes(after)
        if invalid:
            rows[63]['eval_invalid'] = True
        self.write(self.current, rows)
        health.after_initial_validation()
        return json.loads((self.audit/f'consolidation{stage}.json').read_text())

    def test_disabled_no_io_or_metrics_requirement(self):
        os.environ['MCVLA_EC_HEALTH_STAGE'] = ''
        health.after_initial_validation()
        health.after_update({}, 999)
        self.assertFalse(self.audit.exists())

    def test_entropy_strict_boundary_and_stop_after_five(self):
        self.first5(.30)
        self.assertFalse((self.audit/'STOP.json').exists())
        os.environ['MCVLA_EC_HEALTH_STAGE'] = '2'
        for step in range(1,5):
            health.after_update({'actor/entropy_loss': .299, 'episode/success_rate': .5}, step)
        self.assertFalse((self.audit/'STOP.json').exists())
        with self.assertRaisesRegex(RuntimeError, 'first5 mean entropy'):
            health.after_update({'actor/entropy_loss': .299, 'episode/success_rate': .5}, 5)
        self.assertEqual(len(json.loads((self.audit/'stage2_first5.json').read_text())['updates']),5)
        self.assertTrue((self.audit/'STOP.json').exists())

    def test_consecutive_exact_seven_drop(self):
        first = self.consolidation(1,40,33)
        self.assertEqual(first['lost_wins'],7)
        self.assertEqual(first['consecutive_large_drops'],1)
        with self.assertRaisesRegex(RuntimeError, 'Two consecutive SFT'):
            self.consolidation(2,35,28)
        self.assertEqual(json.loads((self.audit/'consolidation2.json').read_text())['consecutive_large_drops'],2)

    def test_recovery_or_invalid_pair_breaks_streak(self):
        self.consolidation(1,40,33)
        second = self.consolidation(2,40,34)
        self.assertEqual(second['consecutive_large_drops'],0)
        self.consolidation(3,40,33)
        fourth = self.consolidation(4,40,20,invalid=True)
        self.assertEqual(fourth['paired_valid'],63)
        self.assertFalse(fourth['eligible_for_64_episode_guard'])
        self.assertEqual(fourth['consecutive_large_drops'],0)
        self.consolidation(5,40,33)
        sixth = self.consolidation(6,40,40)
        self.assertEqual(sixth['consecutive_large_drops'],0)
        self.assertFalse((self.audit/'STOP.json').exists())

    def test_pairing_and_config_mismatch_detected(self):
        a,b = episodes(40),episodes(33)
        b[0]['seed'] = 1234
        with self.assertRaisesRegex(RuntimeError,'task/seed mismatch'):
            health.compare_validation(a,b)
        b = episodes(33)
        b[0]['task_config_sha256'] = 'different'
        with self.assertRaisesRegex(RuntimeError,'configuration mismatch'):
            health.compare_validation(a,b)

    def test_real_e4_validation_protocol(self):
        path = ROOT/'outputs/rl_runs/e4/episodes.jsonl'
        a = health.validation_rows(path, initial=True)
        b = health.validation_rows(path)
        result = health.compare_validation(a,b)
        self.assertEqual((result['paired_valid'], result['paired_before_wins'], result['paired_after_wins']), (64,31,39))

    def test_actual_trainer_boundary_hook_order(self):
        trainer = ROOT/'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL/verl/trainer/ppo/ray_trainer.py'
        tree = ast.parse(trainer.read_text())
        fit = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='fit')
        calls = [(n.func.id,n.lineno) for n in ast.walk(fit) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {'after_initial_validation','after_update'}]
        self.assertEqual(sorted(n for n,l in calls), ['after_initial_validation','after_update'])
        initial_line = dict(calls)['after_initial_validation']
        update_line = dict(calls)['after_update']
        val_only = next(n for n in ast.walk(fit) if isinstance(n,ast.If) and 'val_only' in ast.unparse(n.test))
        loop = next(n for n in ast.walk(fit) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='epoch')
        increment = [n for n in ast.walk(fit) if isinstance(n,ast.AugAssign) and ast.unparse(n.target)=='self.global_steps' and n.lineno>update_line]
        self.assertLess(initial_line,val_only.lineno)
        self.assertLess(initial_line,loop.lineno)
        self.assertTrue(increment)
        self.assertLess(update_line,min(n.lineno for n in increment))


if __name__ == '__main__':
    unittest.main()
