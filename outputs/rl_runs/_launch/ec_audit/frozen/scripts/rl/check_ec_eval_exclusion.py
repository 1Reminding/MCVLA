"""Check shared evaluation exclusions and pass@8 coverage without a simulator."""
import json
from pathlib import Path
import tempfile

import numpy as np

import analyze_ckpt
from analyze_clean import compare, evaluation_exclusions, model
from check_ec_pipeline import passk


def main():
    cat = {'mine_block:a': 'mine', 'mine_block:b': 'mine'}
    tests = set(cat)
    old_root = analyze_ckpt.RUNS
    with tempfile.TemporaryDirectory(prefix='ec-eval-check-') as tmp:
        analyze_ckpt.RUNS = Path(tmp)
        try:
            for name in ('', 'e4', 'ec0'):
                suffix = '_' + name if name else ''
                path = Path(tmp) / f'eval_example_s0_atlas{suffix}_c0' / 'episodes.jsonl'
                path.parent.mkdir()
                rows = []
                for i in range(16):
                    task = 'mine_block:a' if i < 8 else 'mine_block:b'
                    # Failures differ by model; a recovered first attempt stays valid.
                    invalid = (name == 'e4' and i == 0) or (name == 'ec0' and i == 1)
                    rows.append(dict(split='val', env_id=i, task=task, seed=100+i,
                                     won=not invalid and (name == 'ec0' or i >= 8),
                                     eval_invalid=invalid, infra_error=invalid,
                                     eval_retry_count=int(invalid or i == 2)))
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            excluded, report = evaluation_exclusions(['', 'e4', 'ec0'])
            assert excluded == {('mine_block:a', 100), ('mine_block:a', 101)}
            data = {n: model(n, cat, tests, set(), excluded)['unseen'] for n in ('', 'e4', 'ec0')}
            assert all(len(d) == 14 for d in data.values())
            assert set(data['']) == set(data['e4']) == set(data['ec0'])
            assert ('atlas', '0', 2) in data['e4']  # Successful whole-episode retry retained.
            weights = {'mine': 10}
            result = compare(data['e4'], data['ec0'], weights, 'synthetic exclusion check')
            assert np.allclose(result['weighted'], [.5, 1.])  # Task weighting, not6/14 vs8/14.
            scores = passk(data['e4'], weights)
            assert scores['families']['mine']['pass8_complete_tasks'] == 1
            assert scores['weighted_pass8'] == 1.
            assert scores['weighted_pass1'] == .5
            # With no exclusions the old8-episode estimand is unchanged.
            clean = {('atlas','0', i): ('mine_block:b', 'mine', float(i % 2)) for i in range(8)}
            clean_scores = passk(clean, weights)
            assert clean_scores['weighted_pass1'] == .5 and clean_scores['weighted_pass8'] == 1.
            print(json.dumps({'passed': True, 'excluded_union': report,
                              'all_models_retain_same_14_pairs': True,
                              'successful_retry_retained': True,
                              'task_weighting_with_missing_pairs': True,
                              'pass8_only_complete_tasks': True}, indent=2))
        finally:
            analyze_ckpt.RUNS = old_root


if __name__ == '__main__':
    main()
