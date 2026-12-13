"""Read-only checks of completed e4bF evaluation slots; no new interactions."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
OUT = ROOT / 'outputs/analysis/ec_progress_20261209T0200Z'
RUNS = ROOT / 'outputs/rl_runs'
CONTROL = RUNS / '_launch/ec_followup_resume_20261209'
sys.path.insert(0, str(ROOT / 'scripts/rl'))
import run_ec_pipeline as core


def rows_at(path):
    if not path.exists():
        return []
    # The writer may be appending the final line during this read.
    lines = path.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith('\n') and line.strip()]


def alive(record):
    path = Path(f"/proc/{record['pid']}/stat")
    if not path.exists():
        return False
    fields = path.read_text().rsplit(')', 1)[1].split()
    return fields[0] != 'Z' and fields[19] == record['proc_start_ticks']


state = json.loads((CONTROL / 'status.json').read_text())
process = json.loads((CONTROL / 'process.json').read_text())
count = complete = checked = invalid = retries = state_diffs = 0
chunks = []
for tag, filename, n_chunks, base in [
    ('atlas', 'atlas_tasks.json', 15, 50000017),
    ('r4probe2', 'r4_probe_tasks.json', 8, 40000003),
    ('etr', 'clean_eval_trained_nosmelt.json', 15, 60000011),
]:
    tasks = json.loads((ROOT / 'configs' / filename).read_text())
    for n in range(n_chunks):
        folder = f'eval_r2_grow_s0_{tag}_ebf_c{n}'
        rows = [r for r in rows_at(RUNS / folder / 'episodes.jsonl') if r['split'] == 'val']
        if not rows:
            continue
        expected = Counter((task, base + j * 8 + k)
                           for j, task in enumerate(tasks[n::n_chunks]) for k in range(8))
        actual = Counter((r['task'], r['seed']) for r in rows)
        assert not (actual - expected), f'Unexpected/duplicate scheduled slot: {folder}'
        before = {(r['task'], r['seed']): r for r in rows_at(
            RUNS / f'eval_r2_grow_s0_{tag}_e4_c{n}' / 'episodes.jsonl') if r['split'] == 'val'}
        for row in rows:
            assert not row.get('hinted'), folder
            retries += int(row.get('eval_retry_count', 0))
            if row.get('eval_invalid'):
                assert row.get('infra_error') and not row['won'] and row['eval_retry_count'] == 1, folder
                invalid += 1
                continue
            assert core.valid_terminal(row), (folder, row['task'], row['seed'])
            assert row.get('paired_init') and row['effective_reset_seed'] == row['seed'] == row['callback_rng_seed'], folder
            old = before[(row['task'], row['seed'])]
            if not old.get('eval_invalid'):
                assert row['task_config_sha256'] == old['task_config_sha256'], folder
                checked += 1
                state_diffs += row['initial_state_sha256'] != old['initial_state_sha256']
        count += len(rows)
        complete += actual == expected
        chunks.append({'folder': folder, 'completed': len(rows), 'scheduled': sum(expected.values())})

result = dict(
    checked_at=datetime.now(ZoneInfo('America/Los_Angeles')).isoformat(),
    control=str(CONTROL), phase=state['phase'], controller_pid=process['pid'],
    controller_alive=alive(process), children_alive={r['name']: alive(r) for r in state.get('children', [])},
    STOP_requested=(CONTROL / 'STOP_REQUESTED.json').exists(), logical_model='e4bF', alias='ebf',
    completed_scheduled_slots=count, scheduled=2392, completed_chunks=complete, total_chunks=38,
    valid_terminal_and_config_pairs_checked=checked, invalid=invalid, retries=retries,
    actual_state_hash_differences=state_diffs, free_TiB=shutil.disk_usage(ROOT).free / 2**40,
    chunks=chunks, note='Partial evaluation is monitored for health only; no performance extrapolation.',
)
text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
(OUT / 'live_status.json').write_text(text)
(CONTROL / 'startup_progress_acceptance.json').write_text(text)
print(text)
