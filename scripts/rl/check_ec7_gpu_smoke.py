"""Audit the two real eight-GPU fault-injection updates before a fresh e4 run."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from ec_training_diagnostics import parse_log

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'outputs/rl_runs/_launch/ec_audit'


def main():
    run = ROOT / 'outputs/rl_runs/e7smk'
    rows = [json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines()]
    assert len(rows) == 128 and all(r['split'] == 'train' for r in rows)
    assert len({(r['round'],r['env_id']) for r in rows}) == 128
    assert all(r['terminal_protocol_version'] == 2 and r['done_on_death_enabled'] is False for r in rows)
    faults = {(r['round'],r['env_id']) for r in rows if r['infra_error']}
    assert faults == {(0,0),(1,8)}, faults
    bad = [r for r in rows if r['infra_error']]
    assert all(not r['won'] and r['terminal_reason']=='infra_error' and r['worker_rebuilt'] for r in bad)
    ledger = [json.loads(line) for line in (AUDIT/'smoke_infra_groups.jsonl').read_text().splitlines()]
    assert {(r['round'],r['group_id']) for r in ledger} == {(0,0),(1,1)} and len(ledger)==2
    metrics, diagnostic = parse_log(run/'train.log', 'e7smk', expected_steps=2, allow_partial=False)
    frames = {}
    for path in (ROOT/'outputs/rl_runs/e7smk_frames').glob('*/meta.json'):
        m=json.loads(path.read_text())
        key=(m['round'],m['env_id'])
        assert key not in frames
        frames[key]=(m,path.parent)
    checks=[]
    for round_idx, log in enumerate(metrics):
        group=[r for r in rows if r['round']==round_idx]
        valid=[r for r in group if not r['excluded_from_update']]
        excluded=[r for r in group if r['excluded_from_update']]
        assert len(group)==64 and len(valid)==56 and len(excluded)==8
        assert {r['env_id']//8 for r in excluded} == {round_idx}
        valid_rows=sum(r['turns'] for r in valid)
        excluded_rows=sum(r['turns'] for r in excluded)
        assert log['trajectory_count']==56
        assert log['infra_groups_excluded']==1 and log['infra_groups_excluded_cumulative']==round_idx+1
        assert log['infra_valid_rows']==valid_rows and log['real_rollout_rows']==valid_rows
        assert log['infra_excluded_rows']==excluded_rows
        assert valid_rows > 256 and log['real_actor_rows']==256
        assert log['grad_norm']>0
        success=sum(bool(r['won']) for r in valid)/56
        assert abs(log['train_success_rate']-success)<=.00051
        for row in valid:
            meta, path=frames[(row['round'],row['env_id'])]
            assert meta['task']==row['task'] and meta['seed']==row['seed']
            assert bool(meta['won'])==bool(row['won']) and len(meta['actions'])==row['turns']
            assert len(meta['turn_ends'])==len(meta['actions'])+1
            assert all((path/f't{i:03d}.jpg').is_file() for i in range(len(meta['actions'])+1))
        checks.append(dict(round=round_idx,scheduled=64,retained=56,excluded=8,
                           valid_rows=valid_rows,excluded_rows=excluded_rows,
                           sampled_actor_rows=256,grad_norm=log['grad_norm'],
                           success_rate_valid_groups=success))
    report=dict(accepted=True,completed_utc=datetime.now(timezone.utc).isoformat(),
                two_optimizer_updates=True,checks=checks,diagnostic=diagnostic,
                failure_reasons=[{k:r.get(k) for k in ('round','env_id','error_reason','error_kind','worker_rebuilt','worker_respawns')} for r in bad],
                default_respawn_protocol=True,valid_frames_aligned=True,
                actual_observed_steps=sum(r['steps'] for r in rows),
                observed_steps_are_lower_bound=True,
                failed_group_success_episodes=sum(bool(r['won']) for r in rows if r['excluded_from_update']),
                formal_training_episodes=0,disk_free_GiB=shutil.disk_usage(ROOT).free/2**30)
    (AUDIT/'section7_gpu_smoke_acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
