"""CPU checks for section-7 environment recovery and group exclusion.

Run with .venv-rl and scripts/env.sh. No Java process, model or GPU is created.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT / "third_party/GROW/third_party/OpenHA")
from mcvla.rl.grow_env import GrowEnvCore, GrowMultiProcessEnv, ProcWorker
from mcvla.rl.grow_manager import GrowEnvironmentManager
from mcvla.rl.infra_policy import (EnvironmentInfrastructureError, append_excluded_groups,
                                  enforce_exclusion_budget)


def expect_error(kind, fn):
    try:
        fn()
    except kind as exc:
        return exc
    raise AssertionError(f"Expected {kind.__name__}")


def info_for(env_id, *, fault=False, won=True, steps=12):
    return {"task_name": f"kill_entity:task{env_id // 8}", "task_description": "test task",
            "task_text_plain": "test task", "won": won and not fault, "step_count": steps,
            "infra_error": fault, "error_reason": "injected disconnect" if fault else None,
            "family": "kill", "terminal_protocol_version": 2, "done_on_death_enabled": False,
            "steps_lower_bound": fault, "terminal_reason": "infra_error" if fault else "success"}


def manager_fixture(count=64, group_n=8, train=True):
    class Environments:
        def __init__(self):
            self.env_num, self.group_n, self.num_processes, self.is_train = count // group_n, group_n, count, train
            self.env_round = {i: 7 if train else 0 for i in range(count)}
            self.env_seed = {i: 700021 + i // group_n for i in range(count)}
            self.env_reset_kwargs = {i: {"task_name": f"kill_entity:task{i // group_n}",
                "seed": self.env_seed[i], "round": self.env_round[i], "train_seq": 0 if train else None}
                for i in range(count)}
            self.schedule_rows = None
        def sched_update(self, rows):
            self.schedule_rows = rows
    manager = GrowEnvironmentManager(Environments(), lambda texts: ([{}], [True]), None)
    manager.make_obs_view = lambda env_id, image, info: {"image": image, "text": info.get("task_description", "")}
    return manager


def batches(manager, faults=(), empty=()):
    infos, rows = [], []
    for env_id in range(manager.envs.num_processes):
        info = info_for(env_id, fault=env_id in faults)
        manager._last_info[env_id] = info
        infos.append([] if env_id in empty else [info])
        rows.append([] if env_id in empty else [{"active_masks": True}])
    return infos, rows


def group_exclusion_tests(directory):
    log, ledger = directory / "episodes.jsonl", directory / "groups.jsonl"
    with patch.dict(os.environ, {"MCVLA_INFRA_POLICY": "exclude_group", "MCVLA_EPISODE_LOG": str(log),
                                "MCVLA_INFRA_GROUP_LOG": str(ledger)}):
        manager = manager_fixture()
        infos, rows = batches(manager, faults=(15,), empty=(15,))
        success = manager.success_evaluator(total_infos=infos, total_batch_list=rows)
        assert len(success["success_rate"]) == 56 and sum(success["success_rate"]) == 56
        assert manager._mcvla_infra_excluded_env_ids == set(range(8, 16))
        assert all(row[0]["mcvla_infra_excluded"] == (8 <= i < 16) for i, row in enumerate(rows) if row)
        raw = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(raw) == 64 and sum(row["excluded_from_update"] for row in raw) == 8
        assert raw[15]["turns"] == 0 and raw[15]["infra_error"] and not raw[15]["won"]
        assert raw[8]["won"] == 1 and raw[8]["excluded_from_update"]
        assert len(manager.envs.schedule_rows) == 56
        saved = json.loads(ledger.read_text())
        assert saved["env_ids"] == list(range(8, 16)) and saved["round"] == 7
        assert saved["train_seq"] == 0 and saved["seed"] == 700022
        assert append_excluded_groups(str(ledger), [saved]) == 1
        # Same global run/round/group cannot count twice at segment/restart boundaries.
        other = manager_fixture()
        other_infos, other_rows = batches(other, faults=(15,))
        other.success_evaluator(total_infos=other_infos, total_batch_list=other_rows)
        assert other._mcvla_infra_stats["mcvla/infra_groups_excluded_cumulative"] == 1
        infos, rows = batches(manager, faults=(0, 8))
        manager.success_evaluator(total_infos=infos, total_batch_list=rows)
        infos, rows = batches(manager, faults=(0, 8, 16))
        exc = expect_error(RuntimeError, lambda: manager.success_evaluator(total_infos=infos, total_batch_list=rows))
        assert "iteration=3" in str(exc)
        assert len(log.read_text().splitlines()) == 4 * 64, "Threshold must retain the complete raw batch"
    for current, cumulative in ((0, 0), (2, 36), (1, 35)):
        enforce_exclusion_budget(current, cumulative)
    for current, cumulative in ((3, 3), (0, 37), (2, 37)):
        expect_error(RuntimeError, lambda: enforce_exclusion_budget(current, cumulative))
    cross_segment = directory / "cross_segment.jsonl"
    for round_index in range(37):
        count = append_excluded_groups(str(cross_segment), [{"train_seq": 0, "round": round_index, "group_id": 0}])
        if round_index < 36:
            enforce_exclusion_budget(1, count)
        else:
            expect_error(RuntimeError, lambda: enforce_exclusion_budget(1, count))
    corrupt = directory / "corrupt.jsonl"
    corrupt.write_text("{broken\n")
    expect_error(ValueError, lambda: append_excluded_groups(str(corrupt), []))
    return {"raw_episodes": 64, "excluded_members": 8, "valid_success_count": 56,
            "empty_reset_audited": True, "segment_dedup": True, "thresholds_exact": True}


def core_fixture(states, *, quarantine=True, max_steps=8):
    core = GrowEnvCore.__new__(GrowEnvCore)
    core.exclude_infra_group, core.strict_episode_budget = quarantine, True
    core.done, core.won, core.terminal_reason, core.step_count, core.subgoal_reward = False, False, None, 0, 0
    core.last_health, core.initial_deaths, core.last_deaths = 20., 0., 0.
    core.environment_terminated = core.environment_truncated = core.done_on_death_enabled = False
    core.max_steps, core.noop, core._dump, core.paired_init = max_steps, {}, None, False
    core.rows, core.turn_ends = [{}], [0]
    core.task_name, core.task_description, core.fam, core.hint, core.task_text_plain = "kill_entity:witch", "witch", "kill", "", "witch"
    core.seed, core.round_idx, core.train_seq = 700027, 7, 0
    core._last_valid_obs = np.zeros((2, 2, 3), dtype=np.uint8)
    core._record = lambda info, attack: core.rows.append(info)
    core._phi_summary = lambda: {}
    core.close = lambda: None
    states = iter(states)
    core.env = SimpleNamespace(step=lambda action: (None, *next(states)))
    return core


def transition(health=20., deaths=0, reward=0., **extra):
    return reward, False, False, {"health": health, "custom": {"deaths": deaths},
                                  "pov": np.ones((2, 2, 3), dtype=np.uint8), **extra}


def core_tests():
    actions = {"env_actions": [{}, {}, {}, {}], "valid": True}
    death_states = [transition(0., 1), transition(20., 1), transition(20., 1), transition(20., 1)]
    core = core_fixture(death_states)
    _, reward, done, info = core.step(actions)
    assert not done and reward == 0 and info["step_count"] == 4 and info["last_deaths"] == 1
    assert not info["done_on_death_enabled"] and info["terminal_protocol_version"] == 2
    limited = core_fixture(death_states, max_steps=4)
    assert limited.step(actions)[2] and limited.terminal_reason == "time_limit"
    # All healthy transitions retain identical observations/actions/rewards/done.
    healthy = [transition(), transition(), transition(), transition(reward=1.)]
    legacy, current = core_fixture(copy.deepcopy(healthy), quarantine=False), core_fixture(copy.deepcopy(healthy))
    before, after = legacy.step(actions), current.step(actions)
    assert np.array_equal(before[0], after[0]) and before[1:3] == after[1:3]
    assert before[3]["step_count"] == after[3]["step_count"] == 4
    invalid_states = [transition(health=float("nan")), transition(deaths=float("inf")),
                      transition(reward=float("nan")), transition(error="raw MineStudio error")]
    for invalid in invalid_states:
        failed = core_fixture([transition(), invalid])
        exc = expect_error(EnvironmentInfrastructureError, lambda: failed.step(actions))
        state = failed.infrastructure_state("step")
        assert state["info"]["step_count"] == 1 and not state["info"]["won"]
        assert state["info"]["infra_error"] and state["info"]["steps_lower_bound"]
        assert np.array_equal(state["observation"], np.ones((2, 2, 3), dtype=np.uint8))
        assert exc.details.get("error_kind") in ("info_error", "invalid_numeric")
    return {"death_respawns_continue": True, "budget_retained": True,
            "healthy_transitions_equal": True, "numeric_and_info_fault_cases": len(invalid_states),
            "partial_action_steps_preserved": True}


def worker_tests():
    with patch.dict(os.environ, {"MCVLA_INFRA_POLICY": "exclude_group", "MCVLA_FAULT_INJECTION_FILE": ""}):
        for failure in ("timeout", "disconnect", "remote_infra", "programming_error"):
            calls = []
            worker = ProcWorker.__new__(ProcWorker)
            worker.env_id, worker._lock, worker.respawns = 2, threading.Lock(), 0
            worker._episode_kwargs, worker._step_calls = {}, 0
            def receive():
                if failure == "disconnect":
                    raise EOFError("closed connection")
                if failure == "remote_infra":
                    return False, {"infra_error": True, "error_reason": "raw error", "original_error": "original"}
                return False, "unrelated programming failure"
            worker.conn = SimpleNamespace(send=lambda request: calls.append(request), poll=lambda timeout: failure != "timeout", recv=receive)
            def recover(reason):
                worker.respawns += 1
                return {"worker_rebuilt": True, "worker_respawns": worker.respawns}
            worker._recover = recover
            exc = expect_error(RuntimeError, lambda: worker.call("step", {"env_actions": [{}]}, timeout=.01))
            assert len(calls) == 1, "An action was replayed after process recovery"
            if failure == "programming_error":
                assert not isinstance(exc, EnvironmentInfrastructureError) and worker.respawns == 0
            else:
                assert isinstance(exc, EnvironmentInfrastructureError) and worker.respawns == 1
    return {"transport_and_remote_faults": 3, "no_step_replay": True, "programming_errors_still_fatal": True}


def real_process_transport_tests(directory):
    """Use real sockets, PIDs and killpg recovery with a tiny fake environment."""
    from multiprocessing.connection import Listener
    journal = directory / "transport_calls.jsonl"
    child = """
import json, os, sys, time
from multiprocessing.connection import Client
conn = Client(sys.argv[1], family='AF_UNIX', authkey=b'ec7-test')
while True:
    name, args = conn.recv()
    with open(sys.argv[2], 'a') as stream:
        stream.write(json.dumps({'pid': os.getpid(), 'name': name}) + '\\n')
    if name == 'step' and args[0]['fault'] == 'timeout':
        time.sleep(2)
        conn.send((True, 'late response'))
    elif name == 'step' and args[0]['fault'] == 'disconnect':
        conn.close()
        break
    elif name == 'step':
        conn.send((False, {'infra_error': True, 'error_reason': 'synthetic info error', 'state': {'info': {'step_count': 2}}}))
    else:
        conn.send((True, {'pid': os.getpid(), 'name': name}))
"""
    with patch.dict(os.environ, {"MCVLA_INFRA_POLICY": "exclude_group", "MCVLA_FAULT_INJECTION_FILE": ""}):
        worker = ProcWorker.__new__(ProcWorker)
        worker.env_id, worker._lock, worker.respawns = 7, threading.Lock(), 0
        worker._episode_kwargs, worker._step_calls = {}, 0
        def spawn():
            address = str(directory / f"pipe{worker.respawns}")
            listener = Listener(address, family="AF_UNIX", authkey=b"ec7-test")
            listener._listener._socket.settimeout(10)
            worker.proc = subprocess.Popen([sys.executable, "-c", child, address, str(journal)], start_new_session=True)
            try:
                worker.conn = listener.accept()
            finally:
                listener.close()
        worker._spawn = spawn
        worker._spawn()
        try:
            for failure in ("timeout", "disconnect", "info_error"):
                old_process = worker.proc
                exc = expect_error(EnvironmentInfrastructureError, lambda: worker.call("step", {"fault": failure}, timeout=.1))
                assert old_process.poll() is not None and worker.proc.pid != old_process.pid
                assert exc.details["worker_rebuilt"]
                response = worker.call("ready", timeout=5)
                assert response["name"] == "ready" and response["pid"] == worker.proc.pid
            assert worker.respawns == 3
        finally:
            worker.terminate()
    calls = [json.loads(line) for line in journal.read_text().splitlines()]
    assert sum(row["name"] == "step" for row in calls) == 3
    return {"real_process_failures": 3, "old_processes_dead": True,
            "new_pids_verified": True, "late_responses_isolated": True, "steps_never_replayed": True}


def manager_recovery_tests(directory):
    with patch.dict(os.environ, {"MCVLA_INFRA_POLICY": "exclude_group", "MCVLA_EPISODE_LOG": str(directory / "eval.jsonl")}):
        manager = manager_fixture(count=1, group_n=1, train=False)
        manager.envs.reset_single = lambda env_id: (_ for _ in ()).throw(EnvironmentInfrastructureError("initial reset failed"))
        view, info = manager.reset_one(0)
        assert info["infra_error"] and info["invalid_observation"] and info["step_count"] == 0
        assert view["image"].shape == (224, 224, 3) and not info["won"]
        retries = []
        def retry(env_id):
            retries.append(dict(manager.envs.env_reset_kwargs[env_id]))
            raise EnvironmentInfrastructureError("retry reset failed")
        manager.envs.retry_single = retry
        _, info = manager.retry_episode(0)
        assert info["eval_invalid"] and info["eval_retry_count"] == 1 and not info["won"]
        assert retries[0]["seed"] == manager.envs.env_seed[0]
        expect_error(RuntimeError, lambda: manager.retry_episode(0))
        manager.success_evaluator(total_infos=[[]], total_batch_list=[[]])
        raw = [json.loads(line) for line in (directory / "eval.jsonl").read_text().splitlines()]
        attempts = [json.loads(line) for line in (directory / "eval.jsonl.infra_attempts.jsonl").read_text().splitlines()]
        assert len(raw) == 1 and raw[0]["eval_retry_count"] == 1 and raw[0]["eval_invalid"]
        assert len(attempts) == 2 and [row["attempt"] for row in attempts] == [0, 1]
        assert all("steps" in row and "turns" in row and "error_reason" in row for row in attempts)
        # A partially executed block can be more recent than the cached observation.
        manager = manager_fixture(count=1, group_n=1)
        original_image = np.zeros((2, 2, 3), dtype=np.uint8)
        manager.envs.reset_single = lambda env_id: (original_image, info_for(0, steps=0))
        manager.reset_one(0)
        state = {"observation": np.ones_like(original_image), "info": {**info_for(0, steps=6), "won": True}}
        def step(env_id, action):
            raise EnvironmentInfrastructureError("partial block failed", details={"state": state, "original_error": "raw", "worker_rebuilt": True})
        manager.envs.step_single = step
        view, reward, done, info = manager.step_one(0, "noop")
        assert bool(done) and float(reward) == 0 and info["step_count"] == 6 and not info["won"]
        assert not info["invalid_observation"] and info["steps_lower_bound"] and info["worker_rebuilt"]
        assert np.array_equal(view["image"], np.ones_like(original_image))
    return {"reset_failure_placeholder": True, "same_seed_retry_once": True,
            "both_attempts_audited": True, "partial_state_wins_over_cache": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "outputs/rl_runs/_launch/ec7_environment_cpu_acceptance.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mcvla_ec7_") as temporary:
        directory = Path(temporary)
        report = {"passed": True, "cpu_only": True, "minecraft_launched": False, "gpu_used": False,
                  "group_exclusion": group_exclusion_tests(directory), "core_semantics": core_tests(),
                  "procworker": worker_tests(), "real_process_transport": real_process_transport_tests(directory),
                  "manager_recovery": manager_recovery_tests(directory)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": True, "report": args.out}))


if __name__ == "__main__":
    main()
