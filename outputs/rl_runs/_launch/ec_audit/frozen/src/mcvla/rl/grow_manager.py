"""MTRL 的环境管理器适配：GROW 提示词（无历史）+ 动作块解码。依赖 MTRL 的 agent_system（只在 .venv-rl 中可用）。"""
from __future__ import annotations

import os
import json
import time
from pathlib import Path

import numpy as np

from agent_system.environments.base import EnvironmentManagerBase, to_numpy

from mcvla.rl.grow_env import GrowMultiProcessEnv, grow_projection, _jsonable
from mcvla.rl.grow_io import grow_chat
from mcvla.rl.grow_history import HistoryBuffer
from mcvla.rl.paired_init import PAIRED_INIT_FIELDS
from mcvla.rl.infra_policy import (EnvironmentInfrastructureError, exclude_group_enabled,
                                  append_excluded_groups, enforce_exclusion_budget)


class GrowEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs: GrowMultiProcessEnv, projection_f, config):
        super().__init__(envs, projection_f, config)
        self.num_envs = envs.env_num  # rollout 循环会再乘以 group_n
        self._task_text = {}
        self.history_enabled = os.environ.get("MCVLA_HISTORY", "") == "1"
        self._history = {}
        self._last_obs, self._last_info, self._eval_attempt = {}, {}, {}
        self._episode_turns = {}
        self._mcvla_infra_excluded_env_ids = set()
        self._mcvla_infra_stats = {}

    def make_obs_view(self, env_id: int, img, info: dict):
        import hashlib

        self._task_text[env_id] = info.get("task_description", self._task_text.get(env_id, ""))
        if "task_text_plain" in info:
            self._plain_text = getattr(self, "_plain_text", {})
            self._plain_text[env_id] = info["task_text_plain"]
        plain = getattr(self, "_plain_text", {}).get(env_id)
        # anchor 只用于 GiGPO 判断「状态完全相同」：用画面字节的 MD5 代替整张图（语义相同，避免巨大元组哈希）
        anchor = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest() if img is not None else ""
        view = {"text": grow_chat(self._task_text[env_id]), "image": [img], "anchor": anchor}
        if self.history_enabled:
            history = self._history.setdefault(env_id, HistoryBuffer())
            view["text"], view["image"] = history.view(self._task_text[env_id], img)
        if plain is not None and plain != self._task_text[env_id]:
            # 带特权提示的局：生成用带提示的提示词，训练用不带提示的（MCVLA_PROMPT_SWAP=1 时 rollout 循环替换）
            view["plain_text"] = (history.view(plain, img)[0] if self.history_enabled else grow_chat(plain))
        return view

    def reset_one(self, env_id: int):
        self._history.pop(env_id, None)
        self._last_obs.pop(env_id, None)
        self._last_info.pop(env_id, None)
        self._task_text.pop(env_id, None)
        getattr(self, "_plain_text", {}).pop(env_id, None)
        self._eval_attempt[env_id] = 0
        self._episode_turns[env_id] = 0
        try:
            obs, info = self.envs.reset_single(env_id)
        except EnvironmentInfrastructureError as exc:
            if not exclude_group_enabled():
                raise
            obs, info = self._infrastructure_failure(env_id, exc, "reset")
        self._remember(env_id, obs, info)
        return self.make_obs_view(env_id, obs, info), info

    def retry_episode(self, env_id: int):
        """One complete, fresh-process retry of the same evaluation task/seed."""
        if self.envs.is_train or self._eval_attempt.get(env_id, 0) >= 1:
            raise RuntimeError("Only one whole-episode evaluation retry is allowed")
        self._write_eval_attempt(env_id, self._last_info[env_id], final=False)
        self._history.pop(env_id, None)
        self._last_obs.pop(env_id, None)
        self._last_info.pop(env_id, None)
        self._eval_attempt[env_id] = 1
        self._episode_turns[env_id] = 0
        try:
            obs, info = self.envs.retry_single(env_id)
        except EnvironmentInfrastructureError as exc:
            obs, info = self._infrastructure_failure(env_id, exc, "reset")
        self._remember(env_id, obs, info)
        return self.make_obs_view(env_id, obs, info), info

    def _remember(self, env_id, obs, info):
        self._last_obs[env_id], self._last_info[env_id] = obs, dict(info)

    def _infrastructure_failure(self, env_id: int, exc: EnvironmentInfrastructureError, operation: str):
        details = exc.details
        state = details.get("state") or {}
        kw = getattr(self.envs, "env_reset_kwargs", {}).get(env_id, {})
        task = kw.get("task_name", "")
        info = {"task_name": task, "task_description": task.replace(":", " ").replace("_", " "),
                "task_text_plain": task.replace(":", " ").replace("_", " "),
                "step_count": 0, **self._last_info.get(env_id, {}), **state.get("info", {})}
        obs = state.get("observation")
        if obs is None:
            obs = self._last_obs.get(env_id)
        invalid_observation = obs is None
        if invalid_observation:
            # This view is only an interface placeholder. The collector never
            # sends an invalid reset observation to the model or to training.
            obs = np.zeros((224, 224, 3), dtype=np.uint8)
        info.update(won=False, infra_error=True, error_reason=str(exc),
                    terminal_reason="infra_error", terminal_protocol_version=2,
                    infra_policy="exclude_group", done_on_death_enabled=False,
                    steps_lower_bound=operation == "step", invalid_observation=invalid_observation,
                    is_action_valid=False, round=kw.get("round", self.envs.env_round.get(env_id)),
                    seed=kw.get("seed", self.envs.env_seed.get(env_id)), train_seq=kw.get("train_seq"),
                    eval_attempt=self._eval_attempt.get(env_id, 0),
                    eval_retry_count=self._eval_attempt.get(env_id, 0),
                    eval_invalid=not self.envs.is_train and self._eval_attempt.get(env_id, 0) >= 1)
        for key in ("error_kind", "original_error", "worker_rebuilt", "worker_rebuild_error", "worker_respawns"):
            if key in details:
                info[key] = details[key]
        if details.get("traceback"):
            info["error_traceback"] = details["traceback"]
        return obs, info

    def _write_eval_attempt(self, env_id: int, info: dict, *, final: bool):
        path = os.environ.get("MCVLA_INFRA_ATTEMPT_LOG")
        if not path and os.environ.get("MCVLA_EPISODE_LOG"):
            path = os.environ["MCVLA_EPISODE_LOG"] + ".infra_attempts.jsonl"
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            row = {"split": "val", "env_id": env_id, "seed": self.envs.env_seed.get(env_id),
                   "task": info.get("task_name"), "attempt": self._eval_attempt.get(env_id, 0),
                   "steps": int(info.get("step_count", 0)), "turns": self._episode_turns.get(env_id, 0),
                   "eval_retry_count": self._eval_attempt.get(env_id, 0),
                   "final": final, "time": time.time(), **info}
            with open(path, "a") as stream:
                stream.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")

    def step_one(self, env_id: int, text_action: str):
        actions, valids = self.projection_f([text_action])
        self._episode_turns[env_id] = self._episode_turns.get(env_id, 0) + 1
        try:
            next_obs, reward, done, info = self.envs.step_single(env_id, actions[0])
        except EnvironmentInfrastructureError as exc:
            if not exclude_group_enabled():
                raise
            next_obs, info = self._infrastructure_failure(env_id, exc, "step")
            reward, done = 0.0, True
        if self.history_enabled:
            self._history[env_id].advance(text_action)
        info["is_action_valid"] = to_numpy(bool(valids[0]))
        if exclude_group_enabled():
            info["eval_attempt"] = self._eval_attempt.get(env_id, 0)
            info["eval_retry_count"] = self._eval_attempt.get(env_id, 0)
            info["eval_invalid"] = bool(info.get("infra_error") and not self.envs.is_train and info["eval_attempt"] >= 1)
        self._remember(env_id, next_obs, info)
        return self.make_obs_view(env_id, next_obs, info), to_numpy(reward), to_numpy(done), info

    def success_evaluator(self, *args, **kwargs):
        """在基类的总成功率之外，按任务大类给出成功率，并把每局结果追加到 MCVLA_EPISODE_LOG（jsonl）。"""
        import json
        import os
        import time

        if exclude_group_enabled():
            return self._evaluate_with_infra_exclusion(kwargs["total_infos"], kwargs["total_batch_list"])
        success = super().success_evaluator(*args, **kwargs)
        total_infos, total_batch_list = kwargs["total_infos"], kwargs["total_batch_list"]
        fam_won, rows = {}, []
        self._call = getattr(self, "_call", 0) + 1
        for b in range(len(total_batch_list)):
            last = None
            for i in reversed(range(len(total_batch_list[b]))):
                if total_batch_list[b][i]["active_masks"]:
                    last = total_infos[b][i]
                    break
            if last is None:
                continue
            task = str(last.get("task_name", ""))
            won = float(last.get("won", 0.0))
            fam_won.setdefault(task.split(":", 1)[0], []).append(won)
            rows.append({"split": "train" if self.envs.is_train else "val", "call": self._call, "env_id": b,
                         "round": self.envs.env_round.get(b), "seed": self.envs.env_seed.get(b),
                         "task": task, "won": won, "steps": int(last.get("step_count", -1)),
                         "turns": sum(bool(x["active_masks"]) for x in total_batch_list[b]),
                         # 里程碑序列（第四轮起记录）：探测与分析时看失败局走到了哪一步
                         "ms": (last.get("ms_traj") or {}).get("ms") if isinstance(last.get("ms_traj"), dict) else None,
                         "fam": last.get("family"),
                         "stage": last.get("stage"),  # 任务图谱：整局诊断量 + 逐轮界面状态
                         "hinted": bool(last.get("hinted", False))})  # 是否带了特权提示（MCVLA_HINT）
            if last.get("terminal_protocol_version") is not None:
                rows[-1].update({key: last[key] for key in
                    ("terminal_protocol_version", "terminal_reason", "last_health",
                     "environment_terminated", "environment_truncated",
                     "initial_deaths", "last_deaths", "done_on_death_enabled") if key in last})
            if last.get("paired_init"):
                rows[-1].update({key: last[key] for key in PAIRED_INIT_FIELDS if key in last})
        for fam, v in fam_won.items():
            success[f"success_rate/{fam}"] = np.asarray(v)
        # 按能力调度：用这一轮的训练结果更新各任务的后验（MCVLA_SCHED=1 时）
        if hasattr(self.envs, "sched_update"):
            self.envs.sched_update(rows)
        path = os.environ.get("MCVLA_EPISODE_LOG")
        if path:
            with open(path, "a") as f:
                for r in rows:
                    r["time"] = time.time()
                    f.write(json.dumps(r) + "\n")
        return success

    def _evaluate_with_infra_exclusion(self, total_infos, total_batch_list):
        """Keep all raw episodes, but remove a damaged group from all estimators."""
        self._call = getattr(self, "_call", 0) + 1
        group_n = self.envs.group_n
        last_infos = []
        for env_id, trajectory in enumerate(total_batch_list):
            last = self._last_info.get(env_id)
            for index in reversed(range(len(trajectory))):
                if bool(np.asarray(trajectory[index].get("active_masks", True)).item()):
                    last = total_infos[env_id][index]
                    break
            if last is None:
                # This is a collector contract violation, not a simulator fault.
                raise RuntimeError(f"Missing terminal information for planned environment {env_id}")
            last_infos.append(last)
        excluded_groups = {i // group_n for i, info in enumerate(last_infos) if info.get("infra_error", False)}
        self._mcvla_infra_excluded_env_ids = {i for i in range(len(last_infos)) if i // group_n in excluded_groups}
        rows, valid_success, families = [], [], {}
        terminal_fields = ("terminal_protocol_version", "terminal_reason", "last_health",
                           "environment_terminated", "environment_truncated", "initial_deaths", "last_deaths",
                           "done_on_death_enabled", "error_reason", "error_kind", "original_error", "error_traceback",
                           "worker_rebuilt", "worker_rebuild_error", "worker_respawns", "invalid_observation")
        for env_id, (last, trajectory) in enumerate(zip(last_infos, total_batch_list)):
            excluded = env_id in self._mcvla_infra_excluded_env_ids
            task = str(last.get("task_name", ""))
            won = float(last.get("won", 0.0)) if not last.get("infra_error") else 0.0
            for action_row in trajectory:
                action_row["mcvla_infra_excluded"] = bool(excluded)
            kw = getattr(self.envs, "env_reset_kwargs", {}).get(env_id, {})
            row = {"split": "train" if self.envs.is_train else "val", "call": self._call, "env_id": env_id,
                   "group_id": env_id // group_n, "round": self.envs.env_round.get(env_id),
                   "seed": self.envs.env_seed.get(env_id), "train_seq": kw.get("train_seq", last.get("train_seq")),
                   "task": task, "won": won, "steps": int(last.get("step_count", 0)),
                   "turns": sum(bool(np.asarray(x.get("active_masks", True)).item()) for x in trajectory),
                   "ms": (last.get("ms_traj") or {}).get("ms") if isinstance(last.get("ms_traj"), dict) else None,
                   "fam": last.get("family"), "stage": last.get("stage"), "hinted": bool(last.get("hinted", False)),
                   "infra_policy": "exclude_group", "infra_error": bool(last.get("infra_error", False)),
                   "steps_lower_bound": bool(last.get("steps_lower_bound", False)),
                   "excluded_from_update": excluded,
                   "eval_invalid": bool(excluded and not self.envs.is_train),
                   "eval_attempt": self._eval_attempt.get(env_id, 0),
                   "eval_retry_count": self._eval_attempt.get(env_id, 0), "time": time.time()}
            row.update({key: last[key] for key in terminal_fields + tuple(PAIRED_INIT_FIELDS) if key in last})
            rows.append(row)
            if not excluded:
                valid_success.append(won)
                families.setdefault(task.split(":", 1)[0], []).append(won)
            if not self.envs.is_train and (last.get("infra_error") or self._eval_attempt.get(env_id, 0)):
                self._write_eval_attempt(env_id, last, final=True)

        groups = []
        for group_id in sorted(excluded_groups):
            members = [row for row in rows if row["group_id"] == group_id]
            groups.append({"group_id": group_id, "round": members[0]["round"],
                           "train_seq": members[0]["train_seq"], "task": members[0]["task"],
                           "seed": members[0]["seed"], "env_ids": [row["env_id"] for row in members],
                           "reasons": [{"env_id": row["env_id"], "error_reason": row.get("error_reason"),
                                        "error_kind": row.get("error_kind"), "steps": row["steps"],
                                        "steps_lower_bound": row["steps_lower_bound"]}
                                       for row in members if row["infra_error"]]})
        path = os.environ.get("MCVLA_EPISODE_LOG")
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as stream:
                for row in rows:
                    stream.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
        cumulative = 0
        if self.envs.is_train:
            ledger = os.environ.get("MCVLA_INFRA_GROUP_LOG")
            if not ledger:
                raise RuntimeError("MCVLA_INFRA_POLICY=exclude_group requires MCVLA_INFRA_GROUP_LOG")
            cumulative = append_excluded_groups(ledger, groups)
        self._mcvla_infra_stats = {
            "mcvla/infra_groups_excluded": len(excluded_groups),
            "mcvla/infra_groups_excluded_cumulative": cumulative,
            "mcvla/infra_episodes_error": sum(row["infra_error"] for row in rows),
            "mcvla/infra_episodes_excluded": len(self._mcvla_infra_excluded_env_ids),
        }
        print(f"[MCVLA infra] {rows[0]['split'] if rows else 'empty'} {self._mcvla_infra_stats}", flush=True)
        if self.envs.is_train:
            enforce_exclusion_budget(len(excluded_groups), cumulative)
        if hasattr(self.envs, "sched_update"):
            self.envs.sched_update([row for row in rows if not row["excluded_from_update"]])
        success = {"success_rate": np.asarray(valid_success)}
        success.update({f"success_rate/{family}": np.asarray(values) for family, values in families.items()})
        success.update({key: np.asarray([value]) for key, value in self._mcvla_infra_stats.items()})
        return success

    # 同步路径（不用于异步 rollout，但保持接口完整）
    def reset(self):
        if exclude_group_enabled():
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.envs.num_processes) as pool:
                results = list(pool.map(self.reset_one, range(self.envs.num_processes)))
            views, infos = zip(*results)
            return {key: [view[key] for view in views] for key in ("text", "image", "anchor")}, list(infos)
        self._history.clear()
        obs_list, infos = self.envs.reset()
        views = [self.make_obs_view(i, o, inf) for i, (o, inf) in enumerate(zip(obs_list, infos))]
        return {"text": [v["text"] for v in views], "image": [v["image"] for v in views],
                "anchor": [v["anchor"] for v in views]}, infos

    def step(self, text_actions: list[str]):
        if exclude_group_enabled():
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(text_actions)) as pool:
                results = list(pool.map(lambda item: self.step_one(*item), enumerate(text_actions)))
            views, rewards, dones, infos = zip(*results)
            return ({key: [view[key] for view in views] for key in ("text", "image", "anchor")},
                    to_numpy(rewards), to_numpy(dones), list(infos))
        actions, valids = self.projection_f(text_actions)
        obs_list, rewards, dones, infos = self.envs.step(actions)
        if self.history_enabled:
            for env_id, action in enumerate(text_actions):
                self._history[env_id].advance(action)
        for inf, v in zip(infos, valids):
            inf["is_action_valid"] = to_numpy(bool(v))
        views = [self.make_obs_view(i, o, inf) for i, (o, inf) in enumerate(zip(obs_list, infos))]
        obs = {"text": [v["text"] for v in views], "image": [v["image"] for v in views],
               "anchor": [v["anchor"] for v in views]}
        return obs, to_numpy(rewards), to_numpy(dones), infos


def build_grow_envs(config):
    """在 MTRL 的 make_envs 中调用：env.env_name=minecraft_grow。任务列表来自 env.tasks（逗号分隔）或 env.task_path。"""
    import json

    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    if config.env.get("task_path"):
        tasks = json.load(open(config.env.task_path))
    else:
        tasks = [t.strip() for t in str(config.env.tasks).split(",") if t.strip()]
    max_steps = int(config.env.get("max_steps", 600))
    val_tasks = tasks
    if config.env.get("val_task_path"):
        val_tasks = json.load(open(config.env.val_task_path))
    # 验证时每个任务重复 val_repeat 局（data.val_batch_size 应等于 len(val_tasks) * val_repeat）
    rep = int(config.env.get("val_repeat", 1))
    val_tasks = [t for t in val_tasks for _ in range(rep)]
    envs = GrowMultiProcessEnv(config.data.train_batch_size, group_n, tasks, max_steps, is_train=True)
    val_envs = GrowMultiProcessEnv(config.data.val_batch_size, 1, val_tasks, max_steps, is_train=False)
    return GrowEnvironmentManager(envs, grow_projection, config), GrowEnvironmentManager(val_envs, grow_projection, config)
