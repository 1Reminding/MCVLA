"""MTRL 的环境管理器适配：GROW 提示词（无历史）+ 动作块解码。依赖 MTRL 的 agent_system（只在 .venv-rl 中可用）。"""
from __future__ import annotations

import os

import numpy as np

from agent_system.environments.base import EnvironmentManagerBase, to_numpy

from mcvla.rl.grow_env import GrowMultiProcessEnv, grow_projection
from mcvla.rl.grow_io import grow_chat
from mcvla.rl.grow_history import HistoryBuffer
from mcvla.rl.paired_init import PAIRED_INIT_FIELDS


class GrowEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs: GrowMultiProcessEnv, projection_f, config):
        super().__init__(envs, projection_f, config)
        self.num_envs = envs.env_num  # rollout 循环会再乘以 group_n
        self._task_text = {}
        self.history_enabled = os.environ.get("MCVLA_HISTORY", "") == "1"
        self._history = {}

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
        obs, info = self.envs.reset_single(env_id)
        return self.make_obs_view(env_id, obs, info), info

    def step_one(self, env_id: int, text_action: str):
        actions, valids = self.projection_f([text_action])
        next_obs, reward, done, info = self.envs.step_single(env_id, actions[0])
        if self.history_enabled:
            self._history[env_id].advance(text_action)
        info["is_action_valid"] = to_numpy(bool(valids[0]))
        return self.make_obs_view(env_id, next_obs, info), to_numpy(reward), to_numpy(done), info

    def success_evaluator(self, *args, **kwargs):
        """在基类的总成功率之外，按任务大类给出成功率，并把每局结果追加到 MCVLA_EPISODE_LOG（jsonl）。"""
        import json
        import os
        import time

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

    # 同步路径（不用于异步 rollout，但保持接口完整）
    def reset(self):
        self._history.clear()
        obs_list, infos = self.envs.reset()
        views = [self.make_obs_view(i, o, inf) for i, (o, inf) in enumerate(zip(obs_list, infos))]
        return {"text": [v["text"] for v in views], "image": [v["image"] for v in views],
                "anchor": [v["anchor"] for v in views]}, infos

    def step(self, text_actions: list[str]):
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
