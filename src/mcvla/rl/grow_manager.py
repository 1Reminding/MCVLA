"""MTRL 的环境管理器适配：GROW 提示词（无历史）+ 动作块解码。依赖 MTRL 的 agent_system（只在 .venv-rl 中可用）。"""
from __future__ import annotations

import numpy as np

from agent_system.environments.base import EnvironmentManagerBase, to_numpy

from mcvla.rl.grow_env import GrowMultiProcessEnv, grow_projection
from mcvla.rl.grow_io import grow_chat


class GrowEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs: GrowMultiProcessEnv, projection_f, config):
        super().__init__(envs, projection_f, config)
        self.num_envs = envs.env_num  # rollout 循环会再乘以 group_n
        self._task_text = {}

    def make_obs_view(self, env_id: int, img, info: dict):
        import hashlib

        self._task_text[env_id] = info.get("task_description", self._task_text.get(env_id, ""))
        # anchor 只用于 GiGPO 判断「状态完全相同」：用画面字节的 MD5 代替整张图（语义相同，避免巨大元组哈希）
        anchor = hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest() if img is not None else ""
        return {"text": grow_chat(self._task_text[env_id]), "image": [img], "anchor": anchor}

    def reset_one(self, env_id: int):
        obs, info = self.envs.reset_single(env_id)
        return self.make_obs_view(env_id, obs, info), info

    def step_one(self, env_id: int, text_action: str):
        actions, valids = self.projection_f([text_action])
        next_obs, reward, done, info = self.envs.step_single(env_id, actions[0])
        info["is_action_valid"] = to_numpy(bool(valids[0]))
        return self.make_obs_view(env_id, next_obs, info), to_numpy(reward), to_numpy(done), info

    # 同步路径（不用于异步 rollout，但保持接口完整）
    def reset(self):
        obs_list, infos = self.envs.reset()
        views = [self.make_obs_view(i, o, inf) for i, (o, inf) in enumerate(zip(obs_list, infos))]
        return {"text": [v["text"] for v in views], "image": [v["image"] for v in views],
                "anchor": [v["anchor"] for v in views]}, infos

    def step(self, text_actions: list[str]):
        actions, valids = self.projection_f(text_actions)
        obs_list, rewards, dones, infos = self.envs.step(actions)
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
