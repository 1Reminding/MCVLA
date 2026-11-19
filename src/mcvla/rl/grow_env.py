"""GROW 风格 VLA 的 Minecraft 环境（接入 MTRL / verl-agent 的多轮 rollout）。

- GrowWorker（Ray actor）：一局 = 多轮；每轮执行模型输出的 4 步动作块。环境构造与 GROW 官方评测相同
  （openagents gen_task_config + MinecraftSim，回调与 env_init 一致），去掉了录像，额外打开 voxels / mobs 查询。
  每步记录计算 Φ 所需的状态（与 probe 的 steps.jsonl 同一格式）；一局结束时算出每一轮结束时的 Φ 与阶段，
  通过最后一步的 info 返回：info["phi_traj"]、info["phase_traj"]（长度 = 轮数 + 1，第 0 个是开局状态）。
- GrowMultiProcessEnv：一组 worker 的向量化封装，提供 MTRL 异步 rollout 需要的 reset_single / step_single。
- GrowEnvironmentManager：把观测组装成 GROW 的提示词（无历史），把模型输出解码成动作块。
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import ray

ROOT = Path(__file__).resolve().parents[3]
STAT_KEYS = ["use_item", "pickup", "break_item", "craft_item", "mine_block", "damage_dealt", "kill_entity"]
VOXEL_BOX = [-8, 8, -4, 4, -8, 8]
MOBS_BOX = [-16, 16, -8, 8, -16, 16]


def _nonzero_stats(info: dict) -> dict:
    out = {}
    for k in STAT_KEYS:
        v = info.get(k)
        if isinstance(v, dict):
            nz = {kk: float(np.asarray(vv)) for kk, vv in v.items() if np.any(np.asarray(vv) != 0)}
            if nz:
                out[k] = nz
    return out


def _family(task: str, craft_tasks: set) -> str:
    f = task.split(":")[0]
    if f == "mine_block":
        return "mine"
    if f == "kill_entity":
        return "kill"
    return "craft" if task in craft_tasks else "smelt"


@ray.remote(num_cpus=2)
class GrowWorker:
    def __init__(self, env_id: int = 0):
        self.env_id = env_id
        self.env = None
        self._recipes = {}
        self._craft_tasks = None
        self._t_break = json.load(open(ROOT / "configs" / "t_break.json"))

    # ------------------------------------------------------------------ 环境构造
    def _make_env(self, task_config: dict):
        from minestudio.simulator import MinecraftSim
        from minestudio.simulator.callbacks import RewardsCallback
        from minestudio.simulator.callbacks.callback import MinecraftCallback
        from openagents.envs.callbacks import CommandsCallback, InitInventoryCallback, SummonMobsCallback

        fam = self.fam

        class QueryCallback(MinecraftCallback):
            """只给需要的任务族打开 voxels / mobs 查询，节省带宽与内存。"""

            def before_step(self, sim, action):
                if fam == "mine":
                    action["voxels"] = VOXEL_BOX
                if fam == "kill":
                    action["mobs"] = MOBS_BOX
                return action

        cb = task_config["callback"]
        inv = cb["init_inventory"]
        callbacks = [
            InitInventoryCallback(inv.get("init_inventory", []),
                                  inventory_distraction_level=inv.get("inventory_distraction_level", [0]),
                                  equip_distraction_level=inv.get("equip_distraction_level", [0]),
                                  forbidden_slots=inv.get("forbidden_slots", [])),
            RewardsCallback(task_config["rewards"]),
            CommandsCallback(cb.get("commands", [])),
            QueryCallback(),
        ]
        if cb.get("mobs"):
            callbacks.append(SummonMobsCallback(cb["mobs"]))
        env = MinecraftSim(action_type="env", obs_size=(224, 224), render_size=(640, 360),
                           seed=task_config["seed"], preferred_spawn_biome=None, camera_config=None,
                           callbacks=callbacks)
        env.reset()
        for a in task_config["init_actions"]:
            time.sleep(0.1)
            env.step(a)
        return env

    def reset(self, env_kwargs: dict):
        from openagents.envs.tasks.craft_item import get_available_craft_item_tasks
        from openagents.envs.tasks.task_manager import gen_task_config

        if self._craft_tasks is None:
            self._craft_tasks = set(get_available_craft_item_tasks())
        self.task_name = env_kwargs["task_name"]
        self.max_steps = int(env_kwargs.get("max_steps", 600))
        self.fam = _family(self.task_name, self._craft_tasks)
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                pass
            self.env = None
        time.sleep(random.random() * float(env_kwargs.get("reset_jitter", 3.0)))
        for attempt in range(5):
            try:
                if env_kwargs.get("seed") is not None:
                    random.seed(int(env_kwargs["seed"]) + attempt)  # gen_task_config 用 random 选出生点等
                self.task_config = gen_task_config(self.task_name, difficulty="zero")
                self.env = self._make_env(self.task_config)
                break
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                time.sleep(3 + attempt * 5)
        if self.env is None:
            raise RuntimeError(f"env init failed for {self.task_name}")
        self.noop = self.env.noop_action()
        obs, _, _, _, info = self.env.step(self.noop)
        self.task_description = self.task_name.replace(":", " ").replace("_", " ")
        self.rows, self.frames, self.attack = [], {}, []
        self.turn_ends = []
        self.step_count, self.subgoal_reward, self.won, self.done = 0, 0.0, False, False
        self._record(info, attack=False)
        self.turn_ends.append(0)
        return info["pov"], self._info(is_action_valid=True)

    # ------------------------------------------------------------------ 记录
    def _record(self, info: dict, attack: bool):
        gui = bool(info.get("isGuiOpen", info.get("is_gui_open", False)))
        row = {
            "step": self.step_count,
            "isGuiOpen": gui,
            "health": float(info.get("health", 20.0)),
            "player_pos": info.get("player_pos"),
            "inventory": info.get("inventory"),
            "equipped_items": info.get("equipped_items") if self.step_count == 0 else None,
            "stats_nonzero": _nonzero_stats(info),
            "mobs": info.get("mobs") if self.fam == "kill" else None,
            "voxels": info.get("voxels") if self.fam == "mine" else None,
        }
        self.rows.append(row)
        self.attack.append(bool(attack))
        if self.fam in ("craft", "smelt") and gui:
            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(info["pov"]).save(buf, format="JPEG", quality=90)
            self.frames[self.step_count] = buf.getvalue()

    def _info(self, is_action_valid: bool, extra: dict | None = None) -> dict:
        d = {"won": self.won, "step_count": self.step_count, "task_name": self.task_name,
             "task_description": self.task_description, "is_action_valid": is_action_valid, "family": self.fam}
        if extra:
            d.update(extra)
        return d

    # ------------------------------------------------------------------ 交互
    def step(self, action: dict):
        env_actions = list(action.get("env_actions") or [])
        valid = bool(action.get("valid", False))
        if not env_actions:
            env_actions = [self.noop]
        reward_turn = 0.0
        obs_img = None
        from mcvla.rl.grow_io import attack_pressed

        for a in env_actions:
            obs, reward, terminated, truncated, info = self.env.step(a)
            self.step_count += 1
            self.subgoal_reward += float(reward)
            self._record(info, attack=attack_pressed(a))
            obs_img = info["pov"]
            if self.subgoal_reward >= 1 and not self.won:
                self.won = True
                reward_turn = 1.0
            if self.won or self.step_count >= self.max_steps:
                self.done = True
                break
        self.turn_ends.append(len(self.rows) - 1)
        extra = None
        if self.done:
            extra = self._phi_summary()
        return obs_img, reward_turn, self.done, self._info(valid, extra)

    # ------------------------------------------------------------------ Φ
    def _phi_summary(self) -> dict:
        from mcvla.credit import phi as P

        try:
            target = self.task_name.split(":", 1)[1]
            rows = self.rows
            if self.fam == "mine":
                c = P.components_mine(rows, target, np.array(self.attack), self._t_break)
            elif self.fam == "kill":
                c = P.components_kill(rows, target, np.array(self.attack))
            else:
                if target not in self._recipes:
                    recs = P.load_recipes(os.environ["OPENHA_ROOT"], target)
                    self._recipes[target] = [r for r in recs if (r.kind == "smelting") == (self.fam == "smelt")]
                from PIL import Image

                frames = {k: np.asarray(Image.open(io.BytesIO(v)).convert("RGB")) for k, v in self.frames.items()}
                c = P.components_gui(rows, target, self._recipes[target], frames, self.fam == "smelt")
            phi = P.combine(self.fam, c)
            idx = self.turn_ends
            return {"phi_traj": [float(phi[i]) for i in idx], "phase_traj": [int(c["phase"][i]) for i in idx],
                    "phi_ok": True}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return {"phi_traj": None, "phase_traj": None, "phi_ok": False, "phi_error": repr(e)[:300]}

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                pass
            self.env = None
        return True

    def ready(self):
        return True


class GrowMultiProcessEnv:
    """env_num 个任务 × group_n 个副本；worker 只创建一次，reset 时更换任务。"""

    def __init__(self, env_num: int, group_n: int, tasks: list[str], max_steps: int, is_train: bool = True):
        if not ray.is_initialized():
            ray.init()
        self.env_num, self.group_n = env_num, group_n
        self.num_processes = env_num * group_n
        self.tasks = list(tasks)
        self.max_steps = max_steps
        self.is_train = is_train
        self._workers = [GrowWorker.remote(i) for i in range(self.num_processes)]
        ray.get([w.ready.remote() for w in self._workers])
        # 任务轮换：每次 rollout 每个 env 恰好 reset 一次，用累计 reset 次数推出当前是第几轮，
        # 第 r 轮使用 tasks[r*env_num : (r+1)*env_num]（循环），这样任务数多于每轮的 env_num 时也能全部覆盖。
        import threading

        self._reset_count = 0
        self._lock = threading.Lock()
        if is_train:
            random.Random(0).shuffle(self.tasks)

    def shuffle_tasks(self):
        random.shuffle(self.tasks)

    def _task_for(self, env_id: int, round_idx: int = 0) -> str:
        return self.tasks[(round_idx * self.env_num + env_id // self.group_n) % len(self.tasks)]

    def reset_single(self, env_id: int, env_kwargs: dict | None = None):
        with self._lock:
            round_idx = self._reset_count // self.num_processes if self.is_train else 0
            self._reset_count += 1
        # 配对设计：同一轮、同一位置的 env 用同一个随机种子生成任务配置（出生点等），不同对照组面对相同的初始条件
        seed = (round_idx * 100003 + env_id) if self.is_train else (10_000_019 + env_id)
        kw = env_kwargs or {"task_name": self._task_for(env_id, round_idx), "max_steps": self.max_steps, "seed": seed}
        return ray.get(self._workers[env_id].reset.remote(kw), timeout=1800)

    def step_single(self, env_id: int, action: dict):
        return ray.get(self._workers[env_id].step.remote(action), timeout=1800)

    def reset(self):
        futs = [w.reset.remote({"task_name": self._task_for(i), "max_steps": self.max_steps})
                for i, w in enumerate(self._workers)]
        res = ray.get(futs, timeout=1800)
        return [r[0] for r in res], [r[1] for r in res]

    def step(self, actions: list[dict]):
        res = ray.get([w.step.remote(a) for w, a in zip(self._workers, actions)], timeout=1800)
        return [r[0] for r in res], [r[1] for r in res], [r[2] for r in res], [r[3] for r in res]

    def close(self):
        for w in getattr(self, "_workers", []):
            try:
                ray.get(w.close.remote(), timeout=60)
                ray.kill(w, no_restart=True)
            except Exception:  # noqa: BLE001
                pass
        self._workers = []


def grow_projection(text_actions: list[str]):
    """模型输出 → {"env_actions": [...], "valid": bool}。"""
    from mcvla.rl.grow_io import get_decoder

    dec = get_decoder()
    out, valids = [], []
    for t in text_actions:
        acts, ok = dec(t if isinstance(t, str) else str(t))
        out.append({"env_actions": acts, "valid": ok, "thought": t})
        valids.append(int(ok))
    return out, valids
