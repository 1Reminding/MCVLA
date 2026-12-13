"""GROW 风格 VLA 的 Minecraft 环境（接入 MTRL / verl-agent 的多轮 rollout）。

- GrowEnvCore：一个环境，一局 = 多轮；每轮执行模型输出的 4 步动作块。环境构造与 GROW 官方评测相同
  （openagents gen_task_config + MinecraftSim，回调与 env_init 一致），去掉了录像，额外打开 voxels / mobs 查询。
  每步记录计算 Φ 所需的状态（与 probe 的 steps.jsonl 同一格式）；一局结束时算出每一轮结束时的 Φ 与阶段，
  通过最后一步的 info 返回：info["phi_traj"]、info["phase_traj"]（长度 = 轮数 + 1，第 0 个是开局状态）。
- ProcWorker：GrowEnvCore 的子进程包装（默认；Ray actor 包装 GrowWorker 每个进程约 58 个线程，线程上限下放不下两组实验）。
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

from mcvla.rl.paired_init import PAIRED_INIT_SUMMARIES, observed_summary, requested_summary, signature
from mcvla.rl.infra_policy import EnvironmentInfrastructureError, exclude_group_enabled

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


DUMP_DIR = os.environ.get("MCVLA_DUMP_DIR") or None  # 任务图谱 / 检测器核对：保存逐轮画面的目录
DUMP_MOD = int(os.environ.get("MCVLA_DUMP_MOD", 8) or 8)
DUMP_TRAIN_ONLY = os.environ.get("MCVLA_DUMP_TRAIN_ONLY", "") == "1"


_HINT_LIST = None


def _hint_list() -> set:
    global _HINT_LIST
    if _HINT_LIST is None:
        p = os.environ.get("MCVLA_HINT_LIST")
        _HINT_LIST = set(json.load(open(p))) if p and os.path.exists(p) else set()
    return _HINT_LIST


def _jsonable(x):
    """诊断量里可能有 numpy 标量 / 数组，写日志前转成普通类型。"""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _family(task: str, craft_tasks: set) -> str:
    f = task.split(":")[0]
    if f == "mine_block":
        return "mine"
    if f == "kill_entity":
        return "kill"
    return "craft" if task in craft_tasks else "smelt"


class GrowEnvCore:
    """一个 Minecraft 环境（不依赖 Ray）。GrowWorker 是它的 Ray actor 包装，ProcWorker 是它的子进程包装。"""

    def __init__(self, env_id: int = 0):
        self.env_id = env_id
        self.env = None
        self._dump, self.seed = None, None
        self.hint, self.task_text_plain, self._texts = "", "", []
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
        if getattr(self, "strict_episode_budget", False) and not getattr(self, "exclude_infra_group", False):
            # HumanSurvival otherwise respawns on death without a terminal flag.
            # Use the existing engine handler so death ends this task episode.
            from minestudio.simulator.minerl.herobraine.hero.handlers import DoneOnDeath
            specification = env.env.task
            original_agent_start = specification.create_agent_start
            def agent_start_with_death_terminal():
                handlers = original_agent_start()
                if not any(h.to_string() == "done_on_death" for h in handlers):
                    handlers = handlers + [DoneOnDeath()]
                return handlers
            specification.create_agent_start = agent_start_with_death_terminal
            self.done_on_death_enabled = True
        if getattr(self, "paired_init", False):
            # Config generation and callback initialization start separate RNG
            # phases. Lazy imports/constructor work must not advance inventory RNG.
            random.seed(self.effective_reset_seed)
            np.random.seed(self.effective_reset_seed % (2**32))
            # MinecraftSim seeds its underlying world, but not its Gymnasium RNG.
            # SummonMobsCallback uses this separate generator during env.reset().
            env.np_random = np.random.default_rng(self.effective_reset_seed)
        reset_result = env.reset()
        if getattr(self, "exclude_infra_group", False) and isinstance(reset_result, tuple):
            self._validate_environment_info(reset_result[-1], "reset")
        for a in task_config["init_actions"]:
            time.sleep(0.1)
            result = env.step(a)
            if getattr(self, "exclude_infra_group", False):
                self._validate_environment_info(result[-1], "initialization step")
        return env

    def reset(self, env_kwargs: dict):
        self._last_valid_obs, self._last_valid_info = None, None
        self.step_count, self.won = 0, False
        self.task_name = env_kwargs["task_name"]
        from openagents.envs.tasks.craft_item import get_available_craft_item_tasks
        from openagents.envs.tasks.task_manager import gen_task_config

        if self._craft_tasks is None:
            self._craft_tasks = set(get_available_craft_item_tasks())
        self.task_name = env_kwargs["task_name"]
        self.split = env_kwargs.get("split", "unknown")
        self.round_idx = env_kwargs.get("round")
        self.train_seq = env_kwargs.get("train_seq")
        self.paired_init = os.environ.get("MCVLA_PAIRED_INIT", "") == "1"
        self.strict_episode_budget = os.environ.get("MCVLA_STRICT_EPISODE_BUDGET", "") == "1"
        self.exclude_infra_group = exclude_group_enabled()
        # Clear the previous episode before any fallible reset work. A reset
        # failure must never inherit its observation, step count, or success.
        self.step_count, self.subgoal_reward, self.won, self.done = 0, 0.0, False, False
        self.seed = env_kwargs.get("seed")
        self.task_description = self.task_name.replace(":", " ").replace("_", " ")
        self.task_text_plain, self.hint, self._dump = self.task_description, "", None
        self._last_valid_obs, self._last_valid_info = None, None
        self.terminal_reason = None
        self.last_health = None
        self.initial_deaths = self.last_deaths = 0.0
        self.done_on_death_enabled = False
        self.environment_terminated = self.environment_truncated = False
        self._paired_initialization = {}
        if self.paired_init and env_kwargs.get("seed") is None:
            raise ValueError("Paired initialization requires an explicit reset seed")
        self._dump_strict = DUMP_TRAIN_ONLY
        self._image_size = None
        self.max_steps = int(env_kwargs.get("max_steps", 600))
        self.fam = _family(self.task_name, self._craft_tasks)
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                pass
            self.env = None
        time.sleep(random.random() * float(env_kwargs.get("reset_jitter", 3.0)))
        for attempt in range(1 if self.exclude_infra_group else 5):
            try:
                if env_kwargs.get("seed") is not None:
                    # Infrastructure retries must not change the assigned initial condition.
                    self.effective_reset_seed = int(env_kwargs["seed"]) + (0 if self.paired_init else attempt)
                    random.seed(self.effective_reset_seed)
                    if self.paired_init:
                        np.random.seed(self.effective_reset_seed % (2**32))
                self.reset_attempt = attempt
                self.task_config = gen_task_config(self.task_name, difficulty="zero")
                if self.paired_init:
                    # Hash before callbacks can resolve or mutate inventory templates.
                    self._paired_initialization = {
                        "paired_init": True, "initial_signature_version": 1,
                        "reset_attempt": attempt,
                        "effective_reset_seed": self.effective_reset_seed,
                        "callback_rng_seed": self.effective_reset_seed,
                        "task_config_sha256": signature(self.task_config),
                        "requested_init_summary": requested_summary(self.task_config),
                    }
                self.env = self._make_env(self.task_config)
                break
            except Exception:  # noqa: BLE001
                if self.exclude_infra_group:
                    # The collector owns the one whole-episode evaluation retry.
                    # Training reset failures instead quarantine the assigned group.
                    raise
                traceback.print_exc()
                time.sleep(3 + attempt * 5)
        if self.env is None:
            raise RuntimeError(f"env init failed for {self.task_name}")
        self.noop = self.env.noop_action()
        obs, _, _, _, info = self.env.step(self.noop)
        if self.exclude_infra_group:
            self._validate_environment_info(info, "reset")
            self.last_health = float(info["health"]) if info.get("health") is not None else None
            self.initial_deaths = self.last_deaths = float((info.get("custom") or {}).get("deaths", 0))
        elif self.strict_episode_budget:
            if "error" in info:
                raise RuntimeError(f"Environment reset returned infrastructure error: {info['error']}")
            self.last_health = float(info["health"]) if info.get("health") is not None else None
            self.initial_deaths = self.last_deaths = float((info.get("custom") or {}).get("deaths", 0))
            if self.last_health is not None and (not math.isfinite(self.last_health) or self.last_health <= 0):
                raise RuntimeError(f"Invalid initial health: {self.last_health}")
        if self.paired_init:
            initial_state = observed_summary(info, self.task_name)
            self._paired_initialization.update(initial_state=initial_state,
                                               initial_state_sha256=signature(initial_state))
        self.task_description = self.task_name.replace(":", " ").replace("_", " ")
        # 特权提示（MCVLA_HINT=1 时，只用于训练 / 诊断；标准评测不设）：附在任务描述后面，进入系统提示词
        self.hint = ""
        self.task_text_plain = self.task_description  # 不带提示的任务描述（蒸馏时的提示词）
        self._texts = []  # 逐轮的模型输出（动作文本），与保存的画面 t{k} 对齐：第 k 轮看到 t{k}、输出 _texts[k]
        hint_mode = os.environ.get("MCVLA_HINT", "")
        # "1"：每局都带提示；"half"：env_id 为奇数的局带提示（评测 / 采集时每个任务连续 REP 局，奇数局带、偶数局不带）
        # "list"：只有 MCVLA_HINT_LIST（json 任务表）里的任务、且 env_id 为奇数的局带提示（按任务能力分配提示，M2）
        in_list = hint_mode == "list" and self.task_name in _hint_list()
        # 循环内特权提示（MCVLA_SCHED_HINT=1）：调度器决定这一组带提示时，组内奇数号的局带提示（env_kwargs["hint"]）
        if hint_mode == "1" or (hint_mode in ("half",) and self.env_id % 2 == 1) or (in_list and self.env_id % 2 == 1)                 or bool(env_kwargs.get("hint")):
            try:
                from mcvla.rl.hints import task_hint

                self.hint = task_hint(self.task_name)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        if self.hint:
            self.task_description = f"{self.task_description}. {self.hint}"
        self.rows, self.frames, self.attack = [], {}, []
        self.turn_ends = []
        self.step_count, self.subgoal_reward, self.won, self.done = 0, 0.0, False, False
        self._record(info, attack=False)
        self._last_valid_obs, self._last_valid_info = info["pov"], info
        self.turn_ends.append(0)
        # 任务图谱 / 检测器核对：MCVLA_DUMP_DIR 设了时，env_id % MCVLA_DUMP_MOD == 0 的环境保存每轮结束时的画面
        # （评测时 env_id = 任务序号 × 局数 + 局号，默认每 8 个环境存 1 个 = 每个任务存 1 局）
        self.seed = env_kwargs.get("seed")
        self._dump = None
        if DUMP_DIR and self.env_id % DUMP_MOD == 0 and (not DUMP_TRAIN_ONLY or self.split == "train"):
            if self.split == "train":
                if self.round_idx is None:
                    raise ValueError("Training dumps require the global rollout round")
                # Group replicas share a reset seed. Round + worker ID identifies a real episode.
                # Preserve an incomplete previous attempt instead of overwriting its frames.
                stem = f"{self.task_name.replace(':', '__')}_r{int(self.round_idx):04d}_e{self.env_id:04d}_s{self.seed}"
                self._dump = Path(DUMP_DIR) / stem
                retry = 0
                while True:
                    try:
                        self._dump.mkdir(parents=True, exist_ok=False)
                        break
                    except FileExistsError:
                        retry += 1
                        self._dump = Path(DUMP_DIR) / f"{stem}_retry{retry:03d}"
                self.dump_attempt = retry
            else:
                # Existing standalone collection/evaluation keeps its original directory convention.
                self._dump = Path(DUMP_DIR) / f"{self.task_name.replace(':', '__')}_s{self.seed}"
                self._dump.mkdir(parents=True, exist_ok=True)
                self.dump_attempt = 0
            self._save_frame(info["pov"], 0)
        return info["pov"], self._info(is_action_valid=True)

    def _validate_environment_info(self, info: dict, operation: str):
        """Validate transport/numeric state without treating death as termination."""
        if not isinstance(info, dict):
            raise EnvironmentInfrastructureError(f"Invalid environment info in {operation}: {type(info).__name__}")
        if "error" in info:
            raise EnvironmentInfrastructureError(
                f"Environment {operation} returned infrastructure error: {info['error']}",
                details={"original_error": _jsonable(info["error"]), "error_kind": "info_error"},
            )
        for key, value in (("health", info.get("health")),
                           ("deaths", (info.get("custom") or {}).get("deaths", 0))):
            if value is None and key == "health":
                continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise EnvironmentInfrastructureError(f"Invalid environment {key}: {value!r}",
                    details={"error_kind": "invalid_numeric", "original_error": repr(value)}) from exc
            if not math.isfinite(number) or (key == "deaths" and number < 0):
                raise EnvironmentInfrastructureError(f"Invalid environment {key}: {number}",
                    details={"error_kind": "invalid_numeric", "original_error": str(number)})

    def infrastructure_state(self, operation: str) -> dict:
        """Best available state after a failed call, including partial action blocks."""
        try:
            info = self._info(False)
        except (AttributeError, KeyError):
            info = {"task_name": getattr(self, "task_name", ""),
                    "task_description": getattr(self, "task_description", ""),
                    "step_count": getattr(self, "step_count", 0)}
            info.update(getattr(self, "_paired_initialization", {}))
        info.update(won=False, infra_error=True, terminal_reason="infra_error",
                    steps_lower_bound=operation == "step",
                    invalid_observation=getattr(self, "_last_valid_obs", None) is None,
                    round=getattr(self, "round_idx", None), seed=getattr(self, "seed", None),
                    train_seq=getattr(self, "train_seq", None))
        return {"observation": getattr(self, "_last_valid_obs", None), "info": info}

    def _save_frame(self, img, turn: int):
        try:
            from PIL import Image

            image = Image.fromarray(img)
            if self._image_size is None:
                self._image_size = list(image.size)
            elif self._dump_strict and list(image.size) != self._image_size:
                raise ValueError(f"Frame dimensions changed inside {self._dump}: {image.size}")
            image.save(self._dump / f"t{turn:03d}.jpg", quality=80)
        except Exception:  # noqa: BLE001
            if self._dump_strict:
                raise
            traceback.print_exc()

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
             "task_description": self.task_description, "is_action_valid": is_action_valid, "family": self.fam,
             "hinted": bool(getattr(self, "hint", "")), "task_text_plain": getattr(self, "task_text_plain", "")}
        if getattr(self, "paired_init", False):
            # Keep every action row small; full summaries travel only at reset/termination.
            d.update({key: value for key, value in self._paired_initialization.items()
                      if key not in PAIRED_INIT_SUMMARIES or self.step_count == 0 or self.done})
        if getattr(self, "strict_episode_budget", False):
            d.update(terminal_protocol_version=1, terminal_reason=self.terminal_reason,
                     last_health=self.last_health, environment_terminated=self.environment_terminated,
                     environment_truncated=self.environment_truncated,
                     initial_deaths=self.initial_deaths, last_deaths=self.last_deaths,
                     done_on_death_enabled=self.done_on_death_enabled)
        if getattr(self, "exclude_infra_group", False):
            d.update(infra_policy="exclude_group", infra_error=False, steps_lower_bound=False,
                     terminal_protocol_version=2, done_on_death_enabled=False,
                     seed=self.seed, round=self.round_idx, train_seq=self.train_seq)
        if extra:
            d.update(extra)
        return d

    # ------------------------------------------------------------------ 交互
    def step(self, action: dict):
        strict = getattr(self, "strict_episode_budget", False)
        quarantine = getattr(self, "exclude_infra_group", False)
        if strict and self.done:
            raise RuntimeError("Cannot step an already completed episode")
        if os.environ.get("MCVLA_FAULT_INJECTION_FILE") and action.get("_mcvla_fault_sleep_s"):
            time.sleep(float(action["_mcvla_fault_sleep_s"]))
        env_actions = list(action.get("env_actions") or [])
        valid = bool(action.get("valid", False))
        if self._dump is not None:
            self._texts.append(action.get("thought"))
        if not env_actions:
            env_actions = [self.noop]
        reward_turn = 0.0
        obs_img = None
        from mcvla.rl.grow_io import attack_pressed

        for a in env_actions:
            try:
                obs, reward, terminated, truncated, info = self.env.step(a)
            except Exception as exc:
                if not quarantine:
                    raise
                raise EnvironmentInfrastructureError(f"Environment step raised {type(exc).__name__}: {exc}",
                    details={"error_kind": "environment_exception", "original_error": repr(exc)}) from exc
            if quarantine:
                if os.environ.get("MCVLA_FAULT_INJECTION_FILE") and action.get("_mcvla_fault_info_error"):
                    info = {**info, "error": "MCVLA deliberate smoke-test info_error"}
                self._validate_environment_info(info, "step")
                try:
                    finite_reward = math.isfinite(float(reward))
                except (TypeError, ValueError, OverflowError):
                    finite_reward = False
                if not finite_reward:
                    raise EnvironmentInfrastructureError(f"Invalid environment reward: {reward!r}",
                        details={"error_kind": "invalid_numeric", "original_error": repr(reward)})
                self.last_health = float(info["health"]) if info.get("health") is not None else None
                self.last_deaths = float((info.get("custom") or {}).get("deaths", 0))
                self.environment_terminated, self.environment_truncated = bool(terminated), bool(truncated)
            elif strict:
                # A timeout fallback is not a valid Minecraft transition or task failure.
                if "error" in info:
                    raise RuntimeError(f"Environment step returned infrastructure error: {info['error']}")
                self.last_health = float(info["health"]) if info.get("health") is not None else None
                if self.last_health is not None and not math.isfinite(self.last_health):
                    raise RuntimeError(f"Nonfinite environment health: {self.last_health}")
                self.last_deaths = float((info.get("custom") or {}).get("deaths", 0))
                if not math.isfinite(self.last_deaths) or self.last_deaths < self.initial_deaths:
                    raise RuntimeError(f"Invalid environment death count: {self.last_deaths}")
                self.environment_terminated = bool(terminated)
                self.environment_truncated = bool(truncated)
            self.step_count += 1
            self.subgoal_reward += float(reward)
            self._record(info, attack=attack_pressed(a))
            obs_img = info["pov"]
            self._last_valid_obs, self._last_valid_info = obs_img, info
            if self.subgoal_reward >= 1 and not self.won:
                self.won = True
                reward_turn = 1.0
            if quarantine:
                # MineStudio's normal death/respawn semantics: only task reward
                # or the unchanged environment-step budget completes the episode.
                if self.won or self.step_count >= self.max_steps:
                    self.terminal_reason = "success" if self.won else "time_limit"
                    self.done = True
                    break
            elif strict:
                if self.won:
                    self.terminal_reason = "success"
                elif self.last_deaths > self.initial_deaths or (self.last_health is not None and self.last_health <= 0):
                    self.terminal_reason = "death"
                elif self.environment_terminated:
                    self.terminal_reason = "environment_terminated"
                elif self.environment_truncated:
                    self.terminal_reason = "environment_truncated"
                elif self.step_count >= self.max_steps:
                    self.terminal_reason = "time_limit"
                if self.terminal_reason is not None:
                    self.done = True
                    break
            elif self.won or self.step_count >= self.max_steps:
                self.done = True
                break
        self.turn_ends.append(len(self.rows) - 1)
        if self._dump is not None and obs_img is not None:
            self._save_frame(obs_img, len(self.turn_ends) - 1)
        extra = None
        if self.done:
            extra = self._phi_summary()
            if self._dump is not None:
                try:
                    meta = {"task": self.task_name, "fam": self.fam, "seed": self.seed, "won": bool(self.won),
                            "steps": self.step_count, "ms": (extra.get("ms_traj") or {}).get("ms"),
                            "stage": extra.get("stage"), "turn_ends": list(self.turn_ends),
                            "hinted": bool(self.hint), "hint": self.hint, "task_text": self.task_text_plain,
                            "actions": list(self._texts)}
                    from mcvla.rl.grow_io import grow_chat

                    meta.update(split=self.split, round=self.round_idx, env_id=self.env_id,
                                train_seq=self.train_seq, run_tag=os.environ.get("MCVLA_RUN_TAG"),
                                reset_attempt=self.reset_attempt, dump_attempt=self.dump_attempt,
                                image_size=self._image_size, image_size_verified=self._dump_strict,
                                task_description=self.task_description,
                                prompt_chat=grow_chat(self.task_description),
                                history_enabled=os.environ.get("MCVLA_HISTORY", "") == "1", 
                                world_seed=_jsonable(self.task_config.get("seed")))
                    if strict:
                        meta.update({key: self._info(valid)[key] for key in
                                     ("terminal_protocol_version", "terminal_reason", "last_health",
                                      "environment_terminated", "environment_truncated",
                                      "initial_deaths", "last_deaths", "done_on_death_enabled")})
                    if self.paired_init:
                        meta.update(self._paired_initialization)
                    if quarantine:
                        meta.update(infra_policy="exclude_group", infra_error=False, steps_lower_bound=False,
                                    terminal_protocol_version=2, done_on_death_enabled=False)
                    # Index k matches t{k}.jpg, before actions[k]; includes the terminal observation.
                    meta["pos"] = [[float(self.rows[i]["player_pos"][k])
                                    for k in ("x", "y", "z", "yaw", "pitch")]
                                   for i in self.turn_ends]
                    if self.fam in ("mine", "kill"):
                        from mcvla.credit import phi as P

                        target = self.task_name.split(":", 1)[1]
                        if self.fam == "mine":
                            components = P.components_mine(self.rows, target, np.array(self.attack), self._t_break)
                        else:
                            components = P.components_kill(self.rows, target, np.array(self.attack))
                            meta["mobs"] = [_jsonable(self.rows[i].get("mobs")) for i in self.turn_ends]
                        for key in ("seen", "approach", "aim"):
                            meta[key] = [float(components[key][i]) for i in self.turn_ends]
                    # A completed meta file is the commit marker consumed by the SFT builder.
                    temporary = self._dump / "meta.json.tmp"
                    temporary.write_text(json.dumps(meta, ensure_ascii=False) + "\n")
                    temporary.replace(self._dump / "meta.json")
                except Exception:  # noqa: BLE001
                    if self._dump_strict:
                        raise
                    traceback.print_exc()
            # 一局结束就关掉 Minecraft：等待下次 reset 期间不占 CPU / 内存（下次 reset 会重新创建）
            self.close()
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
            ms = P.debounce(P.milestones(self.fam, c)[idx])  # v3：里程碑（状态抽象，价值在训练中由结果标定）
            # 任务图谱：整局诊断量 + 逐轮界面状态（字符串 '0'/'1'，与 ms 对齐：第 k 位 = 第 k 轮开始前的状态）
            stage = {"diag": _jsonable(c.get("diag"))}
            for k in ("gui", "rb", "ws"):
                if k in c:
                    stage[k] = "".join("1" if c[k][i] > 0.5 else "0" for i in idx)
            return {"phi_traj": [float(phi[i]) for i in idx], "phase_traj": [int(c["phase"][i]) for i in idx],
                    "ms_traj": {"fam": self.fam, "task": self.task_name, "ms": [int(x) for x in ms]},
                    "stage": stage, "phi_ok": True}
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


GrowWorker = ray.remote(num_cpus=2)(GrowEnvCore)  # Ray actor 版本（诊断脚本与旧实验使用）


def _proc_main(conn, env_id: int):
    """子进程主循环：接收 (方法名, 参数)，在 GrowEnvCore 上执行，回传 (是否成功, 结果或错误栈)。
    父进程退出导致管道关闭时，关掉 Minecraft 后退出。"""
    env = GrowEnvCore(env_id)
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, OSError):
            break
        try:
            res = (True, getattr(env, name)(*args))
        except Exception as exc:  # noqa: BLE001
            trace = traceback.format_exc()
            if exclude_group_enabled() and (isinstance(exc, EnvironmentInfrastructureError) or name == "reset"):
                res = (False, {"infra_error": True, "error_reason": str(exc), "traceback": trace,
                               "error_kind": "reset_exception" if name == "reset" else "environment_exception",
                               **getattr(exc, "details", {}), "state": env.infrastructure_state(name)})
            else:
                res = (False, trace)
        try:
            conn.send(res)
        except (BrokenPipeError, OSError):
            break
    env.close()


def _proc_entry(addr: str, env_id: int):
    from multiprocessing.connection import Client

    conn = Client(addr, family="AF_UNIX", authkey=bytes.fromhex(os.environ.pop("MCVLA_ENV_AUTHKEY")))
    _proc_main(conn, env_id)


class ProcWorker:
    """GrowEnvCore 的子进程包装，接口与 Ray actor 调用对应：call("reset", kw) 等。
    为什么不用 Ray actor：每个 Ray 进程有约 58 个线程（gRPC 线程池按 192 个可见核分配，无法调小），
    而容器的线程数上限很紧；普通子进程只有几个线程，两组实验才能同时运行。环境代码与语义完全相同。"""

    def __init__(self, env_id: int):
        import threading

        self.env_id = int(env_id)
        self._lock = threading.Lock()
        self.respawns = 0
        self._episode_kwargs, self._step_calls = {}, 0
        self._spawn()

    def _spawn(self):
        import secrets
        import subprocess
        import sys
        import tempfile
        from multiprocessing.connection import Listener

        # 用 subprocess 显式启动子进程（不用 multiprocessing 的 spawn：在 Ray actor 里它会尝试重新导入 Ray 的 worker 入口脚本），
        # 通过带认证的 Unix socket 连接通信（multiprocessing.connection，收发对象的协议与 Pipe 相同）。
        # 子进程自成一个进程组（start_new_session），超时时可以连同它拉起的 Minecraft 一起杀掉。
        d = tempfile.mkdtemp(prefix="mcvla_env_", dir=os.environ.get("RAY_TMPDIR") or None)
        addr = os.path.join(d, "s")
        key = secrets.token_bytes(16)
        listener = Listener(addr, family="AF_UNIX", authkey=key)
        listener._listener._socket.settimeout(600)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", f"from mcvla.rl.grow_env import _proc_entry; _proc_entry({addr!r}, {self.env_id})"],
            env={**os.environ, "MCVLA_ENV_AUTHKEY": key.hex()}, cwd=os.environ.get("OPENHA_ROOT") or None,
            start_new_session=True)
        try:
            self.conn = listener.accept()
        finally:
            listener.close()

    def _kill(self):
        import signal

        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)  # 子进程及其拉起的 launchClient.sh / java
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            pass

    def call(self, name: str, *args, timeout: float = 1800):
        """超时或连接断开时：杀掉整个子进程组并重建一个新的子进程，再抛出异常。
        这样调用方的重试会在干净的新进程上进行；否则卡住的旧进程永远不会读新请求
        （实测：MineStudio 启动 Minecraft 偶尔永久卡住，MTRL 每 1800 秒重试一次、连续 14 小时都发给同一个卡死的进程），
        而且旧请求迟到的回复还可能被当成下一次调用的结果。"""
        with self._lock:
            if name == "reset":
                self._episode_kwargs, self._step_calls = dict(args[0]), 0
            elif name == "step":
                self._step_calls += 1
                args, timeout = self._inject_fault(args, timeout)
            try:
                self.conn.send((name, args))
                if not self.conn.poll(timeout):
                    raise TimeoutError(f"ProcWorker[{self.env_id}].{name} timed out after {timeout}s")
                ok, res = self.conn.recv()
            except (TimeoutError, EOFError, OSError) as e:
                recovery = self._recover(f"{type(e).__name__} in {name}")
                if exclude_group_enabled() and name in ("reset", "step"):
                    raise EnvironmentInfrastructureError(str(e), details={
                        "error_kind": "step_timeout" if isinstance(e, TimeoutError) else "connection_error",
                        "original_error": repr(e), "traceback": traceback.format_exc(),
                        "steps_lower_bound": name == "step", **recovery,
                    }) from e
                if recovery.get("worker_rebuild_error"):
                    raise RuntimeError(recovery["worker_rebuild_error"]) from e
                raise
            if not ok:
                if exclude_group_enabled() and isinstance(res, dict) and res.get("infra_error"):
                    recovery = self._recover(f"remote {name} infrastructure error")
                    raise EnvironmentInfrastructureError(res["error_reason"], details={**res, **recovery})
                raise RuntimeError(f"ProcWorker[{self.env_id}].{name} failed:\n{res}")
        return res

    def _recover(self, reason: str) -> dict:
        """Called with the lock held. The failed action is never sent again."""
        self._kill()
        self.respawns += 1
        result = {"worker_respawns": self.respawns, "worker_rebuilt": False}
        try:
            self._spawn()
            result["worker_rebuilt"] = True
        except Exception as exc:  # noqa: BLE001
            result["worker_rebuild_error"] = repr(exc)
        print(f"[ProcWorker {self.env_id}] {reason}; recovery={result}", flush=True)
        return result

    def restart(self):
        """Fresh process for a complete evaluation retry, not a step retry."""
        with self._lock:
            result = self._recover("whole-episode retry")
        if not result["worker_rebuilt"]:
            raise EnvironmentInfrastructureError("Environment worker rebuild failed", details=result)

    def _inject_fault(self, args: tuple, timeout: float):
        """Opt-in smoke harness; absent in formal runs and normal action paths."""
        path = os.environ.get("MCVLA_FAULT_INJECTION_FILE")
        if not path:
            return args, timeout
        with open(path) as stream:
            rules = json.load(stream)
        for rule in rules:
            if (int(rule["env_id"]) != self.env_id or
                    int(rule.get("turn", 1)) != self._step_calls or
                    any(rule.get(key) != self._episode_kwargs.get(key) for key in ("split", "round"))):
                continue
            action = dict(args[0])
            if rule["type"] == "info_error":
                action["_mcvla_fault_info_error"] = True
            elif rule["type"] == "step_timeout":
                action["_mcvla_fault_sleep_s"] = 5.0
                timeout = min(timeout, 0.05)
            else:
                raise ValueError(f"Unsupported injected environment fault: {rule['type']}")
            return (action, *args[1:]), timeout
        return args, timeout

    def terminate(self):
        try:
            with self._lock:
                self.conn.send(("close", ()))
                if self.conn.poll(60):
                    self.conn.recv()
        except Exception:  # noqa: BLE001
            pass
        self._kill()


ENV_BACKEND = os.environ.get("MCVLA_ENV_BACKEND", "proc")  # proc（子进程，默认）| ray（旧实现）
TRAIN_SEQ = int(os.environ.get("MCVLA_TRAIN_SEQ", 0) or 0)  # 训练任务顺序与种子序列的编号（默认 0）

_POOL: list = []  # 本进程内所有 GrowMultiProcessEnv 共用的 worker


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
        # 训练与验证共用一个 worker 池（两者从不同时运行；每局结束 Minecraft 即关闭，下次 reset 重建）。
        # 机器的线程数上限很紧，每个 Ray worker 进程有几十个线程，共用后每个实验的 worker 数从 训练+验证 降为 二者的较大值。
        while len(_POOL) < self.num_processes:
            _POOL.append(ProcWorker(len(_POOL)) if ENV_BACKEND == "proc" else GrowWorker.remote(len(_POOL)))
        self._workers = _POOL[:self.num_processes]
        for i in range(self.num_processes):
            self._call(i, "ready", timeout=600)
        # 任务轮换：第 r 轮（第 r 次训练 rollout，从 0 开始）使用 tasks[r*env_num : (r+1)*env_num]（循环）。
        # 轮次显式计数：每次 rollout 结束时 +1；从检查点恢复时由 MCVLA_START_ROUND（= 检查点步数）给出起点，
        # 保证恢复后的任务与种子序列和不中断时完全一致（各对照组配对不受影响）。
        self._round = int(os.environ.get("MCVLA_START_ROUND", 0) or 0) if is_train else 0
        self.env_round, self.env_seed = {}, {}  # 每个 env 本局的轮次与种子（写入每局日志）
        self.env_reset_kwargs = {}
        if is_train:
            # MCVLA_TRAIN_SEQ（默认 0 = 第一至三轮的序列）：同一臂的第二次训练换一条任务顺序与种子序列，
            # 各臂在同一条序列上仍逐轮配对
            random.Random(TRAIN_SEQ).shuffle(self.tasks)
        # 按能力调度（MCVLA_SCHED=1，src/mcvla/rl/scheduler.py）：每轮的任务与是否带提示由后验决定，代替固定轮换
        self.sched, self._plans = None, {}
        from mcvla.rl.scheduler import TaskScheduler, build_from_env, hintable_fn
        cfg = build_from_env() if is_train else None
        if cfg:
            self.sched = TaskScheduler(self.tasks, group_n, cfg["prior_path"], hintable_fn() if cfg["hint"] else None,
                                       eps=cfg["eps"], seed=TRAIN_SEQ, power=cfg["power"])
            n = self._replay(os.environ.get("MCVLA_EPISODE_LOG"), self._round)
            print(f"[sched] {self.sched.summary()} replayed {n} episodes before round {self._round}", flush=True)

    def _replay(self, path, before_round: int) -> int:
        """从检查点恢复：只重放检查点之前各轮的训练局，后验与不中断时一致。"""
        if not path or not os.path.exists(path):
            return 0
        k = 0
        for line in open(path):
            try:
                e = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if (e.get("split") == "train" and not e.get("excluded_from_update", False) and
                    e.get("round") is not None and int(e["round"]) < before_round):
                self.sched.update(e["task"], float(e["won"]) > 0.5, bool(e.get("hinted")))
                k += 1
        return k

    def _plan(self, round_idx: int):
        if round_idx not in self._plans:
            self._plans[round_idx] = self.sched.plan(round_idx, self.env_num)
            hinted = [t for t, h in self._plans[round_idx] if h]
            print(f"[sched] round {round_idx}: {[t for t, _ in self._plans[round_idx]]} hinted={hinted}", flush=True)
        return self._plans[round_idx]

    def sched_update(self, rows: list[dict]):
        if self.sched is None:
            return
        for r in rows:
            if r.get("split") == "train" and not r.get("excluded_from_update", False):
                self.sched.update(r["task"], float(r["won"]) > 0.5, bool(r.get("hinted")))

    def shuffle_tasks(self):
        """MTRL 的异步循环在每次 rollout 结束后调用它。原实现用未设种子的全局 random 打乱，
        会让不同对照组在同一步拿到不同任务、并打乱验证集的 任务↔种子 对应关系。
        这里不打乱（训练任务已在构造时用固定种子打乱），只把轮次 +1。"""
        if self.is_train:
            self._round += 1
        return None

    def _task_for(self, env_id: int, round_idx: int = 0) -> str:
        if self.sched is not None:
            return self._plan(round_idx)[env_id // self.group_n][0]
        return self.tasks[(round_idx * self.env_num + env_id // self.group_n) % len(self.tasks)]

    def reset_single(self, env_id: int, env_kwargs: dict | None = None):
        round_idx = self._round if self.is_train else 0
        # 种子：同一组（同一任务的 group_n 个副本）共用一个种子 → 组内比较的是同一初始状态下的不同动作
        # （与 verl-agent / GiGPO 的 ALFWorld 做法一致，GiGPO 的相同状态分组也依赖这一点）；
        # 配对设计：不同对照组在同一轮、同一位置拿到相同的种子与任务。验证集每局一个固定种子。
        # 验证种子基数可改（MCVLA_VAL_SEED_BASE），用于把检查点评测分成几批、每批一组不同的固定种子
        val_base = int(os.environ.get("MCVLA_VAL_SEED_BASE", 10_000_019))
        seed = (round_idx * 100003 + env_id // self.group_n + TRAIN_SEQ * 1_000_003) if self.is_train \
            else (val_base + env_id)
        kw = dict(env_kwargs) if env_kwargs is not None else {"task_name": self._task_for(env_id, round_idx), "max_steps": self.max_steps, "seed": seed}
        kw.update(split="train" if self.is_train else "val", round=round_idx,
                  train_seq=TRAIN_SEQ if self.is_train else None)
        if self.sched is not None and env_kwargs is None:
            # 调度器选中带提示的组：组内奇数号的局带提示，偶数号不带（同一种子下直接比较）
            kw["hint"] = bool(self._plan(round_idx)[env_id // self.group_n][1]) and (env_id % self.group_n) % 2 == 1
        self.env_round[env_id], self.env_seed[env_id] = round_idx, kw.get("seed")
        if not hasattr(self, "env_reset_kwargs"):
            self.env_reset_kwargs = {}
        self.env_reset_kwargs[env_id] = dict(kw)
        # 正常 reset 60–150 秒；超时后子进程会被重建，MTRL 的异步循环会重试 reset
        return self._call(env_id, "reset", kw, timeout=float(os.environ.get("MCVLA_RESET_TIMEOUT", 600)))

    def retry_single(self, env_id: int):
        """Reset the same assigned task/seed in a new process for evaluation."""
        if self.is_train:
            raise RuntimeError("Whole-episode retries are only allowed in evaluation")
        kw = dict(self.env_reset_kwargs[env_id])
        self.rebuild_worker(env_id)
        return self._call(env_id, "reset", kw, timeout=float(os.environ.get("MCVLA_RESET_TIMEOUT", 600)))

    def rebuild_worker(self, env_id: int):
        worker = self._workers[env_id]
        if isinstance(worker, ProcWorker):
            worker.restart()
        else:
            ray.kill(worker, no_restart=True)
            replacement = GrowWorker.remote(env_id)
            _POOL[env_id] = self._workers[env_id] = replacement
            ray.get(replacement.ready.remote(), timeout=600)

    def step_single(self, env_id: int, action: dict):
        # 正常一轮约 0.1 秒；超时则该局按出错结束（MTRL 异步循环的异常分支）
        return self._call(env_id, "step", action, timeout=float(os.environ.get("MCVLA_STEP_TIMEOUT", 300)))

    def _call(self, env_id: int, name: str, *args, timeout: float = 1800):
        w = self._workers[env_id]
        if isinstance(w, ProcWorker):
            return w.call(name, *args, timeout=timeout)
        try:
            return ray.get(getattr(w, name).remote(*args), timeout=timeout)
        except Exception as exc:
            underlying = getattr(exc, "cause", exc)
            if not exclude_group_enabled() or name not in ("reset", "step") or not (
                    name == "reset" or isinstance(underlying, EnvironmentInfrastructureError) or
                    isinstance(exc, (ray.exceptions.GetTimeoutError, ray.exceptions.RayActorError))):
                raise
            self.rebuild_worker(env_id)
            raise EnvironmentInfrastructureError(str(exc), details={
                **getattr(underlying, "details", {}), "worker_rebuilt": True,
                "steps_lower_bound": name == "step", "original_error": repr(exc),
            }) from exc

    def _map(self, name: str, args_list: list):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=max(1, len(args_list))) as ex:
            return list(ex.map(lambda ia: self._call(ia[0], name, *ia[1]), enumerate(args_list)))

    # 同步路径（异步 rollout 不使用，保持接口完整）
    def reset(self):
        res = self._map("reset", [({"task_name": self._task_for(i), "max_steps": self.max_steps,
                                    "split": "train" if self.is_train else "val",
                                    "round": self._round if self.is_train else 0,
                                    "train_seq": TRAIN_SEQ if self.is_train else None},)
                                  for i in range(self.num_processes)])
        return [r[0] for r in res], [r[1] for r in res]

    def step(self, actions: list[dict]):
        res = self._map("step", [(a,) for a in actions])
        return [r[0] for r in res], [r[1] for r in res], [r[2] for r in res], [r[3] for r in res]

    def close(self):
        for w in getattr(self, "_workers", []):
            try:
                if isinstance(w, ProcWorker):
                    w.terminate()
                else:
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
