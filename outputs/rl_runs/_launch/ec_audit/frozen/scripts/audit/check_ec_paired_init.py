"""CPU-only pairing acceptance; no Minecraft, model weights, or GPU initialization."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import gymnasium
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from mcvla.rl import grow_env
from mcvla.rl.paired_init import observed_summary, signature, PAIRED_INIT_FIELDS


def module(name, **values):
    result = ModuleType(name)
    result.__dict__.update(values)
    return result


def check_summon():
    path = ROOT / "third_party/GROW/third_party/OpenHA/openagents/envs/callbacks/summon_mobs.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    namespace = {"MinecraftCallback": object}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    class NoopCallback:
        def __init__(self, *args, **kwargs):
            pass
    class FakeSim(gymnasium.Env):
        constructor_calls = 0
        def __init__(self, **kwargs):
            # Simulate one-time import/constructor RNG consumption on a cold worker.
            if not FakeSim.constructor_calls:
                random.random(); np.random.random()
            FakeSim.constructor_calls += 1
            self.world_seed = kwargs["seed"]
            self.callbacks = kwargs["callbacks"]
            self.commands = []
            self.env = SimpleNamespace(execute_cmd=self.execute_cmd)
        def execute_cmd(self, command):
            self.commands.append(command)
            return {}, 0, False, {}
        def _wrap_obs_info(self, obs, info):
            return obs, info
        def reset(self):
            self.callback_rng_probe = (random.random(), float(np.random.random()))
            for callback in self.callbacks:
                if hasattr(callback, "after_reset"):
                    callback.after_reset(self, {}, {})
    replacements = {
        "minestudio.simulator": module("minestudio.simulator", MinecraftSim=FakeSim),
        "minestudio.simulator.callbacks": module("minestudio.simulator.callbacks", RewardsCallback=NoopCallback),
        "minestudio.simulator.callbacks.callback": module("minestudio.simulator.callbacks.callback", MinecraftCallback=NoopCallback),
        "openagents.envs.callbacks": module("openagents.envs.callbacks", CommandsCallback=NoopCallback,
            InitInventoryCallback=NoopCallback, SummonMobsCallback=namespace["SummonMobsCallback"]),
    }
    core = grow_env.GrowEnvCore()
    core.fam = "kill"
    core.effective_reset_seed = 123
    config = {"seed": 2024, "init_actions": [], "rewards": [], "callback": {
        "init_inventory": {}, "commands": [],
        "mobs": [{"name": "sheep", "number": 1, "range_x": [-1, 1], "range_z": [2, 7]}]}}
    with patch.dict(sys.modules, replacements):
        outputs = {}
        for paired in (False, True):
            FakeSim.constructor_calls = 0
            core.paired_init = paired
            commands = []
            probes = []
            for _ in range(2):
                random.seed(123)
                np.random.seed(123)
                simulator = core._make_env(config)
                assert simulator.world_seed == 2024
                commands.append(simulator.commands)
                probes.append(simulator.callback_rng_probe)
            assert (probes[0] == probes[1]) == paired
            outputs[paired] = commands
    assert outputs[False][0] != outputs[False][1], "Legacy callback unexpectedly paired; inspect entropy source"
    assert outputs[True][0] == outputs[True][1]
    return {"real_callback_with_mock_simulator": True, "paired_summon_commands": outputs[True][0],
            "world_seed_unchanged": True, "legacy_callback_uses_independent_entropy": True,
            "cold_and_warm_constructor_rng_consumption_neutralized": True}


def check_real_inventory_callbacks():
    from openagents.envs.tasks.task_manager import gen_task_config
    from openagents.envs.callbacks import InitInventoryCallback, SummonMobsCallback
    class FakeEnv:
        def __init__(self):
            self.commands = []
        def execute_cmd(self, command):
            self.commands.append(command)
            return {"inventory": {}}, 0, False, {}
        def step(self, action):
            return {"inventory": {}}, 0, False, {}
        def noop_action(self):
            return {}
    class FakeSim(gymnasium.Env):
        def __init__(self, seed):
            self.env = FakeEnv()
            self.np_random = np.random.default_rng(seed)
        def _wrap_obs_info(self, obs, info):
            return obs, info
    tasks = ["mine_block:oak_log", "kill_entity:sheep", "craft_item:crafting_table",
             "craft_item:chest", "craft_item:green_dye"]
    def initialize(task, seed, startup_draws):
        random.seed(seed); np.random.seed(seed)
        config = gen_task_config(task, difficulty="zero")
        config_hash = signature(config)
        inv = config["callback"]["init_inventory"]
        callback = InitInventoryCallback(inv.get("init_inventory", []),
            inventory_distraction_level=inv.get("inventory_distraction_level", [0]),
            equip_distraction_level=inv.get("equip_distraction_level", [0]),
            forbidden_slots=inv.get("forbidden_slots", []))
        callback._check = lambda obs: (True, callback.slot_num)
        for _ in range(startup_draws):
            random.random(); np.random.random()
        random.seed(seed); np.random.seed(seed)
        sim = FakeSim(seed)
        callback.after_reset(sim, {}, {})
        if config["callback"].get("mobs"):
            SummonMobsCallback(config["callback"]["mobs"]).after_reset(sim, {}, {})
        return config_hash, sim.env.commands
    for task in tasks:
        for seed in range(32):
            assert initialize(task, seed, 0) == initialize(task, seed, 100), (task, seed)
    return {"tasks": tasks, "seeds_per_task": 32, "paired_cases": 160,
            "real_task_configs_and_inventory_and_summon_callbacks": True,
            "constructor_rng_consumption_neutralized": True}


def check_reset_and_logging():
    info = {"pov": np.zeros((8, 8, 3), dtype=np.uint8), "health": np.float32(20),
            "player_pos": {"x": 1., "y": 64., "z": 1., "yaw": 0., "pitch": 0.},
            "inventory": {"0": {"type": "iron_axe", "quantity": np.int64(1)}},
            "equipped_items": {"mainhand": {"type": "iron_axe"}}}
    class FakeEnv:
        def __init__(self):
            self.steps = 0
        def noop_action(self):
            return {}
        def step(self, action):
            self.steps += 1
            return {}, float(self.steps > 1), False, False, info
        def close(self):
            pass
    def config(task_name, difficulty):
        return {"task_name": task_name, "seed": 2024, "task_description": str(random.random()),
                "init_actions": [], "maximum_steps": 600, "rewards": [], "callback": {}}
    replacements = {
        "openagents.envs.tasks.craft_item": module("openagents.envs.tasks.craft_item", get_available_craft_item_tasks=lambda: []),
        "openagents.envs.tasks.task_manager": module("openagents.envs.tasks.task_manager", gen_task_config=config),
    }
    requested = {"task_name": "mine_block:oak_log", "seed": 123, "round": 0, "split": "train", "train_seq": 0, "reset_jitter": 0}
    signatures = {}
    with tempfile.TemporaryDirectory(prefix="ec_pairing_") as temporary, patch.dict(sys.modules, replacements), patch.object(grow_env.time, "sleep"):
        for paired in (False, True):
            with patch.dict(os.environ, {"MCVLA_PAIRED_INIT": "1" if paired else "", "MCVLA_HINT": ""}):
                core = grow_env.GrowEnvCore()
                generated = []
                def make_env(task_config):
                    generated.append((signature(task_config), core.effective_reset_seed))
                    random.random()  # A failed attempt may have consumed arbitrary RNG draws.
                    if len(generated) == 1:
                        raise RuntimeError("Deliberate transient initialization failure")
                    return FakeEnv()
                with patch.object(core, "_make_env", side_effect=make_env), patch.object(grow_env, "DUMP_DIR", temporary if paired else None), patch.object(grow_env, "DUMP_TRAIN_ONLY", paired), contextlib.redirect_stderr(io.StringIO()):
                    _, reset_info = core.reset(requested)
                signatures[paired] = generated
                if not paired:
                    assert "paired_init" not in reset_info
                    continue
                assert reset_info["reset_attempt"] == 1 and reset_info["effective_reset_seed"] == 123
                assert reset_info["initial_state_sha256"] == signature(reset_info["initial_state"])
                assert reset_info["task_config_sha256"] == generated[-1][0]
                # Reset can follow arbitrary validation draws and a fresh segment.
                random.random(); np.random.random()
                # Exercise the real short-trajectory diagnostics and strict frame save.
                _, _, done, last = core.step({"env_actions": [{}], "thought": "test-action", "valid": True})
                assert done
                meta = json.loads((core._dump / "meta.json").read_text())
                assert all(last[key] == meta[key] for key in PAIRED_INIT_FIELDS)
                # Import the real manager with only its external base class replaced.
                class Base:
                    def success_evaluator(self, **kwargs):
                        return {}
                base_module = module("agent_system.environments.base", EnvironmentManagerBase=Base, to_numpy=np.asarray)
                with patch.dict(sys.modules, {"agent_system.environments.base": base_module}):
                    from mcvla.rl.grow_manager import GrowEnvironmentManager
                    manager = object.__new__(GrowEnvironmentManager)
                    manager.envs = SimpleNamespace(is_train=True, env_round={0: 0}, env_seed={0: 123})
                    log = Path(temporary) / "episodes.jsonl"
                    with patch.dict(os.environ, {"MCVLA_EPISODE_LOG": str(log)}):
                        manager.success_evaluator(total_infos=[[last]], total_batch_list=[[{"active_masks": True}]])
                    row = json.loads(log.read_text())
                    assert all(row[key] == last[key] for key in PAIRED_INIT_FIELDS)
    assert signatures[False][0][1] == 123 and signatures[False][1][1] == 124
    assert signatures[False][0][0] != signatures[False][1][0]
    assert signatures[True][0] == signatures[True][1]
    return {"paired_retry_preserves_effective_seed_and_config": True,
            "legacy_retry_seed_plus_attempt_unchanged": True,
            "requested_and_observed_signatures_separate": True,
            "terminal_info_frame_meta_and_episode_log_equal": True}


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "third_party/GROW/third_party/OpenHA"))
    result = {"cpu_only": True, "minecraft_launched": False, "summon": check_summon(),
              "reset": check_reset_and_logging(), "inventory_callbacks": check_real_inventory_callbacks()}
    print(json.dumps(result, indent=2))
