"""Small CPU-only helpers for auditing requested and observed episode starts.

An observation signature is diagnostic, not a guarantee of pixel-exact replay or
deterministic Java physics. UUIDs, wall time, pixels and unrelated mobs are omitted.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

PAIRED_INIT_FIELDS = (
    "paired_init", "initial_signature_version", "reset_attempt", "effective_reset_seed",
    "callback_rng_seed", "task_config_sha256", "initial_state_sha256",
    "requested_init_summary", "initial_state",
)
PAIRED_INIT_SUMMARIES = {"requested_init_summary", "initial_state"}


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def signature(value):
    encoded = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def requested_summary(config):
    callback = config.get("callback", {})
    return jsonable({
        "world_seed": config.get("seed"),
        "task_name": config.get("task_name"),
        "commands": callback.get("commands", []),
        "inventory_spec": callback.get("init_inventory", {}),
        "mob_spec": callback.get("mobs", []),
        "initial_action_count": len(config.get("init_actions", [])),
        "maximum_steps": config.get("maximum_steps"),
    })


def observed_summary(info, task_name):
    summary = jsonable({
        "player_pos": info.get("player_pos"),
        "inventory": info.get("inventory"),
        "equipped_items": info.get("equipped_items"),
        "health": info.get("health"),
        "isGuiOpen": bool(info.get("isGuiOpen", info.get("is_gui_open", False))),
    })
    if task_name.startswith("kill_entity:"):
        target = task_name.split(":", 1)[1].replace("_", "")
        fields = ("name", "x", "y", "z", "yaw", "pitch", "health", "is_baby")
        mobs = [{key: mob[key] for key in fields if key in mob}
                for mob in (info.get("mobs") or [])
                if target in str(mob.get("name", "")).lower().replace("_", "")]
        summary["target_mobs"] = sorted(jsonable(mobs), key=lambda x: json.dumps(x, sort_keys=True))
        summary["mobs_query_available"] = info.get("mobs") is not None
    return summary
