"""Environment-fault quarantine for the paired EC experiments.

This module has no simulator/trainer dependencies, so the ledger and the exact
stop boundaries can be checked on CPU before allocating the eight GPUs.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path


def exclude_group_enabled() -> bool:
    return os.environ.get("MCVLA_INFRA_POLICY", "") == "exclude_group"


class EnvironmentInfrastructureError(RuntimeError):
    """A failed environment operation; never replay its action after recovery."""

    def __init__(self, reason: str, *, details: dict | None = None):
        super().__init__(reason)
        self.details = details or {}


def group_key(row: dict) -> tuple[int, int, int]:
    return int(row["train_seq"]), int(row["round"]), int(row["group_id"])


def append_excluded_groups(path: str, groups: list[dict]) -> int:
    """Append once per global round/group; return cumulative count across segments.

    A single file belongs to one run family, e.g. all six ec0 segments. Corrupt
    records must fail visibly: treating a damaged ledger as empty resets both
    the safety threshold and the consolidation exclusion list.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        seen = set()
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                seen.add(group_key(json.loads(line)))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid infrastructure ledger {target}:{line_number}") from exc
        stream.seek(0, os.SEEK_END)
        for group in groups:
            key = group_key(group)
            if key not in seen:
                stream.write(json.dumps({**group, "time": time.time()}, ensure_ascii=False) + "\n")
                seen.add(key)
        stream.flush()
        os.fsync(stream.fileno())
        return len(seen)


def enforce_exclusion_budget(current: int, cumulative: int) -> None:
    if current > 2 or cumulative > 36:
        raise RuntimeError(
            "MCVLA infrastructure exclusion threshold exceeded: "
            f"iteration={current} (limit 2), cumulative={cumulative} (limit 36). "
            "Rollout evidence was saved; stop before updating the model."
        )
