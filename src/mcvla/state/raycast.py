"""准星射线：用玩家位置、视角和 info['voxels'] 计算准星对准的方块，以及到目标方块的距离和角度。

约定（已用探测数据核对）：
- voxels 是相对 floor(玩家脚底坐标) 的整数偏移，只列出非空气方块：[{x, y, z, type}, ...]
- MC 视角：yaw=0 朝 +Z，yaw 顺时针增大；pitch>0 向下看
- 眼睛高度 1.62（站立）
"""
from __future__ import annotations

import math
from dataclasses import dataclass

EYE_HEIGHT = 1.62
REACH = 4.5  # 生存模式方块交互距离
PASS_THROUGH = {"air", "cave_air", "void_air", "water", "lava", "bubble_column"}


def strip_ns(name: str) -> str:
    return name.split(":", 1)[-1]


def view_dir(pitch_deg: float, yaw_deg: float) -> tuple[float, float, float]:
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    return (-math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p))


def voxel_map(voxels) -> dict[tuple[int, int, int], str]:
    if not voxels:
        return {}
    return {(int(v["x"]), int(v["y"]), int(v["z"])): strip_ns(v["type"]) for v in voxels}


def eye_origin(pos: dict) -> tuple[float, float, float]:
    """眼睛在「以 floor(脚底) 为原点的方块坐标系」中的位置。"""
    x, y, z = float(pos["x"]), float(pos["y"]), float(pos["z"])
    return (x - math.floor(x), y - math.floor(y) + EYE_HEIGHT, z - math.floor(z))


@dataclass
class Hit:
    block: str
    cell: tuple[int, int, int]
    dist: float


def raycast(pos: dict, vmap: dict, max_dist: float = REACH) -> Hit | None:
    """Amanatides–Woo 体素遍历，返回第一个非透过方块。"""
    ox, oy, oz = eye_origin(pos)
    dx, dy, dz = view_dir(float(pos["pitch"]), float(pos["yaw"]))
    cell = [math.floor(ox), math.floor(oy), math.floor(oz)]
    step, t_max, t_delta = [], [], []
    for o, d, c in ((ox, dx, cell[0]), (oy, dy, cell[1]), (oz, dz, cell[2])):
        if abs(d) < 1e-12:
            step.append(0); t_max.append(math.inf); t_delta.append(math.inf)
        else:
            s = 1 if d > 0 else -1
            step.append(s)
            boundary = c + (1 if s > 0 else 0)
            t_max.append((boundary - o) / d)
            t_delta.append(abs(1.0 / d))
    t = 0.0
    while t <= max_dist:
        b = vmap.get(tuple(cell))
        if b is not None and b not in PASS_THROUGH:
            return Hit(b, tuple(cell), t)
        i = min(range(3), key=lambda k: t_max[k])
        t = t_max[i]
        cell[i] += step[i]
        t_max[i] += t_delta[i]
    return None


def _first_hit_along(origin, direction, vmap, max_dist):
    """沿任意方向做体素遍历，返回第一个非透过方块的格子坐标（没有则 None）。"""
    ox, oy, oz = origin
    dx, dy, dz = direction
    cell = [math.floor(ox), math.floor(oy), math.floor(oz)]
    step, t_max, t_delta = [], [], []
    for o, d, c in ((ox, dx, cell[0]), (oy, dy, cell[1]), (oz, dz, cell[2])):
        if abs(d) < 1e-12:
            step.append(0); t_max.append(math.inf); t_delta.append(math.inf)
        else:
            s = 1 if d > 0 else -1
            step.append(s)
            t_max.append(((c + (1 if s > 0 else 0)) - o) / d)
            t_delta.append(abs(1.0 / d))
    t = 0.0
    while t <= max_dist:
        b = vmap.get(tuple(cell))
        if b is not None and b not in PASS_THROUGH:
            return tuple(cell)
        i = min(range(3), key=lambda k: t_max[k])
        t = t_max[i]
        cell[i] += step[i]
        t_max[i] += t_delta[i]
    return None


def visible_target(pos: dict, vmap: dict, targets: set[str], fov_deg: float = 40.0, max_check: int = 24):
    """画面中「看得见」的最近目标方块：在视野锥内（与视线夹角 ≤ fov_deg），且从眼睛到方块中心的射线
    第一个碰到的就是它（不被其他方块遮挡）。返回 (距离, 夹角, 格子) 或 None。

    与只看 voxels 的 nearest_target 不同：墙后、地下的目标不算看得见。策略只看像素，
    以可见性定义进度与它能感知到的信息一致。
    """
    ox, oy, oz = eye_origin(pos)
    d = view_dir(float(pos["pitch"]), float(pos["yaw"]))
    cands = []
    for (x, y, z), b in vmap.items():
        if b not in targets:
            continue
        vx, vy, vz = x + 0.5 - ox, y + 0.5 - oy, z + 0.5 - oz
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist < 1e-6:
            continue
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (vx * d[0] + vy * d[1] + vz * d[2]) / dist))))
        if ang <= fov_deg:
            cands.append((dist, ang, (x, y, z), (vx / dist, vy / dist, vz / dist)))
    cands.sort()
    for dist, ang, cell, u in cands[:max_check]:
        if _first_hit_along((ox, oy, oz), u, vmap, dist + 0.9) == cell:
            return dist, ang, cell
    return None


def nearest_target(pos: dict, vmap: dict, targets: set[str]):
    """到最近目标方块中心的距离（米）和与视线的夹角（度）；视野范围内没有则返回 None。"""
    ox, oy, oz = eye_origin(pos)
    d = view_dir(float(pos["pitch"]), float(pos["yaw"]))
    best = None
    for (x, y, z), b in vmap.items():
        if b not in targets:
            continue
        vx, vy, vz = x + 0.5 - ox, y + 0.5 - oy, z + 0.5 - oz
        dist = math.sqrt(vx * vx + vy * vy + vz * vz)
        if dist < 1e-6:
            continue
        cos = (vx * d[0] + vy * d[1] + vz * d[2]) / dist
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
        if best is None or dist < best[0]:
            best = (dist, ang, (x, y, z))
    return best
