"""GUI 格子解析：从画面读出合成格、产物格、熔炉槽位里有没有物品、是什么物品。

依据：
- 渲染分辨率 640x360 下 GUI 缩放为 1，容器界面是标准的 176x166 贴图，居中绘制；
- 格子图标 16x16，坐标取自原版容器贴图布局；
- 图标模板「自监督」获取：info['inventory'] 告诉我们每个背包槽里是什么物品，
  而背包槽在同一帧里可见，所以可以直接截出带标签的模板，不需要人工标注。
"""
from __future__ import annotations

import numpy as np

GUI_W, GUI_H = 176, 166
SLOT_BG = np.array([139, 139, 139], dtype=np.float32)

# 背包槽：info 键 0-8 是快捷栏，9-35 是主背包（三行）
INVENTORY_SLOTS = {str(i): (8 + 18 * i, 142) for i in range(9)}
INVENTORY_SLOTS.update({str(9 + r * 9 + c): (8 + 18 * c, 84 + 18 * r) for r in range(3) for c in range(9)})

LAYOUTS = {
    # 按 E 打开的背包界面（2x2 合成）
    "inventory": {
        "grid": [(98 + 18 * c, 18 + 18 * r) for r in range(2) for c in range(2)],
        "grid_shape": (2, 2),
        "result": (154, 28),
    },
    # 工作台（3x3 合成）
    "crafting_table": {
        "grid": [(30 + 18 * c, 17 + 18 * r) for r in range(3) for c in range(3)],
        "grid_shape": (3, 3),
        "result": (124, 35),
    },
    # 熔炉
    "furnace": {
        "input": (56, 17),
        "fuel": (56, 53),
        "result": (116, 35),
        "arrow": (79, 34, 24, 17),  # x, y, w, h：烧制进度箭头
    },
}

# 数量数字画在图标右下角，模板匹配时遮掉
_MASK = np.ones((16, 16), dtype=bool)
_MASK[8:, 6:] = False


def origin(img: np.ndarray) -> tuple[int, int]:
    h, w = img.shape[:2]
    return (w - GUI_W) // 2, (h - GUI_H) // 2


def crop(img: np.ndarray, xy: tuple[int, int]) -> np.ndarray:
    ox, oy = origin(img)
    x, y = xy
    return img[oy + y: oy + y + 16, ox + x: ox + x + 16].astype(np.float32)


def is_empty(patch: np.ndarray, tol: float = 14.0) -> bool:
    """空格子是均匀的 (139,139,139)。JPEG 压缩会带来少量噪声，用均值偏差判断。"""
    return float(np.abs(patch - SLOT_BG).mean()) < tol


class IconBank:
    """按物品名存模板；用背包槽里已知物品的截图持续补充。"""

    def __init__(self, max_per_item: int = 8):
        self.bank: dict[str, list[np.ndarray]] = {}
        self.max_per_item = max_per_item

    def harvest(self, img: np.ndarray, inventory: dict) -> int:
        n = 0
        for key, stack in inventory.items():
            t = stack.get("type", "none")
            if t in ("none", "air") or key not in INVENTORY_SLOTS:
                continue
            p = crop(img, INVENTORY_SLOTS[key])
            if is_empty(p):
                continue  # 被光标遮挡或渲染延迟
            lst = self.bank.setdefault(t, [])
            if len(lst) < self.max_per_item:
                lst.append(p)
                n += 1
        return n

    def classify(self, patch: np.ndarray, max_dist: float = 40.0) -> str:
        if is_empty(patch):
            return "empty"
        best, best_d = "unknown", max_dist
        for name, temps in self.bank.items():
            for t in temps:
                d = float(np.abs(patch - t)[_MASK].mean())
                if d < best_d:
                    best, best_d = name, d
        return best


def parse(img: np.ndarray, layout: str, bank: IconBank) -> dict:
    lay = LAYOUTS[layout]
    out = {}
    if "grid" in lay:
        out["grid"] = [bank.classify(crop(img, xy)) for xy in lay["grid"]]
        out["grid_shape"] = lay["grid_shape"]
    for k in ("input", "fuel"):
        if k in lay:
            out[k] = bank.classify(crop(img, lay[k]))
    out["result_filled"] = not is_empty(crop(img, lay["result"]))
    if "arrow" in lay:
        ox, oy = origin(img)
        x, y, w, h = lay["arrow"]
        reg = img[oy + y: oy + y + h, ox + x: ox + x + w].astype(np.float32)
        # 进度箭头填充部分是白色，未填充是灰色轮廓：按列统计白色像素比例
        white_cols = (reg.mean(axis=2) > 200).any(axis=0)
        out["arrow_progress"] = float(white_cols.mean())
    return out


def inventory_visible_check(img: np.ndarray, inventory: dict) -> tuple[int, int]:
    """布局自检：info 说有物品的背包槽，画面上应当非空。返回 (一致数, 总数)。"""
    ok = tot = 0
    for key, stack in inventory.items():
        if key not in INVENTORY_SLOTS:
            continue
        has = stack.get("type", "none") not in ("none", "air")
        seen = not is_empty(crop(img, INVENTORY_SLOTS[key]))
        tot += 1
        ok += int(has == seen)
    return ok, tot
