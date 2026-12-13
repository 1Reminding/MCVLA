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


RECIPE_BOOK_SHIFT = 77  # 1.16：打开配方书后容器界面右移 77 像素（GUI 缩放 1）


def origin(img: np.ndarray, shifted: bool = False) -> tuple[int, int]:
    h, w = img.shape[:2]
    return (w - GUI_W) // 2 + (RECIPE_BOOK_SHIFT if shifted else 0), (h - GUI_H) // 2


def gray(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32).mean(axis=2) if img.ndim == 3 else img.astype(np.float32)


def slot_frame_ok(g: np.ndarray, o: tuple[int, int], xy: tuple[int, int]) -> bool:
    """格子边框：上边、左边是深灰 (55)，下边、右边是白色 (255)。与格子里放了什么无关。g 为灰度图。"""
    ox, oy = o
    x, y = ox + xy[0], oy + xy[1]
    h, w = g.shape[:2]
    if x < 1 or y < 1 or x + 17 > w or y + 17 > h:
        return False
    # 物品数量数字画在格子右下角并带阴影，会盖住本格的右/下边框以及右侧、下方格子的左/上边框的后半段。
    # 所以只用上边框的左段和左边框的上段（数字永远碰不到），再要求格子外侧是界面底色（亮灰）。
    top, left = g[y - 1, x - 1: x + 6].mean(), g[y - 1: y + 6, x - 1].mean()
    outside = g[y - 2, x - 1: x + 6].mean() if y >= 2 else 255.0
    return top < 110 and left < 110 and outside > 120


def _layout_slots(name: str) -> list[tuple[int, int]]:
    lay = LAYOUTS[name]
    pts = list(lay.get("grid", []))
    pts += [lay[k] for k in ("input", "fuel") if k in lay]
    return pts


def detect(img: np.ndarray, min_score: float = 0.8):
    """判断当前画面是否显示容器界面、是哪种、是否因配方书偏移。

    打分：背包 36 格 + 该布局的专属格子中，边框特征成立的比例。返回 (layout, origin, score) 或 None。
    """
    best = None
    g = gray(img)
    for shifted in (False, True):
        o = origin(img, shifted)
        inv = [slot_frame_ok(g, o, xy) for xy in INVENTORY_SLOTS.values()]
        inv_score = sum(inv) / len(inv)
        if inv_score < min_score:
            continue
        for name in LAYOUTS:
            own = [slot_frame_ok(g, o, xy) for xy in _layout_slots(name)]
            s = sum(own) / len(own)
            # 专属格子分数相同时，格子更多的布局更具体（3x3 优先于 2x2 子集不会出现，因为坐标不同）
            if best is None or s > best[2] + 1e-9:
                best = (name, o, s)
    if best is None or best[2] < min_score:
        return None
    return best


def crop(img: np.ndarray, xy: tuple[int, int], o: tuple[int, int] | None = None) -> np.ndarray:
    ox, oy = o if o is not None else origin(img)
    x, y = xy
    return img[oy + y: oy + y + 16, ox + x: ox + x + 16].astype(np.float32)


def is_empty(patch: np.ndarray) -> bool:
    """空格子是均匀的灰色：平时 (139,139,139)，鼠标悬停时叠一层半透明白色后约为 197。

    物品图标的像素方差很大，所以用「低方差 + 均值接近这两种底色」判断，兼容 JPEG 噪声。
    """
    g = patch.mean(axis=2) if patch.ndim == 3 else patch
    if float(g.std()) > 9.0:
        return False
    m = float(g.mean())
    return abs(m - 139) < 14 or abs(m - 197) < 14


def is_ghost(patch: np.ndarray) -> bool:
    """配方书「幽灵配方」预览：缺材料时点击配方，格子背景变成偏红色（≈(179,92,92)），里面画半透明的预览物品。

    用格子左上角 2x2 像素（物品图标从不画到这里）判断背景色是否偏红。
    """
    c = patch[1:3, 1:3].reshape(-1, 3).mean(axis=0)
    return bool(c[0] - c[1] > 40 and c[0] - c[2] > 40)


class IconBank:
    """按物品名存模板；用背包槽里已知物品的截图持续补充。"""

    def __init__(self, max_per_item: int = 8):
        self.bank: dict[str, list[np.ndarray]] = {}
        self.max_per_item = max_per_item

    def harvest(self, img: np.ndarray, inventory: dict, o: tuple[int, int]) -> int:
        n = 0
        for key, stack in inventory.items():
            # 槽位键一律按字符串比较：离线探测的 info 经过 JSON 化（键是 "0".."35"），
            # 在线环境直接用 MineStudio 的 info（键是整数 0..35）。只认字符串时在线一个模板都学不到，
            # 网格 / 原料槽里的物品全被判为 unknown，craft / smelt 的里程碑只剩 {0, 1}（第二、三轮受影响）
            key = str(key)
            t = stack.get("type", "none")
            if t in ("none", "air") or key not in INVENTORY_SLOTS:
                continue
            p = crop(img, INVENTORY_SLOTS[key], o)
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
        if is_ghost(patch):
            return "ghost"  # 预览物品，不是真的放进去了
        best, best_d = "unknown", max_dist
        for name, temps in self.bank.items():
            for t in temps:
                d = float(np.abs(patch - t)[_MASK].mean())
                if d < best_d:
                    best, best_d = name, d
        return best


def parse(img: np.ndarray, bank: IconBank, inventory: dict | None = None) -> dict | None:
    """检测界面并解析；没有界面时返回 None。传入 inventory 时顺便补充图标模板。"""
    det = detect(img)
    if det is None:
        return None
    layout, o, score = det
    if inventory is not None:
        bank.harvest(img, inventory, o)
    lay = LAYOUTS[layout]
    out = {"layout": layout, "recipe_book": o[0] != origin(img)[0], "score": round(score, 2)}
    if "grid" in lay:
        out["grid"] = [bank.classify(crop(img, xy, o)) for xy in lay["grid"]]
        out["grid_shape"] = lay["grid_shape"]
    for k in ("input", "fuel"):
        if k in lay:
            out[k] = bank.classify(crop(img, lay[k], o))
    rp = crop(img, lay["result"], o)
    out["result_filled"] = not is_empty(rp) and not is_ghost(rp)
    if "fuel" in lay:
        # 熔炉燃烧时，燃料槽上方的火焰图标（56,36,14x14）是橙黄色；熄灭时是灰色
        ox, oy = o
        fl = img[oy + 36: oy + 50, ox + 56: ox + 70].astype(np.float32)
        # 火焰是淡黄到橙色（例如 (255,224,139)），界面底色 198 是中性灰：用「红明显高于蓝」判断，至少 6 个像素
        hot = (fl[..., 0] > 190) & (fl[..., 0] - fl[..., 2] > 60) & (fl[..., 1] > 110)
        out["lit"] = bool(hot.sum() >= 6)
    if "arrow" in lay:
        ox, oy = o
        x, y, w, h = lay["arrow"]
        reg = img[oy + y: oy + y + h, ox + x: ox + x + w].astype(np.float32)
        # 已烧制的部分是纯白箭头（≈255），未烧制部分是界面底色 198 上的灰色轮廓。
        # 一列里有至少 3 个近白像素才算填充，避免 JPEG 噪声。
        white_cols = ((reg.mean(axis=2) > 240).sum(axis=0) >= 3)
        out["arrow_progress"] = float(white_cols.mean())
    return out


def inventory_visible_check(img: np.ndarray, inventory: dict, o: tuple[int, int]) -> tuple[int, int]:
    """布局自检：info 说有物品的背包槽，画面上应当非空。返回 (一致数, 总数)。"""
    ok = tot = 0
    for key, stack in inventory.items():
        key = str(key)
        if key not in INVENTORY_SLOTS:
            continue
        has = stack.get("type", "none") not in ("none", "air")
        seen = not is_empty(crop(img, INVENTORY_SLOTS[key], o))
        tot += 1
        ok += int(has == seen)
    return ok, tot
