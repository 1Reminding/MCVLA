"""构建 Φ 片段标签的抽查集。

从 phi_stats 缓存的分量重算 Φ 和片段标签（推进/停滞/倒退），按「任务族 × 标签」分层抽样；
每个片段拼成一张图：起点 | 中点 | 终点三帧（取自 _records 中逐步保存的原始 PNG），并附动作摘要。
评审者只看到 items.jsonl（不含我们的标签）；我们的标签单独存在 key.jsonl。

用法：python scripts/audit/build_audit.py --probe outputs/probe_v3 --phi outputs/phi_v2 --out outputs/audit_v3         --per-cell 25 --natural-per-fam 60 --cap-per-traj 2 --seed 2
两部分：A = 按「任务族 × Φ 标签」分层（估计精确率）；B = 按自然分布随机抽（估计整体一致率、召回率）。
"""
import argparse
import base64
import io
import json
import os
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), os.environ["OPENHA_ROOT"]]
from mcvla.credit import phi as P  # noqa: E402

EPS, MIN_LEN = 0.02, 8
KEYS = ["forward", "back", "left", "right", "jump", "sneak", "sprint", "attack", "use", "drop", "inventory"]


def record_dirs(worker: Path, task: str) -> list[Path]:
    base = worker / "_records" / "GROW-b7d0a0b886b8-jarvis-openha" / task
    return sorted(base.iterdir()) if base.exists() else []


def load_frame(ep_lines: list[str], idx: int) -> Image.Image:
    j = json.loads(ep_lines[idx])
    return Image.open(io.BytesIO(base64.b64decode(j["base64"]))).convert("RGB")


def action_summary(rows, s, e, mapper, tr, gui: bool) -> str:
    from openagents.agents.base_agent import MineCraftAgent

    cnt, cam = Counter(), np.zeros(2)
    for r in rows[s:e]:
        a = r["agent_action"]
        if not isinstance(a, dict):
            continue
        env = MineCraftAgent.agent_action_to_env_action(
            action={k: np.array(v) for k, v in a.items()}, action_mapper=mapper, action_transformer=tr)
        for k in KEYS:
            if np.asarray(env.get(k, 0)).any():
                cnt[k] += 1
        for k, v in env.items():
            if k.startswith("hotbar") and np.asarray(v).any():
                cnt[k] += 1
        cam += np.abs(np.asarray(env.get("camera", [0, 0]), dtype=float).reshape(-1)[:2])
    n = e - s
    keys = ", ".join(f"{k} held {v}/{n} steps" for k, v in cnt.most_common()) or "no keys pressed"
    mv = "mouse/cursor movement" if gui else "camera rotation"
    return f"{keys}; total {mv}: {cam[0]:.0f} (vertical) / {cam[1]:.0f} (horizontal) degrees"


def compose(frames, titles) -> Image.Image:
    w, h = frames[0].size
    canvas = Image.new("RGB", (w * len(frames), h + 22), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, (f, t) in enumerate(zip(frames, titles)):
        canvas.paste(f, (i * w, 22))
        d.text((i * w + 6, 4), t, fill=(0, 0, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="outputs/probe_v3")
    ap.add_argument("--phi", default="outputs/phi_v2")
    ap.add_argument("--out", default="outputs/audit_v1")
    ap.add_argument("--per-cell", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--natural-per-fam", type=int, default=0, help="B 部分：每个任务族内按自然分布随机抽取的片段数")
    ap.add_argument("--cap-per-traj", type=int, default=2, help="每条轨迹最多贡献的片段数")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)

    from openagents.agents.base_agent import MineCraftAgent
    from openagents.envs.tasks.craft_item import get_available_craft_item_tasks

    mapper, tr = MineCraftAgent.init_action_mapper_and_transformer()
    craft = set(get_available_craft_item_tasks())
    cache = pickle.load(open(Path(a.phi) / "components.pkl", "rb"))
    probe = Path(a.probe)

    # 收集候选片段
    cands = []
    for key, comp in cache.items():
        if key.startswith("__") or not key.startswith(probe.name + "/"):
            continue
        d = probe.parent / key
        summ = json.load(open(d / "summary.json"))
        task = summ["task"]
        f = task.split(":")[0]
        fam = {"mine_block": "mine", "kill_entity": "kill"}.get(f, "craft" if task in craft else "smelt")
        phi = P.combine(fam, comp)
        done = comp["done"]
        done_idx = int(np.argmax(done)) if done.any() else len(phi)
        for s, e in P.segments(comp["phase"]):
            if s >= done_idx or e - s < MIN_LEN or s == 0:
                continue
            e2 = min(e, done_idx)
            if e2 - s < MIN_LEN:
                continue
            dphi = float(phi[e2 - 1] - phi[s - 1])
            lab = "progress" if dphi > EPS else "regress" if dphi < -EPS else "neutral"
            cands.append(dict(key=key, dir=d, task=task, fam=fam, s=s, e=e2, dphi=dphi, label=lab,
                              success=bool(summ["success"])))
    print("candidate segments:", Counter((c["fam"], c["label"]) for c in cands))

    rng = random.Random(a.seed)
    per_traj = Counter()

    def take(pool, n, part):
        """随机抽 n 个，但每条轨迹总共最多贡献 cap 个片段（避免样本聚集在少数轨迹上）。"""
        pool = pool[:]
        rng.shuffle(pool)
        got = []
        for c in pool:
            if len(got) >= n:
                break
            # 每部分分别限额：A、B 各自每条轨迹最多 cap 个片段；同一片段不会同时进入两部分
            if per_traj[(part, c["key"])] >= a.cap_per_traj or c.get("part"):
                continue
            c["part"] = part
            per_traj[(part, c["key"])] += 1
            got.append(c)
        return got

    chosen = []
    # A 部分：按「任务族 × Φ 标签」分层，估计每类标签的精确率
    cells = [(fam, lab) for fam in ("mine", "kill", "craft", "smelt") for lab in ("progress", "neutral", "regress")]
    # 最稀有的格子先抽，避免它们的轨迹名额被大格子占满
    cells.sort(key=lambda fl: sum(1 for c in cands if c["fam"] == fl[0] and c["label"] == fl[1]))
    for fam, lab in cells:
        chosen += take([c for c in cands if c["fam"] == fam and c["label"] == lab], a.per_cell, "A")
    # B 部分：从全部候选片段中按自然分布随机抽（与 A 不重复），估计整体一致率和召回率
    # 每个任务族各抽 natural_per_fam 个，族内按自然分布（汇总时按任务族宏平均）
    if a.natural_per_fam:
        for fam in ("mine", "kill", "craft", "smelt"):
            chosen += take([c for c in cands if c["fam"] == fam], a.natural_per_fam, "B")
    rng.shuffle(chosen)

    items, keys = [], []
    ep_cache = {}
    # 编号按打乱后的顺序分配（评审看到的顺序是随机的），但按轨迹顺序处理，避免反复读取大的 episode 文件
    for n, c in sorted(enumerate(chosen), key=lambda x: x[1]["key"]):
        d = c["dir"]
        rows = [json.loads(l) for l in open(d / "steps.jsonl")]
        worker, rep = d.parent.parent, int(d.parent.name[3:])
        recs = record_dirs(worker, c["task"])
        if rep >= len(recs):
            continue
        ep_f = recs[rep] / "episode.jsonl"
        if ep_f not in ep_cache:
            ep_cache.clear()
            ep_cache[ep_f] = open(ep_f).read().splitlines()
        lines = ep_cache[ep_f]
        offset = len(lines) - len(rows)  # 前面是开局动作（打开界面等）的帧
        if offset < 0:
            continue
        s, e = c["s"], c["e"]
        m = (s + e) // 2
        # rows[i] 是第 i+1 步之后的观测 → episode 行号 offset + i
        idx = [offset + s - 1, offset + m - 1, offset + e - 1]
        frames = [load_frame(lines, i) for i in idx]
        gui = c["fam"] in ("craft", "smelt")
        img = compose(frames, [f"START (step {s})", f"MIDDLE (step {m})", f"END (step {e})"])
        iid = f"a{n:03d}"
        img.save(out / "img" / f"{iid}.png")
        instr = c["task"].replace(":", " ").replace("_", " ")
        items.append({"id": iid, "image": f"img/{iid}.png", "task": instr, "n_steps": e - s,
                      "seconds": round((e - s) / 20, 1), "gui": gui,
                      "actions": action_summary(rows, s, e, mapper, tr, gui)})
        keys.append({"id": iid, "part": c["part"], "label": c["label"], "dphi": round(c["dphi"], 3), "fam": c["fam"],
                     "task": c["task"], "traj": c["key"], "s": s, "e": e, "success": c["success"]})
    order = {it["id"]: i for i, it in enumerate(sorted(items, key=lambda x: x["id"]))}
    items.sort(key=lambda x: order[x["id"]])
    keys.sort(key=lambda x: order[x["id"]])
    with open(out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    with open(out / "key.jsonl", "w") as f:
        for k in keys:
            f.write(json.dumps(k) + "\n")
    print("audit items:", len(items), Counter((k["part"], k["fam"], k["label"]) for k in keys))
    print("distinct trajectories:", len({k["traj"] for k in keys}), "tasks:", len({k["task"] for k in keys}))


if __name__ == "__main__":
    main()
