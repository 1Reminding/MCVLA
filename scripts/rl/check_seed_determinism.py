"""检查：同一任务、同一种子的两个 worker，开局画面是否逐字节相同（GiGPO 的相同状态分组依赖这一点）。
用法（.venv-rl）：python scripts/rl/check_seed_determinism.py [任务 ...]
"""
import hashlib
import sys

import numpy as np
import ray

from mcvla.rl.grow_env import GrowWorker

tasks = sys.argv[1:] or ["mine_block:oak_log", "kill_entity:sheep", "craft_item:crafting_table"]
ray.init(num_cpus=16, include_dashboard=False, _temp_dir="/tmp/mcvla_seedcheck")
ws = [GrowWorker.remote(i) for i in range(2 * len(tasks))]
ray.get([w.ready.remote() for w in ws])
futs = []
for j, t in enumerate(tasks):
    for k in range(2):
        futs.append(ws[2 * j + k].reset.remote({"task_name": t, "max_steps": 40, "seed": 12345}))
res = ray.get(futs, timeout=1800)
noop = {"env_actions": [], "valid": True}
for j, t in enumerate(tasks):
    a, b = res[2 * j][0], res[2 * j + 1][0]
    md5 = [hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()[:8] for x in (a, b)]
    diff = float(np.abs(a.astype(int) - b.astype(int)).mean())
    # 再走 3 轮空动作，看画面是否保持一致
    later = []
    for _ in range(3):
        oa = ray.get(ws[2 * j].step.remote(noop))[0]
        ob = ray.get(ws[2 * j + 1].step.remote(noop))[0]
        later.append(float(np.abs(oa.astype(int) - ob.astype(int)).mean()))
    print(f"{t}: reset md5 {md5} same={md5[0] == md5[1]} mean|diff|={diff:.2f}  after noop turns: {[round(x, 2) for x in later]}")
for w in ws:
    ray.get(w.close.remote())
