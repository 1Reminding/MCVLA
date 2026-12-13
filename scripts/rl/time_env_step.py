"""计时：GrowWorker 的 reset / 每轮 step（4 个环境步）各花多少时间，以及 Minecraft 本身 env.step 的时间。
用法（.venv-rl，在 OpenHA 根目录、xvfb-run 下）：python scripts/rl/time_env_step.py [任务]
"""
import sys
import time

import ray

from mcvla.rl.grow_env import GrowWorker

task = sys.argv[1] if len(sys.argv) > 1 else "kill_entity:sheep"
ray.init(num_cpus=4, include_dashboard=False, _temp_dir="/tmp/mcvla_timing")
w = GrowWorker.remote(0)
ray.get(w.ready.remote())
t = time.time()
ray.get(w.reset.remote({"task_name": task, "max_steps": 400, "seed": 3}), timeout=900)
print(f"reset {time.time() - t:.1f}s")


def raw_step_time(self, n=20):
    """直接调用 MinecraftSim.step（不经过记录/Φ），测 Minecraft 本身的单步耗时。"""
    import time as _t
    ts = []
    for _ in range(n):
        a = _t.time()
        self.env.step(self.noop)
        ts.append(_t.time() - a)
    return sum(ts) / len(ts)


noop = {"env_actions": [], "valid": True}
ts = []
for _ in range(15):
    t = time.time()
    ray.get(w.step.remote(noop))
    ts.append(time.time() - t)
print(f"GrowWorker.step (1 turn, noop -> 1 env step): mean {sum(ts) / len(ts):.3f}s")
print(f"MinecraftSim.step raw: {ray.get(w.__ray_call__.remote(raw_step_time)):.3f}s")
ray.get(w.close.remote())
