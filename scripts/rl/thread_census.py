"""统计一个 GrowWorker（及其 Minecraft）的线程构成，用来压低线程数。用法（.venv-rl）：python scripts/rl/thread_census.py"""
import collections
import os
import re
import subprocess

import ray

from mcvla.rl.grow_env import GrowWorker


def census(pid: int) -> tuple[int, list]:
    names = []
    for t in os.listdir(f"/proc/{pid}/task"):
        try:
            names.append(re.sub(r"[-_ #]?\d+$", "#", open(f"/proc/{pid}/task/{t}/comm").read().strip()))
        except OSError:
            pass
    return len(names), collections.Counter(names).most_common(8)


ray.init(num_cpus=4, include_dashboard=False, _temp_dir="/tmp/mcvla_census")
w = GrowWorker.remote(0)
pid = ray.get(w.ready.remote()) and ray.get(w.__ray_call__.remote(lambda self: os.getpid()))
print("worker idle:", census(pid))
ray.get(w.reset.remote({"task_name": "kill_entity:sheep", "max_steps": 20, "seed": 1}), timeout=900)
print("worker with env:", census(pid))
out = subprocess.run(["pgrep", "-f", "java -Xmx2[G]"], capture_output=True, text=True).stdout.split()
for p in out:
    print("java", p, census(int(p)))
ray.get(w.close.remote())
