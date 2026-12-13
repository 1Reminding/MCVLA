"""ProcWorker 单元测试：两个子进程环境（同任务同种子）reset / step、子进程线程数、子进程中的异常能传回父进程、关闭后子进程退出。
用法（.venv-rl，在 OpenHA 根目录、xvfb-run 下）：python scripts/rl/check_procworker.py
"""
import hashlib
import os
import time

import numpy as np

from mcvla.rl.grow_env import ProcWorker

ws = [ProcWorker(i) for i in range(2)]
print("ready", [w.call("ready") for w in ws])
t = time.time()
res = [w.call("reset", {"task_name": "kill_entity:sheep", "max_steps": 40, "seed": 777}) for w in ws]
print(f"reset ok in {time.time() - t:.0f}s; info keys", sorted(res[0][1].keys()))
print("same-seed reset frame mean|diff|", float(np.abs(res[0][0].astype(int) - res[1][0].astype(int)).mean()))
for w in ws:
    print("child pid", w.proc.pid, "threads", len(os.listdir(f"/proc/{w.proc.pid}/task")))
noop = {"env_actions": [], "valid": True}
t = time.time()
for _ in range(10):
    o, r, d, info = ws[0].call("step", noop)
print(f"10 steps {time.time() - t:.2f}s, done={d}, won={info['won']}, step_count={info['step_count']}")
try:
    ws[0].call("no_such_method")
except RuntimeError as e:
    print("error propagated:", str(e).splitlines()[0])
for w in ws:
    w.terminate()
time.sleep(3)
print("children alive after terminate:", [w.proc.poll() is None for w in ws])
