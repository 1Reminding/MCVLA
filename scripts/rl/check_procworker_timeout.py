"""ProcWorker 超时恢复测试：reset 给 5 秒必然超时 → 应杀掉旧进程组并重建；随后新进程可用、正常 reset 成功、没有串话。
用法（.venv-rl，在 OpenHA 根目录、xvfb-run 下）：python scripts/rl/check_procworker_timeout.py
"""
import os
import time

from mcvla.rl.grow_env import ProcWorker

w = ProcWorker(0)
old_pid = w.proc.pid
kw = {"task_name": "kill_entity:sheep", "max_steps": 40, "seed": 5}
try:
    w.call("reset", kw, timeout=5)
    print("UNEXPECTED: no timeout")
except TimeoutError as e:
    print("timeout raised:", e)
time.sleep(2)
print("old child alive:", os.path.exists(f"/proc/{old_pid}") and open(f"/proc/{old_pid}/stat").read().split()[2] != "Z")
print("new child pid differs:", w.proc.pid != old_pid, "respawns:", w.respawns)
print("ready on new child:", w.call("ready", timeout=60))
t = time.time()
obs, info = w.call("reset", kw, timeout=900)
print(f"normal reset ok in {time.time() - t:.0f}s, task={info['task_name']}, step_count={info['step_count']}")
o, r, d, info = w.call("step", {"env_actions": [], "valid": True}, timeout=60)
print("step ok, step_count:", info["step_count"])
w.terminate()
time.sleep(2)
print("child alive after terminate:", w.proc.poll() is None)
