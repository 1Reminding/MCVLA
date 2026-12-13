"""Only the dedicated Minecraft subprocess uses a nonzero OpenHA difficulty."""
import os


def install(level):
    from openagents.envs.tasks import task_manager as tm
    if level not in ("hard", "middle"):
        raise ValueError(level)
    official = tm.gen_task_config

    def generate(name, difficulty):
        # Frozen GrowEnvCore.reset imports the function at reset time.
        if difficulty != "zero":
            raise ValueError("Unexpected caller or nested difficulty override")
        config = official(name, difficulty=level)
        if config["callback"]["init_inventory"]["inventory_distraction_level"] != level:
            raise ValueError("Difficulty override did not take effect")
        return config

    tm.gen_task_config = generate


def child(address, slot):
    from mcvla.rl.grow_env import _proc_entry
    install(os.environ["MCVLA_ROBUST_LEVEL"])
    _proc_entry(address, slot)


def worker_class():
    import secrets
    import subprocess
    import sys
    import tempfile
    from multiprocessing.connection import Listener
    from mcvla.rl.grow_env import ProcWorker

    class RobustWorker(ProcWorker):
        # Same socket and recovery interface. A fresh process on every retry
        # re-applies the local adapter before importing any task at reset.
        def _spawn(self):
            d = tempfile.mkdtemp(prefix="rob_env_", dir=os.environ["RAY_TMPDIR"])
            addr = os.path.join(d, "s")
            key = secrets.token_bytes(16)
            with Listener(addr, family="AF_UNIX", authkey=key) as listener:
                listener._listener._socket.settimeout(600)
                self.proc = subprocess.Popen(
                    [sys.executable, "-c", "from scripts.eval.ec_robust_env import child; "
                     f"child({addr!r}, {self.env_id})"],
                    env={**os.environ, "MCVLA_ENV_AUTHKEY": key.hex()},
                    cwd=os.environ["OPENHA_ROOT"], start_new_session=True)
                try:
                    self.conn = listener.accept()
                except BaseException:
                    self._kill()
                    raise
    return RobustWorker
