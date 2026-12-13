"""探测 MineStudio 在 OpenHA 原子任务中每一步能给出的特权状态（info）。

复用 GROW 官方评测的 RolloutSession 和 VLLM_AGENT（单进程，不用 Ray），
额外打开 voxels / mobs 查询，逐步记录 info（不含画面），并按间隔保存画面。

用法（远端，先 source scripts/env.sh）：
  xvfb-run -a python scripts/probe/probe_info.py --tasks "mine_block:oak_log" --out outputs/probe_info
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GROW_ROOT = os.environ["GROW_ROOT"]
OPENHA_ROOT = os.environ["OPENHA_ROOT"]
sys.path[:0] = [GROW_ROOT, OPENHA_ROOT]

STAT_KEYS = ["use_item", "pickup", "break_item", "craft_item", "mine_block", "damage_dealt", "kill_entity"]


def to_jsonable(x, max_list=4000):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v, max_list) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if len(x) > max_list:
            return {"__truncated_len__": len(x), "head": [to_jsonable(v, max_list) for v in x[:20]]}
        return [to_jsonable(v, max_list) for v in x]
    if isinstance(x, np.ndarray):
        if x.size > max_list:
            return {"__ndarray__": list(x.shape), "dtype": str(x.dtype)}
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)[:500]


def schema(x, depth=0):
    """info 的结构摘要：键、类型、形状、示例。"""
    if isinstance(x, dict):
        if depth >= 2:
            return {"type": "dict", "n_keys": len(x), "keys_head": list(map(str, x))[:30]}
        return {"type": "dict", "n_keys": len(x), "fields": {str(k): schema(v, depth + 1) for k, v in x.items()}}
    if isinstance(x, np.ndarray):
        return {"type": "ndarray", "shape": list(x.shape), "dtype": str(x.dtype)}
    if isinstance(x, (list, tuple)):
        return {"type": type(x).__name__, "len": len(x), "head": to_jsonable(x[:3])}
    return {"type": type(x).__name__, "value": to_jsonable(x)}


def nonzero_stats(info):
    out = {}
    for k in STAT_KEYS:
        v = info.get(k)
        if isinstance(v, dict):
            nz = {kk: to_jsonable(vv) for kk, vv in v.items() if np.any(np.asarray(vv) != 0)}
            if nz:
                out[k] = nz
    return out


def install_probe_callback(mobs_box, voxel_box):
    """给 OpenHA 的 env_init 打补丁：在 MinecraftSim 回调里追加 voxels / mobs 查询。"""
    import openagents.envs.env as oenv
    from minestudio.simulator.callbacks.callback import MinecraftCallback

    class QueryCallback(MinecraftCallback):
        def before_step(self, sim, action):
            action["voxels"] = voxel_box
            action["mobs"] = mobs_box
            return action

    orig_sim = oenv.MinecraftSim

    def patched_sim(*args, **kwargs):
        kwargs["callbacks"] = list(kwargs.get("callbacks", [])) + [QueryCallback()]
        return orig_sim(*args, **kwargs)

    oenv.MinecraftSim = patched_sim


def patch_vllm(gpu_mem, max_len):
    import vllm

    orig = vllm.LLM

    def llm(*args, **kwargs):
        kwargs["gpu_memory_utilization"] = gpu_mem
        kwargs["max_model_len"] = max_len
        return orig(*args, **kwargs)

    vllm.LLM = llm
    import jarvisvla.evaluate.agent_wrapper as aw
    aw.LLM = llm


def run_task(task_name, args, bridge, mapper, transformer, out_root):
    from jarvisvla.evaluate.openha_eval import RolloutSession

    from PIL import Image

    out = out_root / task_name.replace(":", "_")
    (out / "frames").mkdir(parents=True, exist_ok=True)
    sess = RolloutSession(args, task_name)
    t0 = time.time()
    sess.start()
    t_start = time.time() - t0
    json.dump(to_jsonable(sess.task_config), open(out / "task_config.json", "w"), indent=1)
    json.dump(schema(sess.info), open(out / "info_schema_step0.json", "w"), indent=1)

    log = open(out / "steps.jsonl", "w")
    prev_gui = None
    n_model_calls, t_model = 0, 0.0
    t_loop = time.time()
    step = 0
    while not sess.done:
        if sess.needs_model_action():
            tm = time.time()
            chunks, raws = bridge.get_actions_batch([sess.info], [sess.current_instruction()])
            t_model += time.time() - tm
            n_model_calls += 1
            sess.set_pending_actions(chunks[0], raws[0])
            raw = raws[0]
        else:
            raw = None
        agent_action = sess.pending_actions[0] if sess.pending_actions else "no_action"
        sess.step(mapper, transformer, action_mode="agent")
        step += 1
        info = sess.info
        gui = bool(info.get("isGuiOpen", info.get("is_gui_open", False)))
        rec = {
            "step": step,
            "agent_action": to_jsonable(agent_action),
            "raw_response": raw,
            "isGuiOpen": gui,
            "health": to_jsonable(info.get("health")),
            "food_level": to_jsonable(info.get("food_level")),
            "player_pos": to_jsonable(info.get("player_pos")),
            "inventory": to_jsonable(info.get("inventory")),
            "equipped_items": to_jsonable(info.get("equipped_items")),
            "stats_nonzero": nonzero_stats(info),
            "mobs": to_jsonable(info.get("mobs")),
            "location_stats": to_jsonable(info.get("location_stats")),
            "other_keys": sorted(k for k in info if k not in {"pov"}),
        }
        if step % args.voxel_every == 0 or step == 1:
            rec["voxels"] = to_jsonable(info.get("voxels"), max_list=100000)
        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if step % args.frame_every == 0 or gui != prev_gui or (gui and (args.gui_every_step or step % 5 == 0)):
            pov = info.get("pov")
            if isinstance(pov, np.ndarray):
                Image.fromarray(pov).save(out / "frames" / f"{step:04d}.jpg", quality=85)
        prev_gui = gui
    log.close()
    summary = {
        "task": task_name,
        "success": sess.success_state,
        "steps": step,
        "env_start_sec": round(t_start, 1),
        "loop_sec": round(time.time() - t_loop, 1),
        "model_calls": n_model_calls,
        "model_sec": round(t_model, 1),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    sess.close_env()
    print("[probe]", json.dumps(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True, help="逗号分隔，支持通配符；每个模式取第一个匹配任务")
    p.add_argument("--out", default="outputs/probe_info")
    p.add_argument("--checkpoint", default=os.path.join(os.environ["MCVLA_ROOT"], "assets/models/GROW-b7d0a0b886b8"))
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--gpu-mem", type=float, default=0.3)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--frame-every", type=int, default=10)
    p.add_argument("--voxel-every", type=int, default=1)
    p.add_argument("--voxel-box", default="-6,6,-3,3,-6,6")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--gui-every-step", action="store_true")
    a = p.parse_args()

    from jarvisvla.evaluate.openha_eval import build_parser, create_runtime_components, ensure_openha_importable, expand_task_patterns

    ensure_openha_importable(OPENHA_ROOT)
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    args = build_parser().parse_args([
        "--openha-root", OPENHA_ROOT, "--checkpoints", a.checkpoint,
        "--record_path", str(out_root / "_records"), "--max_steps_num", str(a.max_steps),
        "--temperature", "1", "--history_num", "0", "--action-chunk-len", "4",
        "--use-keyboard", "--no-record-video",
    ])
    args.voxel_every, args.frame_every, args.gui_every_step = a.voxel_every, a.frame_every, a.gui_every_step

    install_probe_callback(mobs_box=[-16, 16, -8, 8, -16, 16], voxel_box=[int(v) for v in a.voxel_box.split(",")])
    patch_vllm(a.gpu_mem, a.max_model_len)

    from openagents.envs.tasks.task_manager import get_available_tasks

    all_tasks = get_available_tasks()
    json.dump(all_tasks, open(out_root / "all_tasks.json", "w"), indent=0)
    chosen = []
    for pat in a.tasks.split(","):
        m = expand_task_patterns(pat.strip(), all_tasks)
        if not m:
            print(f"[probe] no task matches {pat}", flush=True)
            continue
        chosen.append(m[0])
    print("[probe] tasks:", chosen, flush=True)

    bridge, mapper, transformer = create_runtime_components(args)
    results = []
    for t in chosen:
      for rep in range(a.repeat):
        try:
            results.append(run_task(t, args, bridge, mapper, transformer, out_root / f"rep{rep}"))
        except Exception as e:  # 单个任务失败不影响其他任务
            import traceback
            traceback.print_exc()
            results.append({"task": t, "error": repr(e)})
    json.dump(results, open(out_root / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
