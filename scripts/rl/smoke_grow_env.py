"""冒烟测试（不依赖 verl）：
1) 我们的 grow_chat 渲染出的提示词与 GROW 官方评测 _build_llm_input 完全一致；
2) GrowMultiProcessEnv + vLLM（GROW 权重）跑几局短 episode，检查动作解码、成功判定、Φ 摘要。

用法（远端）：source scripts/env.sh; CUDA_VISIBLE_DEVICES=0 .venv-rl/bin/python scripts/rl/smoke_grow_env.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), os.environ["GROW_ROOT"], os.environ["OPENHA_ROOT"]]
MODEL = os.environ.setdefault("GROW_MODEL", str(ROOT / "assets/models/GROW-b7d0a0b886b8"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor, AutoTokenizer  # noqa: E402


def check_prompt():
    from jarvisvla.evaluate.agent_wrapper import VLLM_AGENT
    from mcvla.rl.grow_io import grow_chat

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    img = Image.fromarray(np.zeros((360, 640, 3), dtype=np.uint8))
    ref = tok.apply_chat_template(VLLM_AGENT._build_messages(None, "mine block oak log", img),
                                  tokenize=False, add_generation_prompt=True)
    ours = tok.apply_chat_template(grow_chat("mine block oak log"), tokenize=False, add_generation_prompt=True)
    ours = ours.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
    print("PROMPT_MATCH", ref == ours)
    if ref != ours:
        print("REF:", repr(ref[-300:]))
        print("OURS:", repr(ours[-300:]))
    return tok


def run_envs(tok, tasks, group_n=2, max_steps=120):
    import ray
    from vllm import LLM, SamplingParams

    from mcvla.rl.grow_env import GrowMultiProcessEnv, grow_projection
    from mcvla.rl.grow_io import grow_chat

    ray.init(num_cpus=16, include_dashboard=False)
    envs = GrowMultiProcessEnv(len(tasks), group_n, tasks, max_steps)
    llm = LLM(model=MODEL, gpu_memory_utilization=0.5, max_model_len=8192, limit_mm_per_prompt={"image": 1})
    sp = SamplingParams(temperature=1.0, top_p=0.99, max_tokens=256, skip_special_tokens=False)
    n = envs.num_processes
    t0 = time.time()
    obs, infos = envs.reset()
    print("reset done in", round(time.time() - t0, 1), "s")
    done = [False] * n
    turns = [0] * n
    final = [None] * n
    while not all(done):
        ids = [i for i in range(n) if not done[i]]
        prompts = []
        for i in ids:
            p = tok.apply_chat_template(grow_chat(infos[i]["task_description"]), tokenize=False, add_generation_prompt=True)
            p = p.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
            prompts.append({"prompt": p, "multi_modal_data": {"image": Image.fromarray(obs[i])}})
        outs = llm.generate(prompts, sp)
        texts = [o.outputs[0].text for o in outs]
        acts, valids = grow_projection(texts)
        for i, a, v in zip(ids, acts, valids):
            o, r, d, inf = envs.step_single(i, a)
            obs[i], infos[i], turns[i] = o, inf, turns[i] + 1
            if turns[i] == 1:
                print(f"env {i} first output valid={v} n_actions={len(a['env_actions'])} text={texts[ids.index(i)][:120]!r}")
            if d:
                done[i], final[i] = True, inf
    for i in range(n):
        f = final[i]
        phi = f.get("phi_traj")
        print(f"env {i} task={f['task_name']} won={f['won']} steps={f['step_count']} turns={turns[i]} phi_ok={f.get('phi_ok')} "
              f"len(phi)={len(phi) if phi else None} phi_first/last={(round(phi[0],3), round(phi[-1],3)) if phi else None} "
              f"phases={sorted(set(f.get('phase_traj') or []))[:8]} err={f.get('phi_error')}")
    print("total time", round(time.time() - t0, 1), "s")
    envs.close()


if __name__ == "__main__":
    tok = check_prompt()
    run_envs(tok, ["mine_block:oak_log", "craft_item:crafting_table", "kill_entity:sheep", "craft_item:cooked_cod"])
