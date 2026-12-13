"""自检：循环内特权提示的提示词替换（patch_mtrl.py 的 _mcvla_swap_prompt）。CPU 即可，不需要 GPU / 环境。

1. 镜像检查：用"带提示的提示词"本身去替换，结果必须与生成时的张量逐元素相同（说明重建方式与 rollout 完全一致）。
2. 替换检查：换成不带提示的提示词后，形状不变；解码出的提示词不含提示、含任务；回复 token 不变；
   回复段的位置编码从新提示词的最后一个位置接着往后数；hint_* 保存的是原来带提示的张量。
3. 不带提示的局：张量不变，hint_* 是原张量的拷贝。
用法（MTRL 已打补丁）：PYTHONPATH=<MTRL>:<MCVLA>/src python scripts/rl/check_prompt_swap.py <GROW 模型目录>
"""
import sys

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from mcvla.rl.grow_io import grow_chat
from mcvla.rl.hints import task_hint
from verl import DataProto
from verl.utils.torch_functional import get_response_mask

model = sys.argv[1]
tok = AutoTokenizer.from_pretrained(model)
proc = AutoProcessor.from_pretrained(model)
cfg = OmegaConf.create({"data": {"max_prompt_length": 1536, "truncation": "error", "return_raw_chat": True},
                        "env": {"add_generation_prompt": True}})
col = TrajectoryCollector(cfg, tok, proc)
N = 4
gen_batch = DataProto.from_single_dict({"input_ids": torch.zeros(N, 4, dtype=torch.long)},
                                       meta_info={})
gen_batch.non_tensor_batch = {"raw_prompt": np.array([[{"role": "user", "content": "x"}]] * N, dtype=object),
                              "data_source": np.array(["mc"] * N, dtype=object)}
task = "craft_item:iron_pickaxe"
plain = task.replace(":", " ").replace("_", " ")
hint = task_hint(task)
assert hint, "expected a hint for a craft task"
img = (np.random.RandomState(0).rand(360, 640, 3) * 255).astype(np.uint8)
ob_h = {"text": grow_chat(f"{plain}. {hint}"), "image": [img], "anchor": "a", "plain_text": grow_chat(plain)}
env_id = 2


def fake_out(ob):
    """按 vllm_rollout_spmd.generate_sequences 的方式拼出一步的推理输出。"""
    b = col.preprocess_batch(gen_batch=DataProto(batch=gen_batch.batch[[env_id]], non_tensor_batch={
        k: v[[env_id]] for k, v in gen_batch.non_tensor_batch.items()}, meta_info={}),
        obs={"text": [ob["text"]], "image": [ob["image"]], "anchor": [ob["anchor"]]})
    idx, am, pos = b.batch["input_ids"], b.batch["attention_mask"], b.batch["position_ids"]
    R = 64
    resp = torch.full((1, R), tok.pad_token_id, dtype=idx.dtype)
    real = tok.encode("<|reserved_special_token_178|>a<|reserved_special_token_179|>", add_special_tokens=False)
    resp[0, :len(real)] = torch.tensor(real)
    resp[0, len(real)] = tok.convert_tokens_to_ids("<|im_end|>")
    d = torch.arange(1, R + 1).unsqueeze(0)
    if pos.dim() == 3:
        d = d.view(1, 1, -1).expand(1, pos.size(1), -1)
    rm = get_response_mask(response_id=resp, eos_token=tok.convert_tokens_to_ids("<|im_end|>"), dtype=am.dtype)
    from tensordict import TensorDict
    td = TensorDict({"prompts": idx, "responses": resp, "input_ids": torch.cat([idx, resp], -1),
                     "rollout_log_probs": torch.zeros(1, R), "attention_mask": torch.cat([am, rm], -1),
                     "position_ids": torch.cat([pos, pos[..., -1:] + d], -1)}, batch_size=1)
    return DataProto(batch=td, non_tensor_batch=dict(b.non_tensor_batch), meta_info={})


# 1. 镜像
o = fake_out(ob_h)
ref = {k: o.batch[k].clone() for k in ("input_ids", "attention_mask", "position_ids", "prompts")}
o2, h = col._mcvla_swap_prompt(o, env_id, {**ob_h, "plain_text": ob_h["text"]}, gen_batch)
assert h
for k, v in ref.items():
    assert torch.equal(o2.batch[k], v), f"mirror mismatch on {k}"
print("1. mirror OK: rebuilding the hinted prompt reproduces the rollout tensors exactly")

# 2. 替换
o = fake_out(ob_h)
ref = {k: o.batch[k].clone() for k in ("input_ids", "attention_mask", "position_ids", "prompts", "responses")}
o3, h = col._mcvla_swap_prompt(o, env_id, ob_h, gen_batch)
assert h
for k in ("input_ids", "attention_mask", "position_ids", "prompts"):
    assert o3.batch[k].shape == ref[k].shape, k
    assert torch.equal(o3.batch["hint_" + k], ref[k]) if k != "prompts" else True
assert torch.equal(o3.batch["responses"], ref["responses"])
P = o3.batch["prompts"].size(1)
assert torch.equal(o3.batch["input_ids"][:, P:], ref["responses"])
txt_new = tok.decode(o3.batch["prompts"][0][o3.batch["attention_mask"][0, :P].bool()])
txt_old = tok.decode(ref["prompts"][0][ref["attention_mask"][0, :P].bool()])
assert hint not in txt_new and hint in txt_old and plain in txt_new, "hint must be gone, task must stay"
pp = o3.batch["position_ids"]
last_prompt = pp[..., P - 1]
assert torch.equal(pp[..., P], last_prompt + 1), "response positions must continue from the new prompt"
n_old = int(ref["attention_mask"][0, :P].sum()); n_new = int(o3.batch["attention_mask"][0, :P].sum())
print(f"2. swap OK: prompt tokens {n_old} -> {n_new} (hint removed), response and shapes unchanged, positions continue")

# 3. 不带提示的局
o = fake_out({**ob_h, "text": ob_h["plain_text"]})
ref = {k: o.batch[k].clone() for k in ("input_ids", "attention_mask", "position_ids")}
o4, h = col._mcvla_swap_prompt(o, env_id, {"text": ob_h["plain_text"], "image": [img], "anchor": "a"}, gen_batch)
assert not h
for k, v in ref.items():
    assert torch.equal(o4.batch[k], v) and torch.equal(o4.batch["hint_" + k], v)
print("3. plain episode OK: tensors unchanged, hint_* are copies")
print("ALL OK")
