"""状态-动作蒸馏微调（Qwen2-VL / GROW 提示词格式）。

输入：build_rft_data.py 写出的 jsonl（image, task_text, response, weight）。
提示词与 RL / 评测完全一致：system = GROW_SYSTEM(task_text)，user = "Your observation: " + 一张画面，
add_generation_prompt=True；目标 = 动作文本 + <|im_end|>，只在目标 token 上计算损失。
视觉编码器冻结（GROW 的 RL 阶段也只训练语言模型）。损失 = 各样本目标 token 的平均交叉熵，再按样本权重加权平均。
保存为 HF 格式（含处理器 / 分词器 / 对话模板），可直接用 GROW_MODEL_OVERRIDE 交给 RL / 评测流水线。

用法：deepspeed --num_gpus 8 scripts/sft/train_rft.py --data x.jsonl --model $GROW_MODEL --out outputs/sft/rft1 [--lr 3e-6]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, Trainer, TrainingArguments

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mcvla.rl.grow_io import GROW_SYSTEM  # noqa: E402
from mcvla.rl.grow_history import sft_history  # noqa: E402


def messages(task_text: str):
    return [{"role": "system", "content": GROW_SYSTEM.format(task_text=task_text)},
            {"role": "user", "content": [{"type": "text", "text": "Your observation: "}, {"type": "image"}]}]


class RFTData(Dataset):
    def __init__(self, path, processor, max_len, history=False):
        self.rows = [json.loads(line) for line in open(path)]
        self.p = processor
        self.max_len = max_len
        self.history = history

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        chat, images = self.prompt_inputs(r)
        prompt = self.p.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        full = prompt + r["response"] + "<|im_end|>"
        enc = self.p(text=[full], images=images, return_tensors="pt")
        prompt_ids = self.p(text=[prompt], images=images, return_tensors="pt")["input_ids"][0]
        n_prompt = len(prompt_ids)
        ids = enc["input_ids"][0]
        if not torch.equal(ids[:n_prompt], prompt_ids):
            raise ValueError(f"Prompt/action token boundary changed: {r['image']}")
        if ids.shape[0] > self.max_len:
            raise ValueError(f"Refusing truncation: {r['image']} has {ids.shape[0]} tokens > {self.max_len}")
        labels = ids.clone()
        labels[:n_prompt] = -100
        if not (labels != -100).any():
            raise ValueError(f"No supervised action tokens: {r['image']}")
        return {"input_ids": ids, "attention_mask": enc["attention_mask"][0], "labels": labels,
                "pixel_values": enc["pixel_values"], "image_grid_thw": enc["image_grid_thw"],
                "weight": torch.tensor(float(r.get("weight", 1.0)))}

    def prompt_inputs(self, row):
        if self.history:
            return sft_history(row)
        with Image.open(row["image"]) as img:
            return messages(row["task_text"]), [img.convert("RGB")]



class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(b["input_ids"].shape[0] for b in batch)

        def pad(x, v):
            return torch.cat([x, torch.full((n - x.shape[0],), v, dtype=x.dtype)])
        return {"input_ids": torch.stack([pad(b["input_ids"], self.pad_id) for b in batch]),
                "attention_mask": torch.stack([pad(b["attention_mask"], 0) for b in batch]),
                "labels": torch.stack([pad(b["labels"], -100) for b in batch]),
                "pixel_values": torch.cat([b["pixel_values"] for b in batch]),
                "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch]),
                "weight": torch.stack([b["weight"] for b in batch])}


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        w = inputs.pop("weight")
        labels = inputs.pop("labels")
        out = model(**inputs)
        logits = out.logits[:, :-1].float()
        tgt = labels[:, 1:]
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                               ignore_index=-100, reduction="none").view(tgt.shape)
        mask = (tgt != -100).float()
        per = (ce * mask).sum(1) / mask.sum(1).clamp(min=1)
        loss = (per * w).sum() / w.sum().clamp(min=1e-6)
        return (loss, out) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--per-device-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-steps", type=int, default=0)
    ap.add_argument("--local_rank", type=int, default=-1)
    ap.add_argument("--preflight-only", action="store_true", help="Validate all lengths without loading model weights")
    ap.add_argument("--preflight-report", help="Defaults to <out>/sft_preflight.json")
    a = ap.parse_args()

    processor = AutoProcessor.from_pretrained(a.model)
    data = RFTData(a.data, processor, a.max_len, history=a.history)
    from rft_preflight import scan

    rank = int(os.environ.get("RANK", "0"))
    preflight_path = a.preflight_report or str(Path(a.out) / "sft_preflight.json")
    preflight = scan(data, a.data, a.model, preflight_path, rank=rank)
    if rank == 0:
        print("[SFT preflight] " + json.dumps(preflight, ensure_ascii=False), flush=True)
    if a.preflight_only:
        return
    model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16,
                                                            attn_implementation="flash_attention_2")
    for n, p in model.named_parameters():
        if n.startswith("visual.") or ".visual." in n:
            p.requires_grad_(False)
    model.config.use_cache = False
    ds_cfg = {"bf16": {"enabled": True}, "zero_optimization": {"stage": 2, "overlap_comm": True, "contiguous_gradients": True},
              "gradient_clipping": 1.0, "train_micro_batch_size_per_gpu": "auto", "gradient_accumulation_steps": "auto",
              "train_batch_size": "auto"}
    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.per_device_bs,
                             gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, num_train_epochs=a.epochs,
                             max_steps=a.max_steps, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0,
                             bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                             logging_steps=10, save_strategy="steps" if a.save_steps else "no", save_steps=a.save_steps or 500,
                             report_to=[], remove_unused_columns=False, dataloader_num_workers=4, deepspeed=ds_cfg,
                             seed=a.seed)
    tr = WeightedTrainer(model=model, args=args, train_dataset=data, data_collator=Collator(processor.tokenizer.pad_token_id))
    train_started = time.monotonic()
    train_result = tr.train()
    tr.save_model(a.out)
    if tr.is_world_process_zero():
        processor.save_pretrained(a.out)
        # 把基座目录里其余的非权重文件（对话模板、生成配置、新增 token 等）补齐，保证 vLLM / verl 能直接加载
        for f in os.listdir(a.model):
            src, dst = os.path.join(a.model, f), os.path.join(a.out, f)
            if not f.endswith(".safetensors") and f != "model.safetensors.index.json" and not os.path.exists(dst) and os.path.isfile(src):
                shutil.copy(src, dst)
        json.dump(vars(a), open(os.path.join(a.out, "rft_args.json"), "w"), indent=1)
        report = {"samples": len(data), "tasks": preflight["tasks"],
                  "success_episodes": preflight["success_episodes"],
                  "max_sequence_length": preflight["max_sequence_length"], "truncated_samples": 0,
                  "effective_batch_size": a.per_device_bs * a.grad_accum * tr.args.world_size,
                  "gpu_count": tr.args.world_size, "train_wall_seconds": train_result.metrics.get("train_runtime"),
                  "train_gpu_hours": train_result.metrics.get("train_runtime", 0) * tr.args.world_size / 3600,
                  "train_and_save_seconds": time.monotonic()-train_started,
                  "metrics": train_result.metrics, "preflight_report": preflight_path}
        json.dump(report, open(os.path.join(a.out, "sft_report.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
