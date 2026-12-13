"""CPU regression check for multimodal log-prob batches, including partial batches.

Run in the RL environment after applying patch_mtrl.py, with MTRL on PYTHONPATH.
"""
import inspect

import numpy as np
import torch

from verl import DataProto
from verl.workers.actor.dp_actor import DataParallelPPOActor

actor = object.__new__(DataParallelPPOActor)
actor.actor_module = torch.nn.Identity()
actor.ulysses_sequence_parallel_size = 1
compute_log_prob = inspect.unwrap(DataParallelPPOActor.compute_log_prob)

for size in (201, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 200):
    row_ids = torch.arange(size).reshape(-1, 1)
    data = DataProto.from_dict(
        tensors={
            "responses": row_ids,
            "input_ids": row_ids.clone(),
            "attention_mask": torch.ones_like(row_ids),
            "position_ids": torch.zeros_like(row_ids),
        },
        non_tensors={"multi_modal_inputs": np.arange(size, dtype=object)},
        meta_info={"micro_batch_size": 8, "temperature": 1.0, "use_dynamic_bsz": False},
    )
    seen = []

    def forward(micro_batch, temperature, calculate_entropy):
        rows = micro_batch["responses"].flatten().tolist()
        assert rows == micro_batch["multi_modal_inputs"].tolist()
        assert 1 <= len(rows) <= 8
        seen.extend(rows)
        values = micro_batch["responses"].float()
        return torch.zeros_like(values) if calculate_entropy else None, values

    actor._forward_micro_batch = forward
    log_probs, entropy = compute_log_prob(actor, data, calculate_entropy=True)
    assert seen == list(range(size))
    assert torch.equal(log_probs, row_ids.float())
    assert torch.equal(entropy, torch.zeros_like(log_probs))
    print(f"PASS size={size}: tensor/image alignment, order, and batch size")

print("ALL PASSED")
