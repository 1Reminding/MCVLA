"""GROW 的输入输出格式，与官方评测代码（GROW/jarvisvla/evaluate/agent_wrapper.py）保持完全一致。

- 提示词：system 消息写任务；user 消息是 "Your observation: " + 一张 640x360 画面；不带历史（history_num=0）。
- 输出：4 个动作 token 段，每段 <|reserved_special_token_178|>...<|reserved_special_token_179|>，解码为 4 个环境步。
"""
from __future__ import annotations

import os

import numpy as np

GROW_SYSTEM = """You are an experienced Minecraft player. Based on the current game screen, plan the next 200ms of actions, composed of 4 steps, each spaced 50ms apart. Each action begins at its execution time and lasts for 50ms until the next step starts.

# Output Format
<|reserved_special_token_178|>...<|reserved_special_token_179|><|reserved_special_token_178|>...<|reserved_special_token_179|><|reserved_special_token_178|>...<|reserved_special_token_179|><|reserved_special_token_178|>...<|reserved_special_token_179|>

# Instructions
1. The output consists of exactly 4 action steps. Each step is marked by a start token <|reserved_special_token_178|> and an end token <|reserved_special_token_179|>, with the specific action command placed between them.
2. Output ONLY the plain string in the exact format above. Do not add line breaks, quotes, or any additional text. Your current task is: {task_text}"""

ACTION_CHUNK_LEN = 4


def grow_chat(task_text: str) -> list[dict]:
    """MTRL 的 preprocess 用 "<image>" 占位，再替换成视觉 token；渲染结果与 GROW 评测的
    [{"type":"text","text":"Your observation: "},{"type":"image"}] 一致。"""
    return [
        {"role": "system", "content": GROW_SYSTEM.format(task_text=task_text)},
        {"role": "user", "content": [{"type": "text", "text": "Your observation: "},
                                     {"type": "text", "text": "<image>"}]},
    ]


class GrowActionDecoder:
    """模型输出文本 → 最多 4 个 MineStudio 环境动作（dict）。每个进程懒加载一次。"""

    def __init__(self, tokenizer_path: str):
        from transformers import AutoTokenizer

        from jarvisvla.inference import action_mapping
        from openagents.agents.base_agent import MineCraftAgent

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.action_tokenizer = action_mapping.OneActionTokenizer(tokenizer_type="qwen2_vl")
        self.mapper, self.transformer = MineCraftAgent.init_action_mapper_and_transformer()
        self._to_env = MineCraftAgent.agent_action_to_env_action

    def __call__(self, text: str) -> tuple[list[dict], bool]:
        """返回 (环境动作列表, 是否有效)。解析不出任何动作时返回 ([], False)，由环境执行一步空动作。"""
        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            agent_actions = self.action_tokenizer.decode(ids)[:ACTION_CHUNK_LEN]
        except Exception:  # noqa: BLE001
            return [], False
        env_actions = []
        for a in agent_actions:
            try:
                e = self._to_env(action=a, action_mapper=self.mapper, action_transformer=self.transformer)
                if e is not None:
                    env_actions.append(e)
            except Exception:  # noqa: BLE001
                continue
        return env_actions, len(env_actions) > 0


_DECODER = None


def get_decoder() -> GrowActionDecoder:
    global _DECODER
    if _DECODER is None:
        _DECODER = GrowActionDecoder(os.environ.get("GROW_TOKENIZER", os.environ["GROW_MODEL"]))
    return _DECODER


def attack_pressed(env_action: dict) -> bool:
    return bool(np.asarray(env_action.get("attack", 0)).any())
