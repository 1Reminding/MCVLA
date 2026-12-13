"""Fixed memprobe prompt: eight raw actions and observations at t-32, t-8, t-2.

The offline SFT loader and online environment manager share the text and image
construction. The original single-image GROW path remains independent.
"""
from collections import deque
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mcvla.rl.grow_io import GROW_SYSTEM

OFFSETS = (32, 8, 2)
HISTORY_SIZE = (320, 180)


def without_end_tokens(text):
    if not isinstance(text, str):
        raise ValueError('Missing raw action text in history')
    return text.replace('<|im_end|>', '').replace('<|endoftext|>', '')


def history_chat(task_text, actions, *, rollout=False):
    recent = ''.join(without_end_tokens(a) for a in list(actions)[-8:]) if actions else 'none'
    def image_marker():
        return {'type': 'text', 'text': '<image>'} if rollout else {'type': 'image'}
    return [
        {'role': 'system', 'content': GROW_SYSTEM.format(task_text=task_text)},
        {'role': 'user', 'content': [
            {'type': 'text', 'text': 'Your recent actions (oldest first): ' + recent},
            {'type': 'text', 'text': 'Earlier observations (32, 8 and 2 turns ago): '},
            image_marker(), image_marker(), image_marker(),
            {'type': 'text', 'text': 'Your observation: '}, image_marker(),
        ]},
    ]


def small_image(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return image.convert('RGB').resize(HISTORY_SIZE, Image.Resampling.BICUBIC)


@lru_cache(maxsize=256)
def episode_meta(directory):
    return json.loads((Path(directory) / 'meta.json').read_text())


def sft_history(row):
    directory = Path(row['image']).parent
    turn = int(row['turn'])
    meta = episode_meta(str(directory))
    actions = meta['actions'][max(0, turn - 8):turn]
    images = []
    for offset in OFFSETS:
        with Image.open(directory / f't{max(0, turn - offset):03d}.jpg') as img:
            images.append(small_image(img))
    with Image.open(row['image']) as img:
        images.append(img.convert('RGB'))
    return history_chat(row['task_text'], actions), images


class HistoryBuffer:
    """Per-episode bounded cache. Only the current view keeps a full-size image."""
    def __init__(self):
        self.turn = 0
        self.actions = deque(maxlen=8)
        self.frames = {}
        self.first = None

    def advance(self, action):
        self.actions.append(action)
        self.turn += 1

    def view(self, task_text, image):
        if self.turn not in self.frames:
            self.frames[self.turn] = np.asarray(small_image(image))
        if self.first is None:
            self.first = self.frames[self.turn]
        earlier = [self.first if self.turn - lag <= 0 else self.frames[self.turn - lag] for lag in OFFSETS]
        for k in list(self.frames):
            if k < self.turn - max(OFFSETS):
                del self.frames[k]
        return history_chat(task_text, self.actions, rollout=True), earlier + [image]
