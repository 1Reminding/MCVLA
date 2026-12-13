"""Strict memprobe acceptance gates; no changes to experiment settings."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/sft'), str(ROOT / 'scripts/rl')]
AUDIT = ROOT / 'outputs/rl_runs/_launch/memprobe_audit'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(name, report):
    report['disk_free_GiB'] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / (name + '.json')).write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


def episode(directory):
    m = json.loads((directory / 'meta.json').read_text())
    n = len(m['actions'])
    require(n > 0, f'{directory}: no actions')
    require(len(m['turn_ends']) == n + 1, f'{directory}: turn alignment')
    require(m['turn_ends'][0] == 0 and m['turn_ends'][-1] == m['steps'], f'{directory}: step alignment')
    require(len(m['pos']) == n + 1, f'{directory}: pos length')
    require(all(len(p) == 5 and all(math.isfinite(v) for v in p) for p in m['pos']), f'{directory}: invalid pos')
    require(not m['hinted'] and not m['hint'], f'{directory}: privileged hint')
    require(all(isinstance(a, str) and a for a in m['actions']), f'{directory}: missing action text')
    if m['fam'] in ('mine', 'kill'):
        for key in ('seen', 'approach', 'aim'):
            require(len(m[key]) == n + 1, f'{directory}: {key} length')
            require(all(math.isfinite(v) and 0 <= v <= 1 for v in m[key]), f'{directory}: {key} values')
    if m['fam'] == 'kill':
        require(len(m['mobs']) == n + 1, f'{directory}: mobs length')
    from PIL import Image
    for k in range(n + 1):
        with Image.open(directory / f't{k:03d}.jpg') as im:
            require(im.size == (640, 360), f'{directory}: image dimensions')
            im.verify()
    return m


def collection(args):
    tasks = json.loads((ROOT / args.tasks).read_text())
    test = set(json.loads((ROOT / 'configs/clean_test_tasks.json').read_text()))
    pool = set(json.loads((ROOT / 'configs/clean_train_pool_tasks.json').read_text()))
    require(len(tasks) == len(set(tasks)), 'Duplicate collection tasks')
    require(set(tasks) <= pool and not set(tasks) & test, 'Train/test leakage')
    frozen = json.loads((AUDIT / 'preflight.json').read_text())['files']
    for f in ('configs/mem_probe_tasks.json', 'configs/mem_probe_meta.json'):
        require(hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == frozen[f], f'Fixed input changed: {f}')
    expected = {}
    for chunk in range(args.chunks):
        for j, task in enumerate(tasks[chunk::args.chunks]):
            for r in range(args.repeat):
                expected[(task, 80000001 + j * args.repeat + r)] = chunk
    frames = ROOT / args.frames
    dirs = sorted(p for p in frames.iterdir() if p.is_dir())
    require(len(dirs) == len(expected), f'Frame directory count {len(dirs)} != {len(expected)}')
    metas = {}
    for d in dirs:
        m = episode(d)
        key = (m['task'], m['seed'])
        require(key in expected and key not in metas, f'Unexpected/duplicate frame episode: {key}')
        metas[key] = m
    rows = []
    if args.smoke:
        files = [ROOT / 'outputs/rl_runs/eval_r2_grow_s0_mpsmoke/episodes.jsonl']
    else:
        files = [ROOT / f'outputs/rl_runs/eval_r2_grow_s0_memprobe_c{k}/episodes.jsonl' for k in range(args.chunks)]
    for f in files:
        values = [json.loads(s) for s in f.read_text().splitlines()]
        rows.extend(e for e in values if e['split'] == 'val')
    require(len(rows) == len(expected), f'Episode rows {len(rows)} != {len(expected)}')
    require(len({(e['task'], e['seed']) for e in rows}) == len(rows), 'Duplicate episode keys')
    for e in rows:
        key = (e['task'], e['seed'])
        require(key in metas, f'Missing frame episode: {key}')
        m = metas[key]
        require(bool(e['won']) == m['won'] and e['turns'] == len(m['actions']), f'Log/meta mismatch: {key}')
        require(e['steps'] == m['steps'] and not e['hinted'], f'Invalid episode log: {key}')
        require(e['won'] or e['steps'] == 600, f'Incomplete failed episode: {key}')
    cat = json.loads((ROOT / 'configs/atlas_meta.json').read_text())['category']
    counts, wins = Counter(), Counter()
    for e in rows:
        counts[cat[e['task']]] += 1
        wins[cat[e['task']]] += bool(e['won'])
    rate = sum(wins.values()) / len(rows)
    report = save('smoke_acceptance' if args.smoke else 'collection_acceptance', {
        'tasks': len(tasks), 'episodes': len(rows), 'frame_directories': len(dirs),
        'hinted_episodes': 0, 'unique_seeds_per_task': args.repeat, 'success_rate': rate,
        'by_family': {f: {'episodes': n, 'successes': wins[f], 'success_rate': wins[f]/n} for f, n in counts.items()},
        'state_alignment': 'turn_ends/pos/seen/approach/aim include terminal state; length=actions+1',
        'success_rate_in_expected_range': .55 <= rate <= .70,
    })
    if not args.smoke:
        require(report['success_rate_in_expected_range'], 'Collection success outside [0.55, 0.70]; inspect before SFT')


def make_processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(ROOT / 'outputs/rl_runs/c0g/hf/step_150'))


def lengths(args):
    import numpy as np
    from train_rft import messages
    from mcvla.rl.grow_history import history_chat, episode_meta
    from PIL import Image
    processor = make_processor()
    rows = [json.loads(line) for line in (ROOT / args.data).read_text().splitlines()]
    require(rows, 'Empty SFT data')
    keys = [(str(Path(r['image']).parent), r['turn']) for r in rows]
    require(len(set(keys)) == len(keys), 'Duplicate SFT sample keys')
    require(all(not r['hinted'] for r in rows), 'Hinted training data')
    require(max(Counter(r['task'] for r in rows).values()) <= 600, 'Per-task cap exceeds 600')
    grids = {}
    for size in ((640, 360), (320, 180)):
        enc = processor.image_processor([Image.new('RGB', size)], return_tensors='pt')
        grids[size] = int(enc['image_grid_thw'][0].prod()) // processor.image_processor.merge_size**2
    modes = {}
    for history, label, limit in ((False, 'A', 1536), (True, 'B', 2560)):
        lens = []
        for start in range(0, len(rows), 512):
            texts = []
            for r in rows[start:start+512]:
                m = episode_meta(str(Path(r['image']).parent))
                require(m['won'], 'Failure episode in SFT')
                if history:
                    t = r['turn']
                    chat = history_chat(r['task_text'], m['actions'][max(0,t-8):t])
                    sizes = [(320, 180)]*3 + [(640, 360)]
                else:
                    chat, sizes = messages(r['task_text']), [(640, 360)]
                prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                for size in sizes:
                    prompt = prompt.replace('<|image_pad|>', '<|placeholder|>' * grids[size], 1)
                prompt = prompt.replace('<|placeholder|>', '<|image_pad|>')
                texts.append(prompt + r['response'] + '<|im_end|>')
            lens.extend(map(len, processor.tokenizer(texts, add_special_tokens=False)['input_ids']))
        modes[label] = {'samples': len(rows), 'images_per_sample': 4 if history else 1,
                        'max_len_limit': limit, 'max_sequence_length': max(lens),
                        'p99_sequence_length': float(np.quantile(lens, .99)),
                        'over_limit': sum(n > limit for n in lens),
                        'sample_keys_md5': hashlib.md5(json.dumps(keys, separators=(',', ':')).encode()).hexdigest(),
                        'data_md5': hashlib.md5((ROOT / args.data).read_bytes()).hexdigest()}
    save('sft_preflight', {'modes': modes, 'same_sample_keys': modes['A']['sample_keys_md5'] == modes['B']['sample_keys_md5'],
                           'length_method': 'Full tokenizer scan, image token counts from actual Qwen processor grids; verified on real images by prompt check'})
    require(all(m['over_limit'] == 0 for m in modes.values()), 'SFT sample exceeds fixed length; training not started')


def prompts(args):
    import numpy as np
    import random
    import torch
    from PIL import Image
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from train_rft import RFTData
    from mcvla.rl.grow_manager import GrowEnvironmentManager
    from mcvla.rl.grow_history import episode_meta, without_end_tokens
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from mcvla.rl.grow_io import grow_chat
    processor = make_processor()
    import importlib.util
    legacy_path = AUDIT / 'before/scripts/sft/train_rft.py'
    spec = importlib.util.spec_from_file_location('memprobe_legacy_sft', legacy_path)
    legacy_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy_module)
    legacy_data = legacy_module.RFTData(str(ROOT / args.data), processor, 1536)
    config = OmegaConf.create({'env': {'add_generation_prompt': True},
                              'data': {'max_prompt_length': 2560, 'truncation': 'error', 'return_raw_chat': True}})
    collector = TrajectoryCollector(config, processor.tokenizer, processor)
    all_rows = [json.loads(s) for s in (ROOT / args.data).read_text().splitlines()]
    require(len(all_rows) >= 20, 'Need at least 20 samples')
    picked = random.Random(0).sample(range(len(all_rows)), 20)
    # Boundary turns supplement the twenty random samples, including cache wraparound.
    for t in (0, 1, 2, 7, 8, 31, 32, 33, 40):
        i = next((i for i,r in enumerate(all_rows) if r['turn'] == t), None)
        if i is not None and i not in picked: picked.append(i)
    checks = []
    def load_img(d, k):
        with Image.open(d / f't{k:03d}.jpg') as im:
            return np.asarray(im.convert('RGB'))
    for history in (False, True):
        os.environ['MCVLA_HISTORY'] = '1' if history else ''
        data = RFTData(str(ROOT / args.data), processor, 2560 if history else 1536, history=history)
        for idx in picked:
            row = data.rows[idx]; d = Path(row['image']).parent; m = episode_meta(str(d)); t = row['turn']
            class Replay:
                env_num = 1
                def reset_single(self, env_id):
                    self.turn = 0
                    return load_img(d, 0), {'task_description': row['task_text']}
                def step_single(self, env_id, action):
                    self.turn += 1
                    return load_img(d, self.turn), 0., False, {'task_description': row['task_text']}
            manager = GrowEnvironmentManager(Replay(), lambda a: ([{}],[True]), config)
            view, _ = manager.reset_one(0)
            for k in range(t):
                view, *_ = manager.step_one(0, m['actions'][k])
            if not history:
                require(view['text'] == grow_chat(row['task_text']), 'Disabled history changed original chat')
            chat, images = data.prompt_inputs(row)
            prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            enc = processor(text=[prompt], images=images, return_tensors='pt')
            raw = np.empty(1, dtype=object); raw[0] = chat
            batch = SimpleNamespace(non_tensor_batch={'raw_prompt':raw, 'data_source':['memprobe']})
            rollout = collector.preprocess_single_sample(0, batch, {'text':[view['text']], 'image':[view['image']], 'anchor':[view['anchor']]})
            ids = rollout['input_ids'][rollout['attention_mask'].bool()]
            require(torch.equal(ids, enc['input_ids'][0]), f'Token mismatch: history={history} {row["image"]}')
            require(torch.equal(rollout['multi_modal_inputs']['image_grid_thw'], enc['image_grid_thw']), 'Image grid mismatch')
            require(torch.equal(rollout['multi_modal_inputs']['pixel_values'], enc['pixel_values']), 'Image pixel preprocessing mismatch')
            require([im.size for im in rollout['multi_modal_data']['image']] == ([(320,180)]*3+[(640,360)] if history else [(640,360)]), 'Unexpected image sizes')
            item = data[idx]
            if not history:
                legacy_item = legacy_data[idx]
                require(all(torch.equal(item[key], legacy_item[key]) for key in legacy_item), 'A changed from original SFT input/labels')
            expanded = prompt
            for grid in enc['image_grid_thw']:
                count = int(grid.prod()) // processor.image_processor.merge_size**2
                expanded = expanded.replace('<|image_pad|>', '<|placeholder|>' * count, 1)
            expanded = expanded.replace('<|placeholder|>', '<|image_pad|>') + row['response'] + '<|im_end|>'
            require(len(processor.tokenizer.encode(expanded, add_special_tokens=False)) == len(item['input_ids']), 'Full-scan length estimator mismatch')
            require(torch.equal(item['input_ids'][:len(ids)], ids), 'Training labels/prompt boundary mismatch')
            require((item['labels'][:len(ids)] == -100).all().item(), 'Loss applied to input history')
            require((item['labels'][len(ids):] != -100).all().item(), 'Masked action labels')
            reset, _ = manager.reset_one(0)
            if history:
                require(reset['text'][1]['content'][0]['text'].endswith('none'), 'History survived reset')
                require(len(reset['image']) == 4 and all(np.array_equal(x,reset['image'][0]) for x in reset['image'][:3]), 'Initial frame fallback failed')
            checks.append({'mode':'B' if history else 'A', 'sample':str(row['image']), 'turn':t,
                           'prompt_tokens':len(ids), 'full_tokens':len(item['input_ids']), 'equal':True})
    save('prompt_consistency', {'data':str(ROOT / args.data), 'data_sha256':hashlib.sha256((ROOT / args.data).read_bytes()).hexdigest(), 'random_samples_per_mode':20, 'checks':checks, 'token_ids_equal':True,
                               'pixels_equal':True, 'reset_clears_history':True, 'disabled_chat_unchanged':True, 'original_sft_A_tensors_equal':True})


def evaluation(args):
    from analyze_clean import model
    meta = json.loads((ROOT / 'configs/atlas_meta.json').read_text())
    test = set(json.loads((ROOT / 'configs/clean_test_tasks.json').read_text()))
    trained = set(json.loads((ROOT / 'configs/clean_eval_trained_tasks.json').read_text()))
    for name in args.name:
        raw_count = 0
        for tag, f, chunks, base in [('atlas','atlas_tasks.json',15,50000017),('r4probe2','r4_probe_tasks.json',8,40000003),('etr','clean_eval_trained_nosmelt.json',15,60000011)]:
            tasks = json.loads((ROOT/'configs'/f).read_text())
            for c in range(chunks):
                file = ROOT/f'outputs/rl_runs/eval_r2_grow_s0_{tag}_{name}_c{c}/episodes.jsonl'
                es = [json.loads(s) for s in file.read_text().splitlines()]
                es = [e for e in es if e['split']=='val']
                expected = [(task,base+j*8+k) for j,task in enumerate(tasks[c::chunks]) for k in range(8)]
                require(Counter((e['task'],e['seed']) for e in es)==Counter(expected), f'Eval coverage mismatch {file}')
                require(not any(e['hinted'] for e in es), f'Hinted eval {file}')
                require(all(e['won'] or e['steps']==600 for e in es), f'Incomplete eval {file}')
                raw_count += len(es)
        require(raw_count == 2392, f'{name}: expected 2392 raw eval episodes, got {raw_count}')
        parsed = model(name,meta['category'],test,trained)
        require(len(parsed['unseen'])==137*8 and len(parsed['trained'])==138*8, f'{name}: invalid analysis coverage')
        for ref in args.ref:
            other=model(ref,meta['category'],test,trained)
            for split in parsed:
                require(set(parsed[split])==set(other[split]), f'{name}/{ref}: unpaired {split}')
                require(all(parsed[split][k][:2]==other[split][k][:2] for k in parsed[split]), 'Paired task mismatch')
        save('eval_'+name+'_acceptance', {'name':name,'raw_episodes':raw_count,'unseen_episodes':1096,'trained_episodes':1104,'paired_with':args.ref})


def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('collection'); p.add_argument('--frames',default='outputs/rl_runs/memprobe_frames'); p.add_argument('--tasks',default='configs/mem_probe_tasks.json'); p.add_argument('--chunks',type=int,default=64); p.add_argument('--repeat',type=int,default=8); p.add_argument('--smoke',action='store_true'); p.set_defaults(fn=collection)
    for command,fn in [('lengths',lengths),('prompts',prompts)]:
        p=sub.add_parser(command); p.add_argument('--data',default='outputs/sft/memprobe_data.jsonl'); p.set_defaults(fn=fn)
    p=sub.add_parser('evaluation'); p.add_argument('--name',nargs='+',required=True); p.add_argument('--ref',nargs='*',default=['c0g']); p.set_defaults(fn=evaluation)
    args=ap.parse_args(); args.fn(args)


if __name__=='__main__':
    main()
