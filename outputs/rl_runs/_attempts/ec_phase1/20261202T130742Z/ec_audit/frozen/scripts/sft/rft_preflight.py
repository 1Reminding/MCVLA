"""Full token-length scan and sampled real-processor validation for immutable RFT data."""
import hashlib
import json
from pathlib import Path
import random
import time

from PIL import Image


def processor_fingerprint(model_directory):
    h = hashlib.sha256()
    for name in ('config.json', 'preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'chat_template.json', 'chat_template.jinja', 'added_tokens.json'):
        path = Path(model_directory) / name
        if path.exists():
            h.update(name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def signature(data, data_path, model_directory):
    return dict(data_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                processor_sha256=processor_fingerprint(model_directory),
                max_len_limit=data.max_len, history=data.history,
                audit_version=1)


def _write(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def scan(data, data_path, model_directory, report_path, rank=0):
    """Rank zero scans before model load; other ranks consume the same signed report.

    EC episode dumps are immutable after their meta.json commit marker. A matching
    report is reusable across a CPU preflight and distributed SFT on those inputs.
    """
    sig = signature(data, data_path, model_directory)
    report_path = Path(report_path)
    def cached():
        if not report_path.exists():
            return None
        report = json.loads(report_path.read_text())
        return report if all(report.get(k) == v for k, v in sig.items()) else None
    report = cached()
    if report:
        if report.get('error'):
            raise ValueError(report['error'])
        if report.get('accepted'):
            return report
    if rank != 0:
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            report = cached()
            if report:
                if report.get('error'):
                    raise ValueError(report['error'])
                if report.get('accepted'):
                    return report
            time.sleep(1)
        raise TimeoutError('Rank-zero SFT preflight did not complete within one hour')
    started = time.monotonic()
    try:
        report = _scan(data)
        report.update(sig, accepted=True, truncated_samples=0,
                      scan_seconds=time.monotonic()-started,
                      immutable_input_contract='Do not modify completed episode dumps or data JSONL.')
        _write(report_path, report)
        return report
    except Exception as exc:
        _write(report_path, dict(sig, accepted=False, error=repr(exc),
                                scan_seconds=time.monotonic()-started))
        raise


def _scan(data):
    if not data.rows:
        raise ValueError('Cannot train on an empty SFT dataset')
    from train_rft import messages
    from mcvla.rl.grow_history import episode_meta, history_chat
    processor = data.p
    grids = {}
    lens, batch, batch_indices = [], [], []
    selected_for_verification = set(random.Random(0).sample(range(len(data)), min(20, len(data))))
    actual_checks = []
    dimensions = {}
    max_prompt = 0
    for index, row in enumerate(data.rows):
        image_path = Path(row['image'])
        # New EC frames carry a dimension certificate checked on every saved frame.
        if row.get('image_size_verified') and row.get('image_size'):
            size = tuple(row['image_size'])
        else:
            with Image.open(image_path) as image:
                size = image.size
        dimensions[size] = dimensions.get(size, 0) + 1
        if data.history:
            meta = episode_meta(str(image_path.parent))
            turn = row['turn']
            chat = history_chat(row['task_text'], meta['actions'][max(0, turn-8):turn])
            sizes = [(320, 180)] * 3 + [size]
        else:
            chat, sizes = messages(row['task_text']), [size]
        prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        for image_size in sizes:
            if image_size not in grids:
                encoded = processor.image_processor([Image.new('RGB', image_size)], return_tensors='pt')
                grids[image_size] = int(encoded['image_grid_thw'][0].prod()) // processor.image_processor.merge_size**2
            prompt = prompt.replace('<|image_pad|>', '<|placeholder|>' * grids[image_size], 1)
        prompt = prompt.replace('<|placeholder|>', '<|image_pad|>')
        batch.append(prompt + row['response'] + '<|im_end|>')
        batch_indices.append(index)
        if len(batch) == 512 or index == len(data)-1:
            encoded = processor.tokenizer(batch, add_special_tokens=False)['input_ids']
            for row_index, ids in zip(batch_indices, encoded):
                length = len(ids)
                lens.append(length)
                if length > data.max_len:
                    raise ValueError(f'Refusing truncation: row {row_index} has {length} tokens > {data.max_len}')
                if row_index in selected_for_verification:
                    actual = data[row_index]
                    actual_ids = actual['input_ids'].tolist()
                    if ids != actual_ids:
                        raise ValueError(f'Length-scan tokenizer IDs differ from real processor at row {row_index}')
                    prompt_len = int((actual['labels'] == -100).sum())
                    if prompt_len >= length:
                        raise ValueError(f'Missing action labels at row {row_index}')
                    max_prompt = max(max_prompt, prompt_len)
                    actual_checks.append(dict(row=row_index, prompt_tokens=prompt_len,
                                              full_tokens=length, tokens_equal=True))
            batch, batch_indices = [], []
    ordered = sorted(lens)
    return dict(samples=len(data), tasks=len({row['task'] for row in data.rows}),
                success_episodes=len({str(Path(row['image']).parent) for row in data.rows}),
                min_sequence_length=min(lens), max_sequence_length=max(lens),
                p99_sequence_length=ordered[min(len(ordered)-1, int(.99*len(ordered)))],
                total_sequence_tokens=sum(lens), over_limit=0,
                image_dimensions={str(size):n for size,n in dimensions.items()},
                actual_processor_checks=actual_checks,
                max_verified_prompt_tokens=max_prompt,
                length_method='All tokenizer sequences with exact image-grid token counts; sampled complete token-ID comparison.')
