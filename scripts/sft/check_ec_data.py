"""CPU-only EC dataset acceptance: provenance, full lengths, and RL/SFT prompt equality."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/sft'),
               str(ROOT / 'third_party/GROW/third_party/OpenHA/CrossAgent/MTRL')]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unit_checks():
    """Exercise caps/provenance with fixtures; never create a Minecraft environment."""
    from PIL import Image
    import build_rft_data
    with tempfile.TemporaryDirectory(prefix='ec_data_checks_') as temporary:
        base = Path(temporary)
        frames = base / 'frames'
        frames.mkdir()
        def episode(name, task, round_idx, env_id, split='train', won=True, turns=4):
            directory = frames / name
            directory.mkdir()
            for turn in range(turns+1):
                Image.new('RGB', (28, 28)).save(directory / f't{turn:03d}.jpg')
            meta = dict(task=task, task_text=task.replace(':',' ').replace('_',' '), fam='mine',
                        split=split, round=round_idx, env_id=env_id, train_seq=0, seed=0,
                        won=won, hinted=False, actions=[f'action-{turn}' for turn in range(turns)],
                        turn_ends=list(range(turns+1)), image_size=[28,28], image_size_verified=True)
            (directory / 'meta.json').write_text(json.dumps(meta))
            return directory
        episode('old', 'mine_block:stone', 0, 0)
        episode('new_a', 'mine_block:stone', 25, 0)
        episode('new_b', 'mine_block:stone', 25, 1)
        episode('failure', 'mine_block:dirt', 25, 2, won=False)
        episode('validation', 'mine_block:stone', 25, 3, split='val')
        episode('future', 'mine_block:stone', 50, 0)
        args = SimpleNamespace(frames=[str(frames)], max_per_task=6, seed=0, exclude_tasks=None,
                               plain_only=True, newest_first=True, train_only=True, strict=True,
                               through_round=25)
        rows, report = build_rft_data.build(args)
        require(len(rows)==6 and all(row['round']==25 for row in rows), 'Newest selection used old rows')
        require(sum(row['env_id']==1 for row in rows)==4, 'Tie order did not preserve complete latest episode')
        require(report['stats']['excluded_nontraining']==1, 'Validation leaked')
        require(report['stats']['excluded_future_round']==1, 'Future round leaked')
        require(report['stats']['capped_rows']==6, 'Wrong capped row accounting')
        require(build_rft_data.build(args)[0]==rows, 'Fixed seed selection is not deterministic')
        # A group can fail after another member has committed a successful meta.
        # The persistent group mask must remove both successes retroactively.
        excluded_path = base / 'ec0_infra_groups.jsonl'
        excluded_path.write_text('')
        args.excluded_groups = str(excluded_path)
        require(build_rft_data.build(args)[0] == rows, 'Empty infrastructure mask changed selected rows')
        excluded_record = dict(round=25, group_id=0, train_seq=0,
                               task='mine_block:stone', seed=0, env_ids=[0, 1])
        excluded_path.write_text(json.dumps(excluded_record)+'\n')
        masked, masked_report = build_rft_data.build(args)
        require(len(masked)==4 and all(row['round']==0 for row in masked), 'Excluded successful group leaked')
        require(masked_report['stats']['infra_excluded_groups']==1, 'Wrong excluded group count')
        require(masked_report['stats']['infra_excluded_success_episodes']==2, 'Wrong excluded success count')
        require(masked_report['stats']['infra_excluded_samples']==8, 'Wrong excluded sample count')
        # Segment sequence identifies provenance independently of round and env.
        excluded_record['train_seq'] = 1
        excluded_path.write_text(json.dumps(excluded_record)+'\n')
        require(build_rft_data.build(args)[0] == rows, 'Another train sequence was excluded')
        excluded_record['train_seq'] = 0
        excluded_record['seed'] = 1
        excluded_path.write_text(json.dumps(excluded_record)+'\n')
        try:
            build_rft_data.build(args)
        except ValueError as exc:
            require('task/seed differs' in str(exc), str(exc))
        else:
            raise ValueError('Infrastructure mask provenance mismatch was not rejected')
        args.excluded_groups = None
        duplicate = episode('duplicate', 'mine_block:stone', 25, 1)
        try:
            build_rft_data.build(args)
        except ValueError as exc:
            require('Duplicate completed' in str(exc), str(exc))
        else:
            raise ValueError('Duplicate episode was not rejected')
        shutil.rmtree(duplicate)
        missing = frames / 'new_b/t001.jpg'
        missing.unlink()
        try:
            build_rft_data.build(args)
        except ValueError as exc:
            require('Missing action or observation' in str(exc), str(exc))
        else:
            raise ValueError('Missing frame was not rejected')
        Image.new('RGB',(28,28)).save(missing)
        # Compare the unchanged default sampling/schema against the saved pre-memprobe script.
        legacy = ROOT / 'outputs/rl_runs/_launch/memprobe_audit/before/scripts/sft/build_rft_data.py'
        require(legacy.exists(), 'Legacy builder snapshot not found')
        for script, target in [(legacy, base/'legacy.jsonl'), (ROOT/'scripts/sft/build_rft_data.py',base/'new.jsonl')]:
            subprocess.run([sys.executable,str(script),'--frames',str(frames),'--out',str(target),
                            '--max-per-task','6','--seed','0'], check=True, capture_output=True)
        require((base/'legacy.jsonl').read_bytes()==(base/'new.jsonl').read_bytes(), 'Default builder output changed')
    return dict(latest_episode_first=True, boundary_episode_sampling=True,
                deterministic=True, training_and_round_filters=True,
                duplicate_episode_rejected=True, missing_observation_rejected=True,
                legacy_default_jsonl_byte_equal=True, empty_infra_mask_rows_equal=True,
                retrospective_success_group_exclusion=True, infra_counts_checked=True,
                infra_sequence_isolation=True, infra_provenance_mismatch_rejected=True)


def validate(args):
    # Upstream OpenHA resolves its prompt assets relative to its repository root.
    os.chdir(ROOT / "third_party/GROW/third_party/OpenHA")
    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from mcvla.rl.grow_io import grow_chat
    from mcvla.rl.grow_manager import GrowEnvironmentManager
    from build_rft_data import clean, load_excluded_groups, excluded_group
    from train_rft import RFTData
    from rft_preflight import scan
    processor = AutoProcessor.from_pretrained(args.model)
    data = RFTData(args.data, processor, args.max_len)
    require(len(data)>=20, 'Formal prompt acceptance requires at least 20 samples')
    keys = [(str(Path(r['image']).parent), r['turn']) for r in data.rows]
    require(len(keys)==len(set(keys)), 'Duplicate SFT state/action keys')
    counts = Counter(r['task'] for r in data.rows)
    require(max(counts.values())<=600, 'Per-task cap exceeds 600')
    pool = set(json.loads((ROOT/'configs/objective_probe_train_pool_tasks.json').read_text()))
    test = set(json.loads((ROOT/'configs/clean_test_tasks.json').read_text()))
    require(set(counts)<=pool and not set(counts)&test, 'Train/test leakage')
    excluded_path = getattr(args, 'excluded_groups', None)
    excluded_records, excluded_index = load_excluded_groups(excluded_path)
    metas = {}
    for row in data.rows:
        directory = str(Path(row['image']).parent)
        if directory not in metas:
            metas[directory] = json.loads((Path(directory)/'meta.json').read_text())
        meta = metas[directory]
        if excluded_path:
            require(excluded_group(meta, excluded_records, excluded_index) is None,
                    f'Infrastructure-excluded success leaked into EC: {directory}')
        require(meta['won'] and not row.get('hinted'), f'Non-plain success data: {directory}')
        require(meta['task']==row['task'], f'Task mismatch: {directory}')
        require(clean(meta['actions'][row['turn']])==row['response'], f'Action label mismatch: {directory}')
        require(meta['task_text']==row['task_text'], f'Task text mismatch: {directory}')
        if row.get('round') is not None:
            require(meta.get('split')=='train', f'Validation row in EC: {directory}')
            require(all(row.get(k)==meta.get(k) for k in ('round','env_id','train_seq')), f'Provenance mismatch: {directory}')
        if meta.get('prompt_chat'):
            require(meta['prompt_chat']==grow_chat(row['task_text']), f'Collected prompt differs from plain SFT: {directory}')
    length_report = scan(data,args.data,args.model,str(args.out)+'.lengths.json')
    config = OmegaConf.create({'env': {'add_generation_prompt':True},
                               'data': {'max_prompt_length':1536,'truncation':'error','return_raw_chat':True}})
    collector = TrajectoryCollector(config,processor.tokenizer,processor)
    checks=[]
    os.environ['MCVLA_HISTORY']=''
    for index in random.Random(0).sample(range(len(data)),20):
        row=data.rows[index]
        with Image.open(row['image']) as opened:
            pixels=np.asarray(opened.convert('RGB'))
        class Replay:
            env_num=1
            def reset_single(self,env_id):
                return pixels,{'task_description':row['task_text'],'task_text_plain':row['task_text']}
        manager=GrowEnvironmentManager(Replay(),lambda actions:([{}],[True]),config)
        observation,_=manager.reset_one(0)
        chat,images=data.prompt_inputs(row)
        prompt=processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        encoded=processor(text=[prompt],images=images,return_tensors='pt')
        raw=np.empty(1,dtype=object);raw[0]=chat
        batch=SimpleNamespace(non_tensor_batch={'raw_prompt':raw,'data_source':['ec']})
        rollout=collector.preprocess_single_sample(0,batch,{'text':[observation['text']],
                    'image':[observation['image']],'anchor':[observation['anchor']]})
        ids=rollout['input_ids'][rollout['attention_mask'].bool()]
        require(torch.equal(ids,encoded['input_ids'][0]), f'RL/SFT token mismatch: {index}')
        require(torch.equal(rollout['multi_modal_inputs']['pixel_values'],encoded['pixel_values']), f'Pixel preprocessing mismatch: {index}')
        require(torch.equal(rollout['multi_modal_inputs']['image_grid_thw'],encoded['image_grid_thw']), f'Image-grid mismatch: {index}')
        item=data[index]
        require(torch.equal(item['input_ids'][:len(ids)],ids),f'Action boundary mismatch: {index}')
        require((item['labels'][:len(ids)]==-100).all().item(),f'Prompt has supervision: {index}')
        require((item['labels'][len(ids):]!=-100).all().item(),f'Masked action labels: {index}')
        checks.append(dict(row=index,prompt_tokens=len(ids),full_tokens=len(item['input_ids']),equal=True))
    report = dict(accepted=True, samples=len(data), tasks=len(counts),success_episodes=len(metas),
                max_sequence_length=length_report['max_sequence_length'],truncated_samples=0,
                train_test_disjoint=True,action_labels_match_meta=True,
                prompt_token_ids_equal=True,pixels_equal=True,checks=checks,length_report=length_report)
    if excluded_path:
        import hashlib
        report['infrastructure_mask'] = dict(path=str(Path(excluded_path).resolve()),
            sha256=hashlib.sha256(Path(excluded_path).read_bytes()).hexdigest(),
            logged_groups=len(excluded_records), excluded_rows_remaining=0)
        sidecar = Path(str(args.data)+'.summary.json')
        if sidecar.is_file():
            selection = json.loads(sidecar.read_text())
            recorded_mask = selection.get('excluded_groups', {})
            require(recorded_mask.get('sha256') == report['infrastructure_mask']['sha256'],
                    'Builder and validator did not use the same cumulative exclusion log')
            report['infrastructure_mask']['selection_stats'] = {
                key: value for key, value in selection['stats'].items() if key.startswith('infra_excluded_')}
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data')
    parser.add_argument('--model')
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--max-len',type=int,default=1536)
    parser.add_argument('--unit-only',action='store_true')
    parser.add_argument('--excluded-groups', help='Same cumulative infrastructure group JSONL used by the builder')
    args=parser.parse_args()
    args.out=args.out.resolve()
    if args.excluded_groups:
        args.excluded_groups=str(Path(args.excluded_groups).resolve())
    if not args.unit_only:
        require(args.data and args.model, '--data and --model are required')
        args.data=str(Path(args.data).resolve())
        args.model=str(Path(args.model).resolve())
    report=unit_checks() if args.unit_only else validate(args)
    report['disk_free_GiB']=round(shutil.disk_usage(ROOT).free/2**30,1)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
