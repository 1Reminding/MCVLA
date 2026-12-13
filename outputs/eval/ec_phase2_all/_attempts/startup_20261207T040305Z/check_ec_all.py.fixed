"""CPU acceptance of All prompt/image equivalence and full-episode fault handling."""
from __future__ import annotations
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import itertools
import json
import os
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import ec_all as all_eval
from ec_all import ROOT, require


def prompts_and_actions():
    import numpy as np
    import torch
    from PIL import Image
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
    from mcvla.rl.grow_io import grow_chat, GrowActionDecoder
    from jarvisvla.inference import action_mapping
    from openagents.agents.base_agent import MineCraftAgent
    torch.set_num_threads(2)
    # Reservoir sample is deterministic and does not load the whole dataset.
    rows=[]; rng=random.Random(0)
    with (ROOT/'outputs/sft/ec0_s6_data.jsonl').open() as stream:
        for i,line in enumerate(stream):
            if i<20:
                rows.append(json.loads(line))
            else:
                j=rng.randrange(i+1)
                if j<20:
                    rows[j]=json.loads(line)
    require(len(rows)==20,'Need20 real collected samples')
    # Extract only the official pure message builder; importing the wrapper
    # would import vLLM. The module hash is checked by frozen-source acceptance.
    source=ROOT/'third_party/GROW/jarvisvla/evaluate/agent_wrapper.py'
    module=ast.parse(source.read_text())
    cls=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=='VLLM_AGENT')
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_build_messages')
    ns={}; exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),ns)
    processor=AutoProcessor.from_pretrained(all_eval.MODELS['GROW'])
    cfg=OmegaConf.create({'env':{'add_generation_prompt':True},
                          'data':{'max_prompt_length':1536,'truncation':'error','return_raw_chat':True}})
    collector=TrajectoryCollector(cfg,processor.tokenizer,processor)
    decoder=GrowActionDecoder(str(all_eval.MODELS['GROW']))
    action_tokenizer=action_mapping.OneActionTokenizer(tokenizer_type='qwen2_vl')
    mapper,transformer=MineCraftAgent.init_action_mapper_and_transformer()
    token_checks=[]
    with torch.inference_mode():
        for row in rows:
            with Image.open(row['image']) as opened:
                pixels=np.asarray(opened.convert('RGB'))
            item=all_eval.policy_input(processor.tokenizer,row['task_text'],pixels)
            official=ns['_build_messages'](None,row['task_text'],item['multi_modal_data']['image'])
            text=processor.tokenizer.apply_chat_template(official,tokenize=False,add_generation_prompt=True)
            require(text==item['prompt'],'All differs from official GROW prompt')
            encoded=processor(text=[text],images=[item['multi_modal_data']['image']],return_tensors='pt')
            raw=np.empty(1,dtype=object); raw[0]=grow_chat(row['task_text'])
            fake=SimpleNamespace(non_tensor_batch={'raw_prompt':raw,'data_source':['ec']})
            old=collector.preprocess_single_sample(0,fake,{'text':[grow_chat(row['task_text'])],
                'image':[[pixels]],'anchor':['']})
            ids=old['input_ids'][old['attention_mask'].bool()]
            require(torch.equal(ids,encoded['input_ids'][0]),'All/phase1 token mismatch')
            for key in ('pixel_values','image_grid_thw'):
                require(torch.equal(old['multi_modal_inputs'][key],encoded[key]),'All/phase1 image mismatch')
            actual,valid=decoder(row['response'])
            expected=[]
            for action in action_tokenizer.decode(processor.tokenizer.encode(row['response'],add_special_tokens=False))[:4]:
                action=MineCraftAgent.agent_action_to_env_action(action=action,
                    action_mapper=mapper,action_transformer=transformer)
                if action is not None:
                    expected.append(action)
            require(valid and len(actual)==len(expected),'Action decoding changed')
            for a,b in zip(actual,expected):
                require(a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a),
                        'Environment action conversion changed')
            token_checks.append(dict(task=row['task'],image=row['image'],tokens=len(ids),
                                     image_equal=True,official_prompt_equal=True,action_equal=True))
    for model in ('e4','ec0'):
        other=AutoProcessor.from_pretrained(all_eval.MODELS[model])
        for row in rows:
            chat=grow_chat(row['task_text'])
            require(other.tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True)==
                    processor.tokenizer.apply_chat_template(chat,tokenize=True,add_generation_prompt=True),
                    f'Checkpoint tokenizer changed:{model}')
        require(other.image_processor.to_dict()==processor.image_processor.to_dict(),
                f'Checkpoint image preprocessing changed:{model}')
    return token_checks


def retry_checks(trials):
    import numpy as np
    from omegaconf import OmegaConf
    from mcvla.rl.grow_manager import GrowEnvironmentManager
    from mcvla.rl.infra_policy import EnvironmentInfrastructureError

    class Envs:
        env_num=3; is_train=False
        def __init__(self):
            self.attempt={};self.actions=Counter();self.resets=[]
            self.env_round={i:0 for i in range(3)}
            self.env_seed={i:trials[i]['reset_seed'] for i in range(3)}
            self.env_reset_kwargs={i:dict(task_name=trials[i]['task_name'],seed=self.env_seed[i]) for i in range(3)}
        def reset_single(self,slot):
            self.attempt[slot]=0
            return self.reset(slot)
        def reset(self,slot):
            self.resets.append((slot,self.attempt[slot],self.env_seed[slot]))
            if slot==0 and self.attempt[slot]==0:
                raise EnvironmentInfrastructureError('injected reset error',details={'error_kind':'environment_exception'})
            t=trials[slot]
            info=dict(task_name=t['task_name'],task_description=t['task_name'].replace(':',' ').replace('_',' '),
                task_text_plain=t['task_name'].replace(':',' ').replace('_',' '),step_count=0,won=False,
                paired_init=True,effective_reset_seed=t['reset_seed'],callback_rng_seed=t['reset_seed'],
                task_config_sha256=t['expected_task_config_sha256'],initial_state_sha256='a'*64,
                terminal_protocol_version=2,done_on_death_enabled=False,infra_error=False,
                seed=t['reset_seed'],eval_retry_count=self.attempt[slot])
            return np.zeros((360,640,3),dtype=np.uint8),info
        def retry_single(self,slot):
            self.attempt[slot]+=1
            require(self.attempt[slot]==1,'More than one full retry')
            return self.reset(slot)
        def step_single(self,slot,action):
            self.actions[(slot,self.attempt[slot])]+=1
            if slot==2:
                raise EnvironmentInfrastructureError('injected step timeout',details={'error_kind':'step_timeout'})
            pixels,info=self.reset_info(slot)
            info.update(step_count=4,won=True,terminal_reason='success')
            return pixels,1.,True,info
        def reset_info(self,slot):
            n=len(self.resets); result=self.reset(slot);self.resets=self.resets[:n];return result

    class Engine:
        def __init__(self):self.seeds=[]
        def generate(self,inputs,parameters,use_tqdm=False):
            self.seeds.extend(x.seed for x in parameters)
            return [SimpleNamespace(outputs=[SimpleNamespace(text='action')]) for p in parameters]

    class Tokenizer:
        def apply_chat_template(self,*args,**kwargs):return 'fixture<image>'

    env=Envs();engine=Engine()
    prior={k:os.environ.get(k) for k in ('MCVLA_INFRA_POLICY','MCVLA_HISTORY','MCVLA_INFRA_ATTEMPT_LOG','MCVLA_EPISODE_LOG')}
    os.environ.update(MCVLA_INFRA_POLICY='exclude_group',MCVLA_HISTORY='',MCVLA_INFRA_ATTEMPT_LOG='',MCVLA_EPISODE_LOG='')
    try:
        manager=GrowEnvironmentManager(env,lambda texts:([{}]*len(texts),[True]*len(texts)),OmegaConf.create({}))
        with patch.dict(sys.modules,{'vllm':SimpleNamespace(SamplingParams=lambda **kw:SimpleNamespace(**kw))}), \
             ThreadPoolExecutor(max_workers=3) as pool:
            rows=all_eval.batch(manager,engine,Tokenizer(),trials[:3],pool,lambda *x:None,lambda *x:None)
        require([x['status'] for x in rows]==['complete','complete','invalid'],'Wrong outcome for faults')
        require([x['attempt_count'] for x in rows]==[2,1,2],'Wrong retry budget')
        require(env.actions==Counter({(0,1):1,(1,0):1,(2,0):1,(2,1):1}),
                'A failed slot was stepped or a failed action was retried without reset')
        require(engine.seeds.count(trials[2]['inference_seed'])==2,'Whole retry did not reset sampling stream')
        require(all(seed==trials[slot]['reset_seed'] for slot,attempt,seed in env.resets),
                'Whole retry changed environment seed')
        return dict(reset_fault_recovered=True,step_fault_retried_from_start=True,
                    double_error_invalid=True,invalid_observation_never_generated=True,
                    same_reset_and_sampling_seeds=True)
    finally:
        for key,value in prior.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def configuration_replay(trials):
    """Replay every config in a fresh interpreter with the actual worker hash seed."""
    code = '''
import json, random, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1])/'scripts/eval'))
import ec_all
from mcvla.rl.paired_init import signature
from openagents.envs.tasks.task_manager import gen_task_config
actual=[]
for trial in json.load(sys.stdin):
    random.seed(trial['reset_seed']); np.random.seed(trial['reset_seed'] % 2**32)
    actual.append(signature(gen_task_config(trial['task_name'], difficulty='zero')))
print(json.dumps(actual))
'''
    replay = subprocess.run([sys.executable, '-c', code, str(ROOT)],
        input=json.dumps([dict(task_name=t['task_name'],reset_seed=t['reset_seed']) for t in trials]),
        text=True,capture_output=True,check=True,cwd=all_eval.OPENHA,
        env={**os.environ,'PYTHONHASHSEED':'0','CUDA_VISIBLE_DEVICES':''})
    require(json.loads(replay.stdout)==[t['expected_task_config_sha256'] for t in trials],
            'Fresh worker interpreter does not reproduce CPU task configs')
    return dict(python_hash_seed=0,matched_configurations=len(trials),fresh_process=True)


def run_checks(trials):
    coverage=[t['trial_id'] for rank in range(8) for t in trials[rank::8]]
    require(len(coverage)==len(set(coverage))==2394,'Worker coverage overlaps or omits')
    # A nontrivial ordering and full 600-call upper bound; no backend RNG default.
    seeds=[all_eval.request_seed(t,turn) for t in trials for turn in range(600)]
    require(len(seeds)==len(set(seeds)) and max(seeds)<2**32,'Inference stream collision')
    rejected=[]
    manifest=json.loads(all_eval.MANIFEST.read_text())
    for key in ('reset_seed','inference_seed'):
        bad=deepcopy(manifest);bad['entries'][0]['episodes'][0][key]+=1
        bad['entries_sha256']=all_eval.signature(bad['entries'])
        try:all_eval.flatten(bad)
        except RuntimeError:rejected.append(key)
        else:raise RuntimeError(f'Accepted wrong {key}')
    return dict(worker_coverage=2394,inference_streams_disjoint=True,rejected_bad_seed_plans=rejected,
                config_replay=configuration_replay(trials),
                prompts=prompts_and_actions(),fault_handling=retry_checks(trials))
