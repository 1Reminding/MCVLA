import json, os
from pathlib import Path
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from mcvla.rl.e4_continuation import equal_state

root=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA')
audit=root/'outputs/rl_runs/_launch/e4_continuation_20261209r1'
state=torch.load(root/'outputs/rl_runs/e4/ckpt/global_step_150/data.pt',weights_only=False)
loader=StatefulDataLoader(torch.arange(8),batch_size=8,num_workers=8)
loader.load_state_dict(state)
assert equal_state(loader.state_dict(),state), 'StatefulDataLoader does not preserve loaded cursor'
print('DATALOADER_CPU_RESTORE_OK',flush=True)

@ray.remote(num_cpus=1)
class Child:
 def check(self):
  from verl.trainer.ppo.ray_trainer import RayPPOTrainer
  from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
  return dict(pid=os.getpid(),trainer_hook=hasattr(RayPPOTrainer._load_checkpoint,'__wrapped__'),actor_hook=hasattr(FSDPCheckpointManager.load_checkpoint,'__wrapped__'))
@ray.remote(num_cpus=1)
class Parent:
 def check(self):
  from verl.trainer.ppo.ray_trainer import RayPPOTrainer
  child=Child.options(runtime_env={'env_vars':{'E4_TEST_CHILD':'1'}}).remote()
  return dict(pid=os.getpid(),trainer_hook=hasattr(RayPPOTrainer._load_checkpoint,'__wrapped__'),child=ray.get(child.check.remote()))

ray.init(num_cpus=2,num_gpus=0,include_dashboard=False,object_store_memory=128*2**20,
         _temp_dir='/tmp/e4cpuchk3',log_to_driver=True,
         runtime_env={'worker_process_setup_hook':'mcvla.rl.e4_continuation.install'})
try:
 parent=Parent.remote()
 result=ray.get(parent.check.remote(),timeout=180)
 assert result['trainer_hook'] and result['child']['trainer_hook'] and result['child']['actor_hook'],result
 result.update(cpu_only=True,GPU_allocations=0,environment_interactions=0,dataloader_cursor_exact=True)
 (audit/'cpu_runtime_check.json').write_text(json.dumps(result,indent=2)+'\n')
 print('RAY_PARENT_CHILD_HOOKS_OK',json.dumps(result),flush=True)
finally:
 ray.shutdown()
