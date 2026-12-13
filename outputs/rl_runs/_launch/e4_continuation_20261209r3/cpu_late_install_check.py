import json,os
from pathlib import Path
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from mcvla.rl.e4_continuation import equal_state
root=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');audit=root/'outputs/rl_runs/_launch/e4_continuation_20261209r3'
state=torch.load(root/'outputs/rl_runs/e4/ckpt/global_step_150/data.pt',weights_only=False)
loader=StatefulDataLoader(torch.arange(8),batch_size=8,num_workers=8);loader.load_state_dict(state)
assert equal_state(loader.state_dict(),state)
@ray.remote(num_cpus=1)
class Parent:
 def check(self):
  from mcvla.rl.e4_continuation import install
  install()
  class Child:
   def __init__(self):
    from mcvla.rl.e4_continuation import install as install_actor_audit
    install_actor_audit()
   def check(self):
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    return dict(actor_hook=hasattr(FSDPCheckpointManager.load_checkpoint,'__wrapped__'),trainer_hook=hasattr(RayPPOTrainer._load_checkpoint,'__wrapped__'),pid=os.getpid())
  child=ray.remote(num_cpus=1)(Child).remote()
  return ray.get(child.check.remote())
ray.init(num_cpus=2,num_gpus=0,include_dashboard=False,object_store_memory=128*2**20,_temp_dir='/tmp/e4canonchk')
try:
 parent=Parent.remote();result=ray.get(parent.check.remote(),timeout=180)
 assert result['actor_hook'] and result['trainer_hook'],result
 result.update(dataloader_cursor_exact=True,passed=True,parent_preinstalled=True,child_nested_class=True,environment_interactions=0)
 (audit/'cpu_runtime_check.json').write_text(json.dumps(result,indent=2)+'\n')
 print('CANONICAL_PARENT_CHILD_INSTALL_PASSED',result,flush=True)
finally:ray.shutdown()
