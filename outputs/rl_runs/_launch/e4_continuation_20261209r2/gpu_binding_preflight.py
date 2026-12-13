"""Eight actors, late audit installation, no policy or Minecraft calls."""
import json,os,time
from pathlib import Path
import ray
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
from mcvla.rl.e4_continuation import equal_state
root=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');audit=root/'outputs/rl_runs/_launch/e4_continuation_20261209r2'
state=torch.load(root/'outputs/rl_runs/e4/ckpt/global_step_150/data.pt',weights_only=False)
loader=StatefulDataLoader(torch.arange(8),batch_size=8,num_workers=8)
loader.load_state_dict(state)
assert equal_state(loader.state_dict(),state)
(audit/'cpu_runtime_check.json').write_text(json.dumps({'dataloader_cursor_exact':True,'environment_interactions':0})+'\n')
@ray.remote(num_cpus=1,num_gpus=1)
class Probe:
 def __init__(self):
  # This runs only after Ray assigns the actor's device, as in the new wrapper.
  from mcvla.rl.e4_continuation import install
  install()
 def check(self):
  from verl.trainer.ppo.ray_trainer import RayPPOTrainer
  from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
  value=torch.tensor([1.],device='cuda')
  return dict(pid=os.getpid(),ray_gpu_ids=ray.get_gpu_ids(),visible=os.environ.get('CUDA_VISIBLE_DEVICES'),
   device_uuid=str(torch.cuda.get_device_properties(0).uuid),value=value.cpu().item(),
   actor_hook=hasattr(FSDPCheckpointManager.load_checkpoint,'__wrapped__'),trainer_hook=hasattr(RayPPOTrainer._load_checkpoint,'__wrapped__'))
started=time.monotonic()
ray.init(num_cpus=16,num_gpus=8,include_dashboard=False,object_store_memory=128*2**20,
 _temp_dir='/tmp/e4latechk',log_to_driver=True)
try:
 actors=[Probe.options(runtime_env={'env_vars':{'E4_PROBE_RANK':str(i)}}).remote() for i in range(8)]
 results=ray.get([p.check.remote() for p in actors],timeout=240)
 assert len({r['device_uuid'] for r in results})==8,results
 assert all(r['actor_hook'] and r['trainer_hook'] and r['value']==1 for r in results),results
finally:
 ray.shutdown()
seconds=time.monotonic()-started
report=dict(passed=True,actors=results,wall_seconds=seconds,allocated_GPU_hours=8*seconds/3600,
 policy_calls=0,environment_interactions=0,reason='Verify late installation after Ray GPU assignment')
(audit/'gpu_binding_preflight.json').write_text(json.dumps(report,indent=2)+'\n')
print('EIGHT_DISTINCT_GPU_BINDINGS_ACCEPTED',json.dumps(report),flush=True)
