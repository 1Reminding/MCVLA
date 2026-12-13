"""Read-only CPU snapshot of EC1 through update 58; no new episodes or parameter changes."""
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import sys,json,csv,statistics as S,hashlib,shutil
import numpy as np
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA'); OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log,ENTROPY_NOTE
N=58; AUDIT=ROOT/'outputs/rl_runs/_launch/ec1_audit'
meta=json.loads((ROOT/'configs/atlas_meta.json').read_text()); CAT=meta['category']; FAMS=['craft3x3','craft2x2','mine','kill','smelt']

def read(p): return json.loads(Path(p).read_text())
def readlines(p):
 with Path(p).open() as f:
  return [json.loads(s) for s in f if s.strip()]
def dump(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def csvout(name,rows):
 if not rows:return
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def basic(rows):
 return dict(episodes=len(rows),wins=sum(bool(r['won']) for r in rows),success_rate=S.mean(r['won'] for r in rows) if rows else None,tasks=len({r['task'] for r in rows}))

M={};D={};V={};ARM={};STAGES=[]
for arm in ['ec0','ec1','e4']:
 metrics=[];episodes=[]
 specs=[('e4',0)] if arm=='e4' else [(f'{arm}s{i}',25*(i-1)) for i in range(1,4)]
 for exp,offset in specs:
  p=ROOT/f'outputs/rl_runs/{exp}'
  mm,_=parse_log(p/'train.log',exp,offset=offset,arm=arm)
  metrics.extend(mm)
  for r in readlines(p/'episodes.jsonl'):r['source_experiment']=exp;episodes.append(r)
 M[arm]=[m for m in metrics if m['global_step']<=N]; assert len(M[arm])==N
 raw=[r for r in episodes if r['split']=='train' and r['round']<N]
 assert len(raw)==N*64 and len({(r['round'],r['env_id']) for r in raw})==N*64
 D[arm]=[r for r in raw if not r.get('excluded_from_update')]
 V[arm]=defaultdict(dict)
 for r in episodes:
  if r['split']=='val':
   key=(r['source_experiment'],r['call']); pair=(r['task'],r['seed'])
   assert pair not in V[arm][key]
   V[arm][key][pair]=r
 ARM[arm]=dict(**basic(D[arm]),raw_episodes=len(raw),excluded_episodes=len(raw)-len(D[arm]))
 csvrows=[]
 for m in M[arm]:
  rr=[r for r in D[arm] if r['round']==m['global_step']-1]
  assert len(rr) in (56,64)
  csvrows.append(dict(step=m['global_step'],valid=len(rr),wins=sum(bool(r['won']) for r in rr),success_rate=S.mean(r['won'] for r in rr),entropy=m['entropy_token_mean'],grad_norm=m['grad_norm'],step_seconds=m['step_seconds']))
 csvout(f'{arm}_updates.csv',csvrows)
 for stage,lo,hi in [(1,1,25),(2,26,50),(3,51,N)]:
  rr=[r for r in D[arm] if lo<=r['round']+1<=hi]; mm=[m for m in M[arm] if lo<=m['global_step']<=hi]
  STAGES.append(dict(arm=arm,stage=stage,first_update=lo,last_update=hi,partial=hi-lo+1<25,**basic(rr),entropy=S.mean(m['entropy_token_mean'] for m in mm),grad_norm_min=min(m['grad_norm'] for m in mm),grad_norm_max=max(m['grad_norm'] for m in mm)))
  ARM[arm][f'stage{stage}_families']={f:basic([r for r in rr if CAT[r['task']]==f]) for f in FAMS}
csvout('stage_summary.csv',STAGES)
# Recheck the scheduled tasks/reset seeds for every completed EC1 training slot.
schedule={(r['round'],r['env_id']):r for r in read(AUDIT/'paired_schedule.json')}
rawec1=[]
for k in range(1,4):rawec1.extend(r for r in readlines(ROOT/f'outputs/rl_runs/ec1s{k}/episodes.jsonl') if r['split']=='train' and r['round']<N)
schedule_mismatch=[(r['round'],r['env_id']) for r in rawec1 if any(r[k]!=schedule[(r['round'],r['env_id'])][k] for k in ('task','seed'))]
assert not schedule_mismatch
excl=readlines(AUDIT/'ec1_infra_groups.jsonl');excl_pairs={(r['round'],r['group_id']) for r in excl}
assert all(bool(r.get('excluded_from_update'))==((r['round'],r['group_id']) in excl_pairs) for r in rawec1)

SFT={};SFTROWS=[]
for arm in ['ec0','ec1']:
 for k in [1,2]:
  name=f'{arm}_s{k}';d=read(ROOT/f'outputs/sft/{name}_data.jsonl.summary.json'); rpt=read(ROOT/f'outputs/sft/{name}/sft_report.json')
  per=d['per_task']; families={}
  for f in FAMS:
   tt={t:v for t,v in per.items() if CAT[t]==f}
   families[f]=dict(rows=sum(v['selected_rows'] for v in tt.values()),tasks=len(tt),success_episodes=sum(v['successful_episodes'] for v in tt.values()))
   SFTROWS.append(dict(arm=arm,consolidation=k,family=f,**families[f]))
  assert sum(v['rows'] for v in families.values())==rpt['samples']
  SFT[name]=dict(report=rpt,families=families,per_task=per)
csvout('sft_by_family.csv',SFTROWS)

DIAG=[];PAIRS={};CATEGORY=[]
for arm in ['ec0','ec1']:
 vals=V[arm]
 for pos,stage,call,step in [('initial',1,1,0),('before_sft1',1,2,25),('after_sft1',2,1,25),('before_sft2',2,2,50),('after_sft2',3,1,50)]:
  rr=list(vals[(f'{arm}s{stage}',call)].values());assert len(rr)==64
  DIAG.append(dict(arm=arm,point=pos,update=step,**basic(rr)))
 for k in [1,2]:
  before=vals[(f'{arm}s{k}',2)];after=vals[(f'{arm}s{k+1}',1)];assert before.keys()==after.keys()
  assert all(not r.get('eval_invalid') and not r.get('infra_error') for r in list(before.values())+list(after.values()))
  pairs=[];per=SFT[f'{arm}_s{k}']['per_task']
  for key,b in before.items():
   a=after[key];t=key[0]
   pairs.append(dict(task=t,seed=key[1],family=CAT[t],before=int(b['won']),after=int(a['won']),delta=int(a['won'])-int(b['won']),sft_rows=per.get(t,{}).get('selected_rows',0),requested_config_match=b['task_config_sha256']==a['task_config_sha256'],observed_state_match=b['initial_state_sha256']==a['initial_state_sha256']))
  assert all(p['requested_config_match'] for p in pairs)
  for f in FAMS:
   pp=[p for p in pairs if p['family']==f]
   CATEGORY.append(dict(arm=arm,consolidation=k,family=f,episodes=len(pp),before=sum(p['before'] for p in pp),after=sum(p['after'] for p in pp),lost=sum(p['delta']==-1 for p in pp),gained=sum(p['delta']==1 for p in pp)))
  bytask=defaultdict(list)
  for p in pairs:bytask[p['task']].append(p['delta'])
  taskdelta=np.array([np.mean(x) for x in bytask.values()]);rng=np.random.default_rng(61205)
  boot=taskdelta[rng.integers(len(taskdelta),size=(20000,len(taskdelta)))].mean(axis=1)
  PAIRS[f'{arm}_s{k}']=dict(before=sum(p['before'] for p in pairs),after=sum(p['after'] for p in pairs),lost=sum(p['delta']==-1 for p in pairs),gained=sum(p['delta']==1 for p in pairs),tasks=len(bytask),task_cluster_bootstrap95pp=(100*np.quantile(boot,[.025,.975])).tolist(),pairs=pairs,covered_tasks=sum(t in per for t in bytask),lost_with_sft_coverage=sum(p['delta']==-1 and p['sft_rows']>0 for p in pairs))
  csvout(f'{arm}_s{k}_diagnostic_pairs.csv',pairs)
for call,step in [(1,0),(2,25),(3,50)]:
 rr=list(V['e4'][('e4',call)].values());assert len(rr)==64
 DIAG.append(dict(arm='e4',point=f'validation{call}',update=step,**basic(rr)))
csvout('diagnostic_points.csv',DIAG);csvout('consolidation_by_family.csv',CATEGORY)
# Equal-length early GUI windows; aggregate per episode, not per frame.
before=V['ec1'][('ec1s2',2)];after=V['ec1'][('ec1s3',1)];proxy={}
for subset in ['all_gui','lost_gui']:
 perpair=[]
 for key,b in before.items():
  a=after[key]
  if CAT[key[0]] not in ['craft3x3','craft2x2']:continue
  if subset=='lost_gui' and not (b['won'] and not a['won']):continue
  n=min(40,len(b.get('stage',{}).get('gui','')),len(a.get('stage',{}).get('gui','')))
  if not n:continue
  z={}
  for feature in ['gui','rb','ws']:
   for label,r in [('before',b),('after',a)]:z[f'{label}_{feature}']=sum(c=='1' for c in r['stage'][feature][:n])/n
  perpair.append(z)
 proxy[subset]=dict(episodes=len(perpair),**{k:S.mean(p[k] for p in perpair) for k in perpair[0]})

health={f'stage{k}':read(AUDIT/f'ec_health/stage{k}_first5.json') for k in [1,2,3]}
consol={f's{k}':read(AUDIT/f'ec_health/consolidation{k}.json') for k in [1,2]}
checks={f's{k}':read(AUDIT/f'ec1_s{k}_data_check.json') for k in [1,2]}
accept=read(AUDIT/'launch_acceptance.json');bad=[p for p,h in accept['files'].items() if not (ROOT/p).exists() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h];assert not bad
val_tasks=read(ROOT/'configs/clean_val_tasks.json');train_pool=read(ROOT/'configs/ec_train_pool_tasks.json')
assert len(set(train_pool))==506 and set(val_tasks)<=set(train_pool)
events=readlines(AUDIT/'events.jsonl');cost=[{k:r.get(k) for k in ['name','wall_seconds','allocated_GPU_hours','completed_utc']} for r in events if r.get('event')=='stage_complete' and r.get('allocated_GPU_hours',0)>0]
now=datetime.now(timezone.utc)
report=dict(snapshot_utc=now.isoformat(),snapshot_PST=now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),through_update=N,current_status=read(AUDIT/'status.json'),models=ARM,stages=STAGES,diagnostic_points=DIAG,consolidations=PAIRS,category_diagnostics=CATEGORY,sft=SFT,early_gui_proxies=proxy,health=health,consolidation_guards=consol,data_checks=checks,environment_exclusions=excl,exclusion_fraction=len(excl)/(8*N),frozen_files_verified=len(accept['files']),frozen_mismatches=bad,schedule_mismatches=schedule_mismatch,diagnostic_task_categories=dict(Counter(CAT[t] for t in val_tasks)),diagnostic_all_tasks_in_train_pool=True,cost_completed_gpu_stages=cost,disk_free_TiB=shutil.disk_usage(ROOT).free/2**40,entropy_definition=ENTROPY_NOTE,comparison_limit='Different training schedules/reset seeds: descriptive, not paired causal EC effect. ec1-e4b paired sequence1 control pending. 64 health episodes cover no smelting and no unseen tasks.')
dump(OUT/'comparison.json',report)
md=['# EC1 第58次更新：进度、曲线和巩固预警','',f"快照：{report['snapshot_PST']}（洛杉矶时间）；数据固定截至第58次RL更新。当前第3/6段，两次巩固已完成。正式开发集与All评测均未开始。",'',
 '**第二次巩固触发一次大幅下降预警：45/64→37/64，净减8局；连续次数为1，尚未达到连续两次的停机条件。** 所有64对有效、请求配置一致、无重试。第三次巩固若再次下降至少7局，按已冻结的规则停止后续训练。','',
 '| RL区间 | ec0成功率 | ec1成功率 | e4成功率 |','|---|---:|---:|---:|']
for stage in [1,2,3]:
 s={r['arm']:r for r in STAGES if r['stage']==stage};md.append(f"|{s['ec1']['first_update']}–{s['ec1']['last_update']}{'（未完成段）' if stage==3 else ''}|{s['ec0']['success_rate']:.2%}|{s['ec1']['success_rate']:.2%}|{s['e4']['success_rate']:.2%}|")
a,b=ARM['ec0'],ARM['ec1']
md+=['',f"累计：ec1 {b['wins']}/{b['episodes']}={b['success_rate']:.2%}；ec0 {a['wins']}/{a['episodes']}={a['success_rate']:.2%}。训练抽到的任务和重置种子不同；同更新数不等于配对评测。",'',
 '| 固定64局诊断 | ec0 | ec1 |','|---|---:|---:|']
for point in ['initial','before_sft1','after_sft1','before_sft2','after_sft2']:
 ds={r['arm']:r['wins'] for r in DIAG if r['point']==point};md.append(f"|{point}|{ds['ec0']}|{ds['ec1']}|")
md+=['','第二次巩固：ec1原本成功的14局变失败、6局反向改善。3×3合成27→20/34（−7），2×2合成7→5/12（−2），挖掘9→9/14，战斗2→3/4。它的巩固后总分只比ec0同点少2局；3×3巩固后20/34仍高于ec0的17/34。不要把相对自身高点的下降表述为各项能力全面劣化。','',
 f"按32个任务聚类的探索性bootstrap，第二次巩固变化为−12.5个百分点，95%区间{PAIRS['ec1_s2']['task_cluster_bootstrap95pp']}。这不是正式评测/多次训练置信区间，不能覆盖或修改按成功局数写死的健康规则。",'',
 '下降的14局里12局所属任务已经进入本次SFT，因此不只是任务未覆盖。5对初始观察状态签名有差异，其中只有2对属于损失的14局；请求配置64对一致。配对种子不能消除所有Minecraft动态差异。','',
 '在两边取相同长度的前min(40,前局长,后局长)轮，失败翻转的13个GUI局仍约93%时间处于GUI；当前日志不支持“主要是没打开GUI/一直用错工作站”的解释。这只是候选机制的排查，不能从汇总字段区分配方选择、操作精度和采样波动，更不能把长度不等的全局计数当因果证据。','',
 '| SFT | ec0样本/任务 | ec1样本/任务 | ec1损失 | ec1最长序列 |','|---|---:|---:|---:|---:|']
for k in [1,2]:
 a,b=SFT[f'ec0_s{k}']['report'],SFT[f'ec1_s{k}']['report'];md.append(f"|第{k}次|{a['samples']:,}/{a['tasks']}|{b['samples']:,}/{b['tasks']}|{b['metrics']['train_loss']:.4f}|{b['max_sequence_length']}|")
md+=['','两次SFT样本合计ec1=136,520、ec0=133,786，仅差2.04%。两个种子的SFT配方和超参数一致，但数据内容不同；第二次3×3样本ec1=49,002、ec0=41,906，2×2为20,731和24,165。因此不能用“3×3没数据”解释该类的下降，也不能跨数据集把更低的训练损失当能力更高的证据。','',
 '所有SFT样本零截断；每次20个token/图像/动作验收通过，训练/未见任务无泄漏。冻结1506文件哈希一致，已完成58次任务/种子与计划逐局一致；没有更改规模或启动额外评测。','',
 f"本轮累计训练{N*64}局，排除1组8局，保留{len(D['ec1'])}局。累计排除占比{100*report['exclusion_fraction']:.3f}%，未触及同轮>2组/累计>36组的停止阈值。",'',
 '前5次更新熵（精确健康值）：'+ '、'.join(f"第{k}段 {health[f'stage{k}']['entropy_mean']:.4f}" for k in [1,2,3])+'；均高于0.30。没有熵塌缩，训练日志的全部数值有限。第二次巩固前末5次熵约0.5536，巩固后前5次约0.5579，下降不符合简单的熵骤降解释。该熵是更新前token均值诊断，含padding，并非实际优化的轨迹加权熵项。','',
 '**诊断覆盖限制：**32个任务全部在训练池中；17个3×3、6个2×2、7个挖掘、2个战斗、0个熔炼。第一阶段EC很大的收益来自熔炼，这组诊断不能验证该收益是否复现，也不能回答未见任务是否提升。保留冻结任务清单，不临时加测。','',
 '当前可支持的判断：训练总体进度与上一种子相近；巩固的即时收益有明显波动，第二次出现GUI方向的不利更新。成功示范的SFT训练损失较低，并不保证闭环成功率单调上升；尚不能判定持久遗忘或EC失败。继续观察已安排的第3次巩固并严格执行停止规则，随后才由完整开发评测及同序列e4b确定可复现性。','',
 f"共享盘余量：{report['disk_free_TiB']:.2f} TiB。原始逐更新、逐对诊断和SFT类别表见本目录CSV；comparison.json保存完整计算结果。",'',
 '![EC1 progress](ec1_progress.png)']
(OUT/'report.md').write_text('\n'.join(md)+'\n')
print(json.dumps(dict(snapshot_PST=report['snapshot_PST'],N=N,models={k:{f:v for f,v in a.items() if not f.startswith('stage')} for k,a in ARM.items()},stages=STAGES,diagnostic_points=DIAG,second_sft_ci_pp=PAIRS['ec1_s2']['task_cluster_bootstrap95pp'],early_gui_proxies=proxy,disk_free_TiB=report['disk_free_TiB']),ensure_ascii=False))
