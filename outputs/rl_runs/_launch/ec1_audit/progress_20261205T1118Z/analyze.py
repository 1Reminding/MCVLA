"""Frozen 14-update descriptive comparison; never starts training or evaluation."""
from pathlib import Path
import sys,json,statistics as S,collections as C,csv,datetime,shutil
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');OUT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log
import run_ec1_pipeline as checks
N=14; meta=json.load(open(ROOT/'configs/atlas_meta.json'));cat,pool=meta['category'],meta['pool_sizes']
D={};M={};V={};stats={}
for name,exp in [('ec0','ec0s1'),('ec1','ec1s1'),('e4','e4')]:
 metrics,_=parse_log(ROOT/f'outputs/rl_runs/{exp}/train.log',exp)
 M[name]=[r for r in metrics if r['local_step']<=N]
 assert len(M[name])==N
 allrows=[json.loads(line) for line in open(ROOT/f'outputs/rl_runs/{exp}/episodes.jsonl')]
 raw=[r for r in allrows if r['split']=='train' and r['round']<N]
 D[name]=[r for r in raw if not r.get('excluded_from_update')]
 V[name]={(r['task'],r['seed']):r for r in allrows if r['split']=='val' and r['call']==1}
 families={}
 for f in pool:
  rows=[r for r in D[name] if cat[r['task']]==f]
  families[f]=dict(episodes=len(rows),wins=sum(bool(r['won']) for r in rows),
    success_rate=S.mean(r['won'] for r in rows),tasks=len(set(r['task'] for r in rows)))
 recent=[r for r in D[name] if r['round']>=N-5]
 by_task=C.defaultdict(list)
 for r in D[name]:by_task[r['task']].append(r['won'])
 stats[name]=dict(raw_episodes=len(raw),valid_episodes=len(D[name]),wins=sum(bool(r['won']) for r in D[name]),
  success_rate=S.mean(r['won'] for r in D[name]),task_equal_rate=S.mean(map(S.mean,by_task.values())),
  recent5_success_rate=S.mean(r['won'] for r in recent),entropy_mean=S.mean(r['entropy_token_mean'] for r in M[name]),
  entropy_recent5=S.mean(r['entropy_token_mean'] for r in M[name][-5:]),
  grad_norm_range=[min(r['grad_norm'] for r in M[name]),max(r['grad_norm'] for r in M[name])],
  initial_validation_wins=sum(bool(r['won']) for r in V[name].values()),initial_validation_slots=len(V[name]),
  mean_update_seconds=S.mean(r['step_seconds'] for r in M[name]),unique_tasks=len(by_task),families=families,
  category_standardized_rate=sum(pool[f]*families[f]['success_rate'] for f in pool)/sum(pool.values()))
 with (OUT/f'{name}_updates.csv').open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=['step','wins','valid','success_rate','entropy','grad_norm','step_seconds'])
  writer.writeheader()
  for m in M[name]:
   rows=[r for r in D[name] if r['round']==m['local_step']-1]
   writer.writerow(dict(step=m['local_step'],wins=sum(bool(r['won']) for r in rows),valid=len(rows),
    success_rate=S.mean(r['won'] for r in rows),entropy=m['entropy_token_mean'],grad_norm=m['grad_norm'],step_seconds=m['step_seconds']))
exclude=[json.loads(x) for x in open(ROOT/'outputs/rl_runs/_launch/ec1_audit/ec1_infra_groups.jsonl')]
training=[r for r in allrows if False]  # read ec1 explicitly; e4 is last above
training=[json.loads(x) for x in open(ROOT/'outputs/rl_runs/ec1s1/episodes.jsonl')]
training=[r for r in training if r['split']=='train' and r['round']<N]
checks.validate_rows(training,checks.expected(0,N),{(r['round'],r['group_id']) for r in exclude},1)
common=set(r['task'] for r in D['ec0'])&set(r['task'] for r in D['ec1'])
common_stats={}
for model in D:
 by_task=C.defaultdict(list)
 for r in D[model]:
  if r['task'] in common:by_task[r['task']].append(r['won'])
 common_stats[model]=dict(tasks=len(by_task),episodes=sum(map(len,by_task.values())),task_equal_rate=S.mean(map(S.mean,by_task.values())))
x,y=V['ec0'],V['ec1'];assert x.keys()==y.keys()
initial=dict(pairs=len(x),requested_config_mismatches=sum(x[k]['task_config_sha256']!=y[k]['task_config_sha256'] for k in x),
 observed_state_mismatches=[dict(task=k[0],seed=k[1],old=x[k]['initial_state'],new=y[k]['initial_state']) for k in x if x[k]['initial_state_sha256']!=y[k]['initial_state_sha256']],
 both_success=sum(x[k]['won'] and y[k]['won'] for k in x),old_only=sum(x[k]['won'] and not y[k]['won'] for k in x),
 new_only=sum(not x[k]['won'] and y[k]['won'] for k in x),both_fail=sum(not x[k]['won'] and not y[k]['won'] for k in x))
health={m:json.load(open(ROOT/f'outputs/rl_runs/_launch/{d}/ec_health/stage1_first5.json'))
        for m,d in [('ec0','ec_audit'),('ec1','ec1_audit')]}
# Symmetric exact decomposition of unweighted training episode means by family.
composition=within=0
for f in pool:
 a,b=stats['ec0'],stats['ec1'];wa=a['families'][f]['episodes']/a['valid_episodes'];wb=b['families'][f]['episodes']/b['valid_episodes']
 pa,pb=a['families'][f]['success_rate'],b['families'][f]['success_rate']
 composition+=(wb-wa)*(pa+pb)/2;within+=(pb-pa)*(wa+wb)/2
assert abs(composition+within-(stats['ec1']['success_rate']-stats['ec0']['success_rate']))<1e-12
report=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),updates=N,stage=1,completed_consolidations=0,
 models=stats,matched_task_subset=common_stats,initial_validation_pairing=initial,health=health,
 exclusions=exclude,exclusion_rate=len(exclude)/(8*N),schedule_mismatches=0,
 descriptive_decomposition=dict(category_composition_pp=100*composition,within_family_pp=100*within),
 interpretation='Descriptive early online training; different tasks/reset seeds, neither matched evaluation nor EC-effect estimate.',
 disk_free_TiB=shutil.disk_usage(ROOT).free/2**40)
(OUT/'comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
md=['# ec1 与 ec0 的前14次更新核对','',f"快照UTC：{report['utc']}。当前仍在第1段，尚未巩固。此表是训练轨迹统计，不是正式开发集分数。",'',
 '| 指标 | ec0（序列0） | ec1（序列1） |','|---|---:|---:|']
a,b=stats['ec0'],stats['ec1']
for title,key,scale in [('有效训练局数','valid_episodes',1),('成功局数','wins',1),('累计成功率%','success_rate',100),('最近5次更新成功率%','recent5_success_rate',100),('统一基准类别比例后的描述性成功率%','category_standardized_rate',100),('平均记录熵','entropy_mean',1),('最近5次更新平均记录熵','entropy_recent5',1)]:
 md.append(f'|{title}|{a[key]*scale:.3f}|{b[key]*scale:.3f}|')
md+=['','类别分解；两次训练选到的具体任务不同，不能作为类别能力变化结论。','',
 '| 子类 | ec0 成功/有效局 | ec1 成功/有效局 | ec0 成功率 | ec1 成功率 |','|---|---:|---:|---:|---:|']
for f in pool:
 x,y=a['families'][f],b['families'][f]
 md.append(f"|{f}|{x['wins']}/{x['episodes']}|{y['wins']}/{y['episodes']}|{100*x['success_rate']:.1f}%|{100*y['success_rate']:.1f}%|")
md+=['',f"前14次分别覆盖{a['unique_tasks']}和{b['unique_tasks']}个有效任务，仅{len(common)}个重合。相同步数不是相同任务/种子的配对评测。",'',
 '同一发布GROW模型在训练前的64局固定诊断中，ec0成功29局、ec1成功33局；12局从失败变成功，8局反向变化。64个请求初始化配置哈希全相同，3局观察到的实体/状态签名不同。这说明小规模诊断存在采样和环境波动，不能把初始净增加4局当成训练收益。','',
 f"熵前5次精确均值：ec0={health['ec0']['entropy_mean']:.6f}、ec1={health['ec1']['entropy_mean']:.6f}；阈值0.30，已通过。记录熵是更新前token均值，含框架padding，不等于轨迹加权的优化器熵项。",'',
 'ec1第7次更新（round6）的mine_block:cyan_bed，seed1600028：6个进程先发生环境通信超时，随后错误回退路径报dtype转换异常。整个8局组已排除，重建进程，未计入训练成功率或巩固池。累计1组/112组=0.893%；同次>2组、累计>36组的停止线均未触及。未改代码或任务表。','',
 '当前没有种子明显恶化或训练崩溃迹象，也没有证明新序列效果更好。首次巩固前后同一固定诊断、150次更新后的2200局开发评测和后续同序列e4b，才依次提供更可解释的证据。','',
 f"共享盘余量{report['disk_free_TiB']:.2f}TiB。详细逐更新数据见同目录CSV。"]
(OUT/'report.md').write_text('\n'.join(md)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('health','initial_validation_pairing','exclusions')},ensure_ascii=False))
