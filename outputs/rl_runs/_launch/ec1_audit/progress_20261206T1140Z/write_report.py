from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json,re,shutil
P=Path(__file__).resolve().parent;ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');A=P.parent
D=json.loads((P/'comparison.json').read_text());O=json.loads((A.parent/'ec_audit/final_analysis/analysis.json').read_text())['official'];s=json.loads((A/'status.json').read_text());now=datetime.now(timezone.utc);free=shutil.disk_usage(ROOT).free/2**40
p=ROOT/'outputs/sft/ec1_s6/train.log'
with p.open('rb') as f:
 f.seek(max(0,p.stat().st_size-12000));tail=f.read().decode(errors='replace')
progress=re.findall(r'(\d+)/(\d+)\s*\[([^\]]+)\]',tail);last=progress[-1] if progress else None
base=O['scores']['e4']['unseen']['weighted_pass1'];old=O['scores']['ec0']['unseen']['weighted_pass1']
decision=dict(status='pending_formal_ec1_evaluation',threshold_gain_pp=3.0,e4_previous_unseen_weighted=base,indicative_ec1_minimum_if_valid_cohort_unchanged=base+.03,ec0_unseen_weighted=old,ec0_gain_pp=O['unseen_gain_pp'],ec0_ci95_pp=O['unseen_ci95_pp'],condition='ec1-e4 weighted unseen gain >=3pp; gate is continuation only, final replication requires sequence1 e4b and two-seed mean',not_a_gate_receipt=True)
(P/'decision_pending.json').write_text(json.dumps(decision,indent=2)+'\n')
latest=dict(time_PST=now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),phase=s['phase'],RL_updates=150,final_sft_progress=last,formal_gate_exists=(A/'continuation_gate.json').exists(),disk_TiB=free)
(P/'latest_status.json').write_text(json.dumps(latest,indent=2)+'\n')
md=['# EC1：150次RL结束，最终SFT与正式评测状态','',f"检查时间：{latest['time_PST']}（洛杉矶时间）。训练轨迹表截至全部150次更新。",'',
 f"**当前状态：{s['phase']}。** 150次RL已完成；第6次SFT仍在运行，日志最新进度{last[0]+'/'+last[1] if last else '见原始日志'}。完整EC最终权重尚未验收，最后一次64局健康诊断尚未完成。ec1正式开发评测和官方All均未开始。",'',
 '**继续门槛暂不能判定。** 手册第0节要求ec1相对e4的未见任务加权差至少+3个百分点。当前没有ec1正式分数，不从训练成功率或64局诊断代推。控制器将依次完成最后巩固、最终健康诊断、完整开发评测、analyze_clean和门槛判断；本次未启动后续All或其他实验。','',
 '## 最后两段与总体','', '| 指标 | ec0 | ec1 | e4 |','|---|---:|---:|---:|']
for k in [4,5,6]:
 rr={r['arm']:r for r in D['stages'] if r['stage']==k};md.append(f"|第{k}段训练成功率|{rr['ec0']['rate']:.2%}|{rr['ec1']['rate']:.2%}|{rr['e4']['rate']:.2%}|")
md.append('|全部150次训练成功率|'+'|'.join(f"{D['totals'][a]['rate']:.2%}" for a in ['ec0','ec1','e4'])+'|')
md+=['','ec1最后两段仍从73.31%升到74.88%，但弱于ec0的74.44%→77.81%；最后50次合计ec1=2371/3200=74.09%，ec0=2436/3200=76.13%，差−2.03个百分点。前100次ec1领先53个成功局，最后50次落后65局，最终累计只少12局（−0.125个百分点）。说明种子差异在训练阶段间重新分配，不能只挑一个窗口判断总体好坏。','',
 '五类任务比例的对称分解：最后50次差−2.031pp，其中类别构成项+0.026pp、类内差异项−2.057pp。因此“只是抽到更多困难大类”解释不了主要差距；类内差异主要来自3×3合成（贡献约−1.20pp）。但各类内部任务身份、重置种子和遇到任务的训练阶段仍不同，这不是模型能力或方法效果的因果分解。','',
 '| 第6段子类 | ec0成功/局数 | ec1成功/局数 |','|---|---:|---:|']
for fam in ['craft3x3','craft2x2','mine','kill','smelt']:
 rr={r['arm']:r for r in D['training_families'] if r['stage']==6 and r['family']==fam};a,b=rr['ec0'],rr['ec1'];md.append(f"|{fam}|{a['wins']}/{a['episodes']} ({a['rate']:.1%})|{b['wins']}/{b['episodes']} ({b['rate']:.1%})|")
md+=['','## 健康诊断：最后RL段有改善，但不是正式评测','', '| 节点 | ec0 | ec1 |','|---|---:|---:|',
 '|第5次SFT前→后|43→45|44→43|','|第6段RL前→后|45→45|43→51|','|第6次SFT前→后|45→47|51→待完成|','',
 '最后SFT之前的同一套64局诊断，ec1比ec0多6局，来自3×3合成27对24、2×2合成11对9、挖掘10对9、战斗均3。7对由ec0失败变ec1成功，1对反向；64对请求配置相同，9对实际观察状态签名不同。这个结果与训练段均值差异方向不同，表明小固定任务集合和不断变化的训练任务分布并不测量同一件事。','',
 '这套诊断只有32个训练任务×2局，没有未见任务和熔炼，也发生过同一初始模型29/64与33/64的波动，不能用51/64宣布达到门槛。第6次SFT后才是事先指定的最终模型，不能改用当前诊断较高的巩固前权重。','',
 '既往第二次SFT下降8局的预警未连续出现。第3/4/5次分别−1、+2、−1；连续大幅下降次数目前0。最终健康检查仍要执行，不能提前视作验收通过。','',
 '## 熵、数据覆盖与规模','',
 '第5段平均记录熵ec0=0.5073、ec1=0.4994；第6段为0.4700和0.4760，e4为0.4756。最后两段没有出现熵骤降或非有限数值。ec1六段前5次均值全部≥0.30（第5段0.511739，第6段0.472304）。记录熵是更新前token均值、含padding，不等于轨迹加权优化器熵项。','',
 '三组都是9600个计划训练局、1组8局排除、9592个有效局，覆盖全部506个任务。全程至少成功过一次的任务三组恰好都是461个，但成功局数e4=6237、ec0=6679、ec1=6667；这与成功频率提高、成功覆盖变化较小的第一阶段现象相容，仍需正式pass@k验证。','',
 'ec1巩固任务覆盖从第4次459个变成第6次461个；最终数据222035行，ec0为216177行。六次累计呈现样本ec1=880989，ec0=860180，仅多2.42%，不是独立采集样本数量。后两段主要在已覆盖任务上增加经验，新增成功任务很少。','',
 '最终SFT数据已通过验收：222035样本、461任务、5325条有入选样本的成功轨迹，最长序列512，零截断。六次数据验收均通过；全部150次9600条任务/种子和错误排除标记符合计划；冻结1506文件哈希未变。本次没有修改训练、样本配方、任务表或种子。','',
 '## 正式结果与继续条件','', '| 模型 | 未见任务加权成功率 | 相对e4 |','|---|---:|---:|',
 f"|e4|{base:.2%}|基准|",f"|ec0|{old:.2%}|+{O['unseen_gain_pp']:.2f}pp，95%区间[{O['unseen_ci95_pp'][0]:.2f}, {O['unseen_ci95_pp'][1]:.2f}]|",'|ec1|尚无正式结果|不能判定|','',
 f"若共同有效评测样本不变，ec1至少要达到{base+.03:.2%}才满足继续门槛；实际以共同无效样本剔除后analyze_clean重新计算的ec1−e4为准。>=+3pp继续下一步，<+3pp暂停等待判断。通过该门槛也仅决定继续；最终复现需同训练序列ec1−e4b和两次训练平均。",'',
 '开发评测为未见137+训练过138个任务，各8局，共2200个计分槽位；底层采集保留预定额外配置，按既定脚本执行，不临时缩减或补挑任务。此前ec0整套开发评测约3.58小时，e4约3.74小时；还需当前SFT余时、最终健康检查和模型启动时间，不能期待现在就有完整分数。','',
 f"共享盘可用{free:.2f} TiB。本次CPU分析和作图，未新增GPU实验。",'',f"![完整训练与待完成评测状态]({P/'ec1_training_complete.png'})"]
(P/'report.md').write_text('\n'.join(md)+'\n')
print(json.dumps(latest,ensure_ascii=False));print('indicative_minimum_percent',100*(base+.03))
