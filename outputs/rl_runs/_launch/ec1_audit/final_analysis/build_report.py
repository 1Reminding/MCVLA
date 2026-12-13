from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json,csv,shutil
ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');P=Path(__file__).resolve().parent;A=P.parent
M=json.loads((P/'paper_metrics.json').read_text());R=json.loads((A/'analyze_ec1_vs_e4.json').read_text());C=json.loads((P/'ec1_vs_ec0.json').read_text());G=json.loads((A/'continuation_gate.json').read_text())
now=datetime.now(timezone.utc);free=shutil.disk_usage(ROOT).free/2**40
rows=[]
for name in M['models']:
 for split,split_data in M['models'][name].items():
  for group,metrics in [*split_data['columns'].items(),('weighted',split_data['benchmark_weighted'])]:
   rows.append(dict(model=name,split=split,group=group,ASR=metrics['ASR'],task_SD=metrics['task_SD'],Steps_success_pooled=metrics['Steps_success_pooled'],FT_task_equal=metrics['FT_task_equal'],all8_success=metrics['all8_success_task_equal'],AUC_exact=metrics['AUC_exact'],**{f'budget{b}':v for b,v in metrics['success_by_budget'].items()},**{f'pass{k}':v['value'] for k,v in metrics['pass_at_k'].items()}))
with (P/'all_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
md=['# EC1完成与第二阶段All启动','',f"报告时间：{now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat()}。",'',
 '**ec1训练与正式开发评测已完成，原定+3pp继续门槛通过。已按原顺序启动All：GROW→e4→ec0。** 每模型798条配置×3局=2394局，共7182局；不增加13个交互任务。八卡由独立All控制器管理，上一阶段队列未重启。','',
 '## 正式开发评测结果','', '| 模型 | 未见加权ASR | 训练过加权ASR |','|---|---:|---:|']
for model in ['e4','ec0','ec1']:
 vals=M['models'][model];md.append(f"|{model}|{vals['unseen']['benchmark_weighted']['ASR']:.2%}|{vals['trained']['benchmark_weighted']['ASR']:.2%}|")
md+=['','ec1−e4：未见+9.37pp，95%任务聚类区间[+6.46,+12.36]；训练过+9.52pp，区间[+6.45,+12.71]。ec1−ec0：未见+1.87pp[-0.51,+4.30]；训练过+2.70pp[-0.16,+5.60]。两个EC训练序列结果处于接近水平，均相对现有e4有较大增益。后续同序列e4b及两次训练平均仍按原队列完成。','',
 '开发集未见137任务×8=1096局、训练过138×8=1104局，共2200计分槽位；底层按既定配置执行2392局，0次重试、0无效局。与e4的2392条实际任务/种子/请求初始化配置验收通过。','',
 '## 三栏（开发集；不是官方All结果）','', '| 模型 | 划分 | Embodied ASR±任务SD / Steps | GUI ASR±任务SD / Steps | Combat ASR±任务SD / Steps | 三栏宏平均 |','|---|---|---|---|---|---|']
for model in ['e4','ec0','ec1']:
 for split in ['unseen','trained']:
  d=M['models'][model][split];values=[]
  for g in ['Embodied','GUI','Combat']:
   c=d['columns'][g];values.append(f"{100*c['ASR']:.2f}±{100*c['task_SD']:.2f} / {c['Steps_success_pooled']:.1f}")
  md.append(f"|{model}|{split}|"+'|'.join(values)+f"|{100*d['macro_ASR']:.2f}|")
md+=['','GUI均值与任务标准差均使用同一套基准子类权重。Steps为成功局汇总平均，不能与未经核实的官方Steps口径混用；All执行保留逐局数据以便按核实口径重算。','',
 '## 结果现象','',
 '1. 熔炼的大幅收益在第二次EC中仍出现：未见e4=21.32%、ec0=69.85%、ec1=66.91%；训练过33.33%→79.86%/77.78%。未见3×3合成为75.28%→81.11%/83.33%，2×2为71.00%→80.50%/81.00%。不是只有一次训练或一个GUI子类有收益。','',
 '2. 单局可靠性增益大于多次尝试覆盖增益：未见加权pass@1为68.74%→76.23%/78.11%，pass@8为88.37%→90.89%/91.95%。ec1未见任务8局全部成功比例39.42%，高于e4的32.85%；训练过对应32.61%与19.57%。FT、pass@k、预算曲线及全部8局成功比例采用明确不同权重，见CSV/JSON，不相互混称。','',
 '3. 配对成功局执行更快：ec1与e4都成功的614个未见局，平均步数163.77→143.35，少20.42步；577个训练过局190.34→164.91，少25.44步。直接比较各自成功局的均值会混入新增成功难局，故这组配对数据更适合描述执行效率。','',
 '4. 最后50次训练成功率ec1低于ec0约2.03pp，最终小诊断51→44下降7局，但正式开发分数高于ec0。小诊断仅32个训练任务、无熔炼，不能由单次波动替代预设正式门槛。第6次下降未与第5次构成连续两次，按冻结规则完成训练和评测是正确执行；不临时改模型或任务。','',
 '## 规模与成本','',
 '训练150×64=9600局，1组8局因环境错误整体排除，保留9592局；所有任务/种子匹配训练序列1。六次SFT最终222035样本/461任务，最长512；各次均零截断、提示词/图像/标签验收通过。最终SFT损失0.40006。','',
 'ec1训练+巩固+诊断合计210.49累计GPU小时，对比ec0的207.20，多约1.59%；ec1正式开发评测29.11累计GPU小时（约3.64小时八卡墙钟）。成本按实测记账，未额外采集训练局。','',
 '## 已执行的后续步骤','',
 'All控制器：`outputs/eval/ec_phase2_all/control/launch.json`。启动于2026-12-07 04:03 UTC（洛杉矶12月6日20:03）。GROW→e4→ec0顺序执行；每模型798配置、788不同任务名、3局/配置，种子配对，600环境动作步，默认重生后继续，出环境错误完整重跑一次，最终无效条目在模型间共同剔除。','',
 'All采用已锁定公开GROW推理设置（单图、4动作块、温度1、top_p0.99、输出上限1024）；开发集原设置保持不变。CPU准备与报告指标验收通过，未加入临时实验。后续队列仍为e4r→ecL到250→e4c/e4L→e4b/e4bF→其他官方评测；机制消融仍待原定确认。','',
 f"共享盘余量：{free:.2f} TiB。",'',
 f"完整analyze_clean输出：[ec1 vs e4]({A/'analyze_ec1_vs_e4.log'})；[ec1 vs ec0]({P/'ec1_vs_ec0.log'})。全部规定指标见[CSV]({P/'all_metrics.csv'})和[JSON]({P/'paper_metrics.json'})。",'',f"![最终开发结果]({P/'final_results.png'})"]
(P/'report.md').write_text('\n'.join(md)+'\n')
print(str(P/'report.md'))
