from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import shutil
import csv

P=Path(__file__).resolve().parent
A=json.loads((P/'analysis.json').read_text())
REL=json.loads((P/'relationships.json').read_text())
models=['GROW','e4','ec0']; groups=['collection','gui','combat']
names={'collection':'采集','gui':'GUI','combat':'战斗'}
lines=['# OpenHA All阶段结果：GROW/e4完成，ec0进行中','',
       f"固定分析快照：{A['client_time']}。每模型798条配置、788个不同任务名、每条3局；不含13个interact任务。",'',
       '**本轮正在评测第一训练序列的ec0，不是ec1。** GROW与e4均完成2394局，ec0快照完成'+str(A['audit']['ec0']['completed'])+'局。主结论只用完整类别；未完成GUI只做同任务/种子匹配的阶段分析。','',
       '## 1. 已完成的基线与论文数值','',
       '论文来源：[GROW Table 1](https://arxiv.org/html/2605.20246v2#S4.T1)。三栏宏平均是三类简单平均，论文行的59.0%由三栏自行计算。','',
       '| 模型 | 采集ASR±任务SD | GUI ASR±任务SD | 战斗ASR±任务SD | 三栏宏平均 |',
       '|---|---:|---:|---:|---:|',
       '|GROW论文|59.6±37.2|68.4±29.0|49.0±35.7|59.00|']
for m in ['GROW','e4']:
    cells=[m+'重测']
    for g in groups:
        s=A['full_base']['all']['groups'][g]['models'][m]
        cells.append(f"{100*s['ASR']:.2f}±{100*s['task_std']:.2f}")
    cells.append(f"{100*A['full_base']['all']['overall']['models'][m]['three_category_macro_ASR']:.2f}")
    lines.append('| '+' | '.join(cells)+' |')
lines += ['',
    'GROW相对论文：采集+1.95pp、GUI−5.65pp、战斗+2.02pp，宏平均−0.56pp。总体水平接近，但GUI确有偏低，不能用宏平均接近就声称每一栏已精确复现。原论文逐局种子、最终完整任务清单/重复项和Steps聚合未公开对齐，当前不能把5.65pp差距归因于某一个设置。实际重测和原文分别列示，不为贴分改协议。', '',
    'e4相对GROW重测：三栏宏平均+5.39pp，按类别分别重采样任务簇的95%区间[+2.11,+8.77]；GUI+9.12pp[+6.34,+11.88]。若采用全部798条记录等权，GROW=61.80%、e4=69.34%，差+7.54pp[+5.24,+9.83]；它与三栏宏平均权重不同，不能混用。','',
    '| 子类 | GROW | e4 | e4−GROW |','|---|---:|---:|---:|']
for f,n in [('mine','挖掘'),('craft3x3','3×3合成'),('craft2x2','2×2合成'),('smelt','熔炼'),('kill','击杀')]:
    r=REL['full_base_family'][f];a=r['models']['GROW']['ASR'];b=r['models']['e4']['ASR']
    lines.append(f'|{n}|{100*a:.2f}|{100*b:.2f}|{100*(b-a):+.2f}|')
lines += ['',
    'e4的主要增益来自3×3合成；熔炼下降11.43pp，区间[−23.81,+0.95]，方向与开发集上的短板一致，但单凭这35任务×3局不能把下降视为确定因果。', '',
    '## 2. EC已经完整跑完的类别','',
    '| 完整类别/子类 | 规模 | e4 | ec0 | ec0−e4及95%区间 |',
    '|---|---|---:|---:|---|']
for f,n in [('mine','采集'),('kill','战斗'),('smelt','熔炼（GUI子类）')]:
    r=A['full_completed_categories']['all'][f];s=r['statistics'];c=s['comparisons']['ec0_minus_e4'];lo,hi=c['ci95']
    lines.append(f"|{n}|{r['planned_episodes']//3}配置×3|{100*s['models']['e4']['ASR']:.2f}|{100*s['models']['ec0']['ASR']:.2f}|{100*c['ASR_difference']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]|")
lines += ['',
    '熔炼结果最明确：105个配对局里，57局从e4失败变为EC成功，4局反向；35个任务中29胜、3平、3负。按我们的RL训练池划分，未见17个任务21.57%→82.35%（16胜1平），训练过18个37.04%→77.78%。因此收益没有局限于训练过的任务。划分指当前506任务RL池，不是GROW论文的8个训练任务。','',
    '采集+1.20pp和战斗+4.76pp均为正，但任务簇区间跨0；目前可说方向正向，不能把小幅类别变化当作已确证提升。', '',
    '## 3. 成功频率、覆盖和效率之间的关系','',
    '| 类别 | 指标 | e4 | ec0 |','|---|---|---:|---:|']
for f,n in [('smelt','熔炼'),('kill','战斗'),('mine','采集')]:
    s=A['full_completed_categories']['all'][f]['statistics']
    for k,label in [('ASR','单局成功率'),('FT_record','3局至少成功一次的任务比例'),('all3_success_fraction','3局全部成功的任务比例')]:
        lines.append(f"|{n}|{label}|{100*s['models']['e4'][k]:.2f}%|{100*s['models']['ec0'][k]:.2f}%|")
    c=s['comparisons']['ec0_minus_e4']
    lines.append(f"|{n}|双方都成功的配对局平均步数（n={c['paired_success_episodes']}）|{c['paired_steps_base']:.2f}|{c['paired_steps_method']:.2f}|")
lines += ['',
    '熔炼既提高稳定性，也增加本次3次尝试内的成功覆盖：至少成功一次22/35→34/35，3局全成2/35→18/35。它不只是恢复GROW水平（GROW熔炼40.95%），EC达80%。400步预算下e4=6.67%、EC=49.52%；共同成功的27局平均484.30→395.19步，少89.11步。更高成功率同时伴随更快完成，和“减少流程失误/无效操作”的解释相容，但仅靠终态和步数尚不能区分具体是放料、燃料、等待还是取物环节。','',
    '战斗呈现不同形态：3局全成14/49→21/49，但至少成功一次39/49→37/49；更像部分任务做稳了，同时存在任务间得失。配对双方成功的68局少22.24步。它支持先前“稳定已会行为”的解释，但不支持“覆盖所有新任务都更好”。', '',
    '采集3局全成72/152→75/152，至少成功一次122/153→120/153，成功局快了；全成统计只纳入3局均有效的152条记录。不能把这些小变化都解释成新能力拓展。', '',
    '## 4. 部分GUI为何不能直接外推全All','',
    f"快照中三个模型均已完成全部3次重复的GUI记录共有{A['matched']['all']['groups']['gui']['models']['ec0']['records']}条。它们是队列前缀，不是随机抽样。以下只比较相同记录和种子：",'',
    '| GUI组成 | 已完成配置数 | GROW | e4 | ec0 |','|---|---:|---:|---:|---:|']
for f,n in [('craft3x3','3×3合成'),('craft2x2','2×2合成'),('smelt','熔炼')]:
    s=A['matched']['all']['families'][f]['models']
    lines.append(f"|{n}|{s['ec0']['records']}|{100*s['GROW']['ASR']:.2f}|{100*s['e4']['ASR']:.2f}|{100*s['ec0']['ASR']:.2f}|")
lines += ['',
    '这110条GUI记录的EC−e4为+21.52pp，其中约74.6%的净增益来自熔炼。当前熔炼占35/110=31.8%，完整GUI中只占35/596=5.9%。所以不能把“当前GUI增益21.5点”直接当成最后GUI或All增益。单独熔炼+50.48pp对完整GUI贡献约+2.96pp，对三栏宏平均贡献约+0.99pp；最终幅度还取决于大量尚未完成的合成任务。', '',
    '## 5. 与开发评测的联系及边界','',
    '| 子类 | 开发集任务数 | All不同任务名数 | 开发集外的任务数 |','|---|---:|---:|---:|']
for f,n in [('mine','挖掘'),('craft3x3','3×3合成'),('craft2x2','2×2合成'),('smelt','熔炼'),('kill','击杀')]:
    r=REL['development_task_overlap'][f];lines.append(f"|{n}|{r['dev_tasks']}|{r['All_unique_task_names']}|{r['All_names_outside_dev']}|")
lines += ['',
    '熔炼开发集已经包含全部35个任务。开发集e4=27.50%、ec0=75.00%，本次换评测种子、每任务3局得到29.52%和80.00%：强收益再次出现，主要验证跨评测种子的稳定性，不能说新增了35个未测任务。','',
    '开发集之外的93个挖掘任务，e4=62.72%、ec0=66.31%（+3.58pp，区间跨0）；新增9个战斗任务为62.96%→59.26%（−3.70pp，区间跨0）。目前不能宣称新任务上全面提升。All的大部分新增任务在合成，两类合计411个新任务名；剩余GUI结果对总体结论很重要。','',
    '## 6. 数据质量和运行状态','',
    'GROW/e4的16个完成文件哈希和计划哈希均通过；各模型已完成局的任务、种子、请求配置、终止原因与步数预算核对通过。当前唯一无效局为GROW的brewing_stand环境超时且整局重试仍失败，比较时三个模型共同剔除该局。e4和已完成EC均0重试/0无效，已完成局动作解析错误均0。全量EC结束后重新生成最终共同排除集合。','',
    'GROW实际耗时2.82小时八卡墙钟（22.57累计GPU小时），e4为2.29小时（18.33）。EC继续原计划，没有因普通波动暂停，没有调整任务表、种子或超参数。','',
    'Steps表采用成功局池化均值，原文精确聚合细节仍未完全对齐。ASR区间采用配对任务名簇bootstrap；部分GUI区间只描述已完成前缀，不能用于宣布完整评测结论。All每任务3局，只报告pass@1…3，不外推pass@8。','',
    f"快照共享盘余量：{A['disk_free_TiB']:.2f} TiB。",'',
    '![All进度与结果关系]('+str(P/'All_progress.png')+')','',
    '全部统计见[analysis.json]('+str(P/'analysis.json')+')；逐配置分数见[per_record_scores.csv]('+str(P/'per_record_scores.csv')+')；开发集关联见[relationships.json]('+str(P/'relationships.json')+')。']
(P/'report.md').write_text('\n'.join(lines)+'\n')

# Flat export for comparing every available scope without silently changing weights.
export=[]
for scope,tree in [('full_baselines',A['full_base']),('matched_partial',A['matched'])]:
    for split,values in tree.items():
        for group,block in [('overall',values['overall']),*values['groups'].items()]:
            for model,s in block['models'].items():
                row=dict(scope=scope,split=split,group=group,model=model)
                for key in ['records','unique_task_names','retained_episodes','ASR','task_std','Steps_success_pooled',
                            'FT_record','all3_success_fraction','normalized_AUC_0_600']:
                    row[key]=s[key]
                row.update({f'budget_{k}':v for k,v in s['success_by_budget'].items()})
                row.update({f'pass_at_{k}':v for k,v in s['pass_at_k'].items()})
                export.append(row)
with (P/'metrics.csv').open('w') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(export[0]));writer.writeheader();writer.writerows(export)
print(P/'report.md')
