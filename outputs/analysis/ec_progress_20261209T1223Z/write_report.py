from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import json

P = Path(__file__).resolve().parent
ROOT = P.parents[2]
D = json.loads((P / 'analysis.json').read_text())
M = json.loads((P / 'development_metrics.json').read_text())
A = json.loads((P / 'All_analysis.json').read_text())
LABEL = D['labels']


def pct(x): return f'{100*x:.2f}'
def interval(value, ci): return f'{100*value:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]'
def local(s): return datetime.fromisoformat(s).astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M:%S PST')
def link(name, path): return f'[{name}]({path})'


lines = [
    '# e4bF 完整评测、e4b All 完成与配对分析', '',
    f"核验时间：{D['status']['checked_at']}（洛杉矶）。数据来自已完成结果；本轮仅做 CPU 核验、统计和绘图。", '',
    '**e4bF 开发集与 e4b All 均已正常完成。末次 SFT 能提高开发集成功率，周期 EC 方案仍进一步领先；完整 All 上两次 EC 对各自 RL 基线的收益也复现。**', '',
    '## 当前实验进度', '',
    '| 阶段 | 完成时间（洛杉矶） | 覆盖及状态 |', '|---|---|---|',
    f"| e4bF 开发集 | {local(D['status']['e4bF_development_completed'])} | 38/38 分块、2,392/2,392 槽位；0 无效、0 重试 |",
    f"| e4b All | {local(D['status']['e4b_All_completed'])} | 8/8 worker、2,394/2,394 槽位；0 无效、0 重试 |", '',
    '恢复控制器已到 updated_step2_complete，正常退出，无新增 STOP；检查时 8 张 GPU 的显存占用与利用率均为 0。第 2 步已结束，下一步是从 e4 第 150 次完整恢复状态，先保存达到 207.1988 累计 GPUh 的 e4c，再继续到 e4L250。该下一阶段尚未启动。e4bF 官方 All 未安排在本次队列，也没有其 All 成绩。', '',
    f"共享盘核验时剩余 **{D['status']['free_TiB']:.2f} TiB**。e4bF 开发集总耗时 {json.loads((P/'eval_ebf.done.json').read_text())['wall_seconds']/3600:.3f} 小时、29.374 分配 GPUh；e4b All 控制流程 2.412 小时、19.296 分配 GPUh（worker 主执行统计 2.405 小时、19.238 GPUh）。", '',
    '## 开发集：末次 SFT 与周期 EC', '',
    '主指标按基准家族比例加权。137 个 RL 池外任务、138 个池内任务，各 8 局，共 2,200 个评分位置；另外 192 个非熔炼 probe 属评分范围外。池外指当前 RL 训练池外，不表示预训练未见。三个模型均与 e4b 的任务/种子/请求配置一致。', '',
    '| 模型 | 池外加权 ASR | 池内加权 ASR |', '|---|---:|---:|',
]
for m in LABEL:
    lines.append(f"| {LABEL[m]} | {pct(M['models'][m]['unseen']['benchmark_weighted']['ASR'])}% | {pct(M['models'][m]['trained']['benchmark_weighted']['ASR'])}% |")
lines += ['', '| 配对比较 | 池外差（百分点）[95% CI] | 池内差（百分点）[95% CI] |', '|---|---:|---:|']
for key, name in [('ebf_minus_e4b', 'e4bF − e4b'), ('ec1_minus_ebf', 'ec1 − e4bF'), ('ec1_minus_e4b', 'ec1 − e4b')]:
    values = []
    for split in ['unseen', 'trained']:
        v = D['development_comparisons'][key][split]
        values.append(interval(v['weighted'][1]-v['weighted'][0], v['weighted_ci95']))
    lines.append('| ' + ' | '.join([name, *values]) + ' |')
lines += ['', '末次 SFT 的池外 +4.33 点与池内 +3.72 点区间均高于零；ec1 相对 e4bF 仍有 +3.28 / +5.50 点。此前 64 局诊断的 40→41 没有足够精度检出这些差异，诊断不能替代完整评测。', '',
    '**解释边界：这支持“完整周期 EC 方案优于单次末尾 SFT”。当前固定了训练任务序列和 9,600 局交互预算，但没有配平累计 SFT 更新/计算量，中间策略改变了采集轨迹，优化器重置也不同。因此不能把全部额外收益归因于巩固时机，也不能把 4.33/7.61 当作因果贡献比例。**', '',
    '## 类别：2×2 的末次 SFT 收益明确，熔炼有最大的额外 EC 优势', '',
    '| 池外类别 | e4b ASR | e4bF ASR | ec1 ASR | e4bF − e4b [95% CI] | ec1 − e4bF [95% CI] |', '|---|---:|---:|---:|---:|---:|']
for f, name in [('craft3x3','3×3 合成'),('craft2x2','2×2 合成'),('mine','采集'),('kill','战斗'),('smelt','熔炼')]:
    s = D['development_comparisons']['ebf_minus_e4b']['unseen']['families'][f]
    e = D['development_comparisons']['ec1_minus_ebf']['unseen']['families'][f]
    lines.append(f"| {name} | {pct(s['a'])}% | {pct(s['b'])}% | {pct(e['b'])}% | {interval(s['b']-s['a'],s['ci95'])} | {interval(e['b']-e['a'],e['ci95'])} |")
lines += ['', 'e4bF 在 2×2 合成上从 70% 达到 81%，与 ec1 相同；熔炼只从 33.09% 到 38.24%，ec1 为 66.91%，额外 +28.68 点 [19.12,38.24]。池内熔炼也有 +29.86 点 [20.14,39.58] 的额外 EC 优势。其余池外类别的 ec1−e4bF 区间跨零，类别区间未做多重比较校正。', '',
    '熔炼占基准权重 35/798，其 +28.68 点对池外总分贡献约 +1.26 点；3×3 的点估计贡献 +1.19 点，采集 +0.64，战斗 +0.19，2×2 为 0。类别效果最大的熔炼并不独自解释全部加权增益。', '',
    '## 成功预算曲线、可靠性与配对步数', '']
for split, title in [('unseen','池外'),('trained','池内')]:
    lines += [f'**{title}任务**', '', '| 指标 | e4b | e4bF | ec1 |', '|---|---:|---:|---:|']
    for budget in [100,200,300,400,600]:
        vals = [pct(M['models'][m][split]['benchmark_weighted']['success_by_budget'][str(budget)])+'%' for m in LABEL]
        lines.append('| ' + ' | '.join([f'{budget} 步内成功率', *vals]) + ' |')
    for field, label, fmt in [('AUC_exact','0–600 步归一化面积',lambda x:f'{x:.4f}'),
            ('FT_task_equal','至少成功一次的任务比例',lambda x:pct(x)+'%'),
            ('all8_success_task_equal','8 局全部成功的任务比例',lambda x:pct(x)+'%'),
            ('Steps_success_pooled','各自成功局平均步数',lambda x:f'{x:.2f}')]:
        lines.append('| ' + ' | '.join([label,*[fmt(M['models'][m][split]['benchmark_weighted'][field]) for m in LABEL]]) + ' |')
    lines.append('')
lines += ['成功预算曲线把失败局保留在分母中，能同时反映完成率与步数。三个模型在所列预算点均为 ec1 > e4bF > e4b；早期曲线接近，池内任务的额外 EC 优势在较大预算下尤其明显。FT 与全 8 局成功比例按任务等权；预算曲线采用基准家族权重。', '',
    '| 配对比较 | 范围 | 双方成功局数 | 基线→方法平均步数 | 步数差 | 逐任务胜/平/负 |', '|---|---|---:|---:|---:|---:|']
for key, name in [('ebf_minus_e4b','e4bF − e4b'),('ec1_minus_ebf','ec1 − e4bF'),('ec1_minus_e4b','ec1 − e4b')]:
    for split, title in [('unseen','池外'),('trained','池内')]:
        r = D['development_paired_steps'][key][split]; w = r['task_win_tie_loss']
        lines.append(f"| {name} | {title} | {r['paired_success_episodes']} | {r['paired_steps_base']:.2f} → {r['paired_steps_method']:.2f} | {r['paired_steps_difference']:+.2f} | {w.get('win',0)}/{w.get('tie',0)}/{w.get('loss',0)} |")
lines += ['', '各自成功局的集合不同，不能直接把更高的成功局平均步数解释为更慢。配对步数只描述双方都成功的子集，不能代表全部任务；这些步数差未给出显著性结论。', '',
    f'![开发集指标、类别区间和预算曲线]({P}/e4bF_development.png)', '',
    '## 开发集三栏表', '', '每格为 ASR ± 任务间标准差（%）/ 成功局平均步数；GUI 使用基准家族比例。标准差不是均值的置信区间。', '',
    '| 范围 / 模型 | 采集 | GUI | 战斗 | 三栏宏平均 |', '|---|---:|---:|---:|---:|']
for split, title in [('unseen','池外'),('trained','池内')]:
    for m in LABEL:
        r=M['models'][m][split]
        cells=[f'{title} / {LABEL[m]}']
        for g in ['Embodied','GUI','Combat']:
            s=r['columns'][g];cells.append(f"{pct(s['ASR'])} ± {pct(s['task_SD'])} / {s['Steps_success_pooled']:.2f}")
        lines.append('| '+' | '.join([*cells,pct(r['macro_ASR'])])+' |')
lines += ['', '## 官方 All：两次训练均值与个别配对', '',
    'All 保留原官方 798 条配置、788 个任务名，每配置 3 局，不含 13 个 interact 任务。10 条重复名称配置继续保留。历史 GROW 有 1 局最终环境无效，五模型统一剔除该位置，每模型评分 2,393 局；e4b 自身 0 无效、0 重试。', '',
    '每格为 ASR ± 配置间标准差（%）/ 成功局平均步数。主总分是采集/GUI/战斗三类等权宏平均；按配置总体 ASR 放附表。', '',
    '| 模型 | 采集 | GUI | 战斗 | 三类宏平均 |', '|---|---:|---:|---:|---:|']
all_csv=[]
for m in ['GROW','e4','ec0','e4b','ec1']:
    r=A['models'][m]['all'];cells=[m]
    for group in ['collection','gui','combat']:
        s=r['groups'][group]
        cells.append(f"{pct(s['ASR'])} ± {pct(s['task_std'])} / {s['Steps_success_pooled']:.1f}")
        all_csv.append(dict(model=m, group=group, ASR=s['ASR'], task_SD=s['task_std'],
            Steps_success_pooled=s['Steps_success_pooled'], FT_record=s['FT_record'],
            AUC_exact=s['normalized_AUC_0_600'], **{f'budget_{b}':v for b,v in s['success_by_budget'].items()}))
    lines.append('| '+' | '.join([*cells,pct(r['macro_ASR'])])+' |')
for m in ['RL','EC']:
    r=A['two_training_runs'][m];cells=[m+' 两次均值']
    for group in ['collection','gui','combat']:
        s=r[group];cells.append(f"{pct(s['ASR'])} ± {pct(s['task_std'])} / {s['Steps_success_pooled']:.1f}")
    lines.append('| '+' | '.join([*cells,pct(r['macro_ASR'])])+' |')
lines += ['', '| 配对比较 | All 宏平均差（百分点）[95% CI] | 按配置总体差 [95% CI] |', '|---|---:|---:|']
for key,name in [('ec0_minus_e4','ec0 − e4'),('ec1_minus_e4b','ec1 − e4b'),('ECmean_minus_RLmean','EC 两次均值 − RL 两次均值'),('e4b_minus_e4','e4b − e4'),('ec1_minus_ec0','ec1 − ec0')]:
    r=D['All_comparisons'][key]['all']
    lines.append('| '+' | '.join([name,*[interval(r[g]['difference'],r[g]['ci95']) for g in ['macro','overall']]])+' |')
lines += ['', '**All 上两组配对宏增益 +5.12 与 +5.34 点，两次平均 +5.23 [3.24,7.26]。** 补齐第二个 RL 基线后，应报告两次对两次的 70.38%−65.15%，不能继续把 EC 两次均值只与单个 e4 比较。开发集预设复现门槛仍为 +7.55 [5.08,10.09]，两套指标分别报告。', '',
    '两次平均的 All 类别收益：采集 +1.25 [−1.58,4.03]，GUI +7.97 [6.14,9.82]，战斗 +6.46 [1.70,11.56]。GUI 和战斗在完整 All 上有较明确提升，采集仍不确定。', '',
    '| All 三类宏平均预算曲线 | RL 两次均值 | EC 两次均值 |', '|---|---:|---:|']
for b in [100,200,300,400,600]:
    lines.append(f"| {b} 步 | {pct(D['All_curves']['RLmean']['macro'][b])}% | {pct(D['All_curves']['ECmean']['macro'][b])}% |")
lines += ['', 'All 中 ec1 与 e4b 均成功的 1,542 局，平均步数 149.36→149.85，差 +0.50 步，基本持平；逐任务胜/平/负为 204/470/114。不能把开发集的配对步数改善泛化成 All 上同样明显变快。', '',
    f'![All 两次训练的宏平均、类别增益与预算曲线]({P}/All_two_run_results.png)', '',
    '## 补充范围分析与统计边界', '',
    'All 的 RL 池外部分包含 289 条配置、282 个任务名；两次平均宏增益 +4.84 [2.23,7.52]。池内为 509 条配置、506 个任务名，宏增益 +5.51 [2.61,8.41]。', '',
    '不属于开发集的 513 个任务名（516 条配置）上，两次平均按配置总体增益 +4.72 [3.02,6.39]，但三类宏平均增益 +3.17 [−0.40,7.85] 的区间跨零。两种权重口径给出不同不确定性，不把这一子集描述为所有口径都已确认。该补充分析不是预设复现门槛。', '',
    '开发集区间按五个基准家族分层、任务名聚类重采样 10,000 次；All 宏区间按三类分层、任务名聚类，并保留同名多条官方配置的权重。两次均值先在配置内平均两次训练，再进行任务重采样。所有区间反映任务不确定性，不是训练随机性的置信区间；e4bF 目前仅一次训练。', '',
    '本轮重新核验三模型完整开发集的覆盖、终态和请求配置；e4bF/ec1 与 e4b 的实际初始状态哈希仍有 194/205 处不同，不能声称逐局实际初态完全相同。All 重验五模型共 11,970 条终态、40 份 worker 结果哈希及计划一致性；完成结果没有改写。', '',
    '## 产物', '']
for name,label in [('development_metrics.csv','开发集完整指标 CSV'),('development_budget_curves.csv','开发集逐步预算曲线 CSV'),('All_metrics.csv','All 三栏完整指标 CSV'),('All_budget_curves.csv','All 逐步预算曲线 CSV'),('All_macro_comparisons.csv','All 配对区间及子集比较 CSV'),('analysis.json','完整配对分析与审计'),('e4bF_development.pdf','开发集图 PDF'),('All_two_run_results.pdf','All 图 PDF')]:
    lines.append('- '+link(label,P/name))
lines += ['', '当前完成队列：'+link('status.json',ROOT/'outputs/rl_runs/_launch/ec_followup_resume_20261209/status.json'),
          'e4b All 完成报告：'+link('table.md',ROOT/'outputs/eval/ec_phase2_all/extensions/e4b/table.md'), '']
(P/'report.md').write_text('\n'.join(lines))
with (P/'All_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(all_csv[0]));w.writeheader();w.writerows(all_csv)
print(P/'report.md')
