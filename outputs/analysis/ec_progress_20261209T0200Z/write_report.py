from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json

P=Path(__file__).resolve().parent;ROOT=P.parents[2]
D=json.loads((P/'analysis.json').read_text());M=json.loads((P/'development_metrics.json').read_text())
R=json.loads((P/'paired_two_sequence.json').read_text());L=json.loads((P/'live_status.json').read_text())
rows=[]
for m,ss in M['models'].items():
    for s,parts in ss.items():
        for g,a in {**parts['columns'],'benchmark_weighted':parts['benchmark_weighted']}.items():
            rows.append({'model':m,'suite':'development','split':s,'group':g,
                **{k:a[k] for k in ['tasks','episodes','ASR','task_SD','Steps_success_pooled','FT_task_equal','all8_success_task_equal','AUC_exact']},
                **{f'budget{k}':v for k,v in a['success_by_budget'].items()},'macro_ASR':parts['macro_ASR']})
with (P/'development_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=[]
for label,parts in [*D['development_comparisons'].items(),('two_run_mean',{s:R[s]['mean'] for s in ['unseen','trained']})]:
    for s,a in parts.items():
        rows.append({'comparison':label,'split':s,'base_ASR':a['weighted'][0],'method_ASR':a['weighted'][1],
            'gain_pp':100*(a['weighted'][1]-a['weighted'][0]),'ci95_lo_pp':100*a['weighted_ci95'][0],'ci95_hi_pp':100*a['weighted_ci95'][1]})
with (P/'paired_development_comparisons.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

lines=[]
def add(t=''):lines.append(t)
def section(t):add();add('## '+t);add()
def pc(x):return f'{100*x:.2f}'
def ci(x):return f'[{100*x[0]:+.2f}, {100*x[1]:+.2f}]'
def link(n,label=None):return f'[{label or n}]({P/n})'
def local(t):return datetime.fromisoformat(t).astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M:%S PST')
add('# e4b 完成、开发集两次复现与 e4bF 评测恢复')
add()
add(f"最新队列核验：{L['checked_at']}（洛杉矶）。本报告的正式开发集比较仅使用已完成的 e4、ec0、ec1、e4b；e4bF 部分进度仅用于监控。")
add()
add('最主要的新结论：开发集的两次训练复现门槛通过。未见任务上，EC 两次平均 77.17%，RL 两次平均 69.62%，差 +7.55 个百分点，任务聚类配对 95% 区间 [5.08,10.09]。这支持效果复现；周期巩固相对末次 SFT、额外计算和优化器重置的独立贡献仍待后续对照。')

section('当前进度与启动故障恢复')
add('| 阶段 | 状态 |')
add('|---|---|')
add('| e4b RL150 | 12 月 8 日 08:52 PST 完成，150 次更新 / 9,600 个计划训练槽位 |')
add('| e4bF 最后一次 SFT | 10:00 PST 完成，模型与数据验收通过 |')
add('| e4bF 64 局诊断 | 10:09 PST 完成，40/64 → 41/64，健康检查通过 |')
add('| e4b 开发集 | 13:44 PST 完成，2,392 个计划槽位，0 无效、0 重试 |')
add(f"| e4bF 开发集 | 原名称校验失败后已恢复；别名 ebf，最新 {L['completed_scheduled_slots']}/{L['scheduled']} 个槽位完成 |")
add('| e4b All | 等待 e4bF 开发集和规定分析结束后自动启动 |')
add('| e4c/e4L、ecL、其他评测 | 尚未启动，保留原规划顺序 |')
add()
add('原队列对评测名称长度的适配遗漏了 e4bF：冻结的 eval_clean.sh 为 Ray socket 路径限制要求名字不超过 3 个字符，而 e4bF 有 4 个字符。13:44:30 PST 在启动前校验失败，尚未运行任何 e4bF 正式评测局；原失败日志只有这条错误，未产生对应分块输出。模型训练和 SFT 均已成功。')
add()
add('按照此前继续实验的授权，新增独立恢复控制器，使用 ebf 作为 e4bF 的评测别名。模型路径、任务列表、种子、评测预算、重试与评分规则沿用冻结实现。原 STOP、日志及完成产物保留，没有重跑训练、SFT、64 局诊断或 e4b 开发集。已完成 e4b 的 2,392 局在 CPU 上重新核验覆盖、终态和初始化；恢复控制器共冻结 1,570 个输入文件。')
add()
add(f"当前控制器 PID {L['controller_pid']}，阶段 {L['phase']}，存活={L['controller_alive']}，STOP={L['STOP_requested']}；已检查 {L['valid_terminal_and_config_pairs_checked']} 个新完成评测局的终态和配置，当前无效局 {L['invalid']}、重试 {L['retries']}。共享盘余量 {L['free_TiB']:.2f} TiB。")
add()
add(f"当前状态见 [恢复队列]({ROOT/'outputs/rl_runs/_launch/ec_followup_resume_20261209/status.json'})；旧队列目录中的 resumed_by.json 指向此处。新的分析口径来自 [Claude 12 月 8 日说明]({ROOT/'docs/claude_notes_20261208.md'})，执行顺序仍按 12 月 7 日说明。")

section('开发集：两条训练序列的收益一致')
add('主表为按基准家族比例加权的 ASR。开发集包含 137 个当前 RL 训练池外任务、138 个池内任务，各 8 局。每模型执行 2,392 个计划评测槽位，其中 192 个非熔炼 probe 记录不进入主评分，最终评分为 275×8=2,200 局；四模型共同无效集合为空。池外仅指当前 RL 训练池，不表示预训练未见。')
add()
add('| 模型 | 未见任务 ASR | 训练任务 ASR |')
add('|---|---:|---:|')
for m in ['e4','ec0','e4b','ec1']:
    add(f"| {m} | {pc(M['models'][m]['unseen']['benchmark_weighted']['ASR'])}% | {pc(M['models'][m]['trained']['benchmark_weighted']['ASR'])}% |")
add(f"| RL 两次均值 | {pc(R['unseen']['mean']['weighted'][0])}% | {pc(R['trained']['mean']['weighted'][0])}% |")
add(f"| EC 两次均值 | {pc(R['unseen']['mean']['weighted'][1])}% | {pc(R['trained']['mean']['weighted'][1])}% |")
add()
add('| 配对比较 | 未见任务差（百分点）[95% 区间] | 训练任务差（百分点）[95% 区间] |')
add('|---|---:|---:|')
for label,key in [('ec0 − e4','ec0_minus_e4'),('ec1 − e4b','ec1_minus_e4b'),('e4b − e4','e4b_minus_e4'),('ec1 − ec0','ec1_minus_ec0')]:
    vals=[]
    for s in ['unseen','trained']:
        q=D['development_comparisons'][key][s];vals.append(f"{100*(q['weighted'][1]-q['weighted'][0]):+.2f} {ci(q['weighted_ci95'])}")
    add('| '+label+' | '+' | '.join(vals)+' |')
vals=[]
for s in ['unseen','trained']:
    q=R[s]['mean'];vals.append(f"{100*(q['weighted'][1]-q['weighted'][0]):+.2f} {ci(q['weighted_ci95'])}")
add('| EC 两次均值 − RL 两次均值 | '+' | '.join(vals)+' |')
add()
add('预设判断为“未见任务两次平均增益 ≥3 个百分点，且任务聚类区间下界 >0”；实际为 +7.55 [5.08,10.09]，confirmed=true。基线第二次点估计提高 1.76 个百分点，EC 第二次提高 1.87，因而配对收益依然接近：+7.49 与 +7.61。两种方法各自的运行间差异区间均包含零，不声称第二次训练本身显著更强。')
add()
add('统计沿用 analyze_seeds.mean_over 与 analyze_clean.compare，在共同无效掩码后计算每个任务/种子的两次训练均值；按家族分层、任务名聚类重采样 10,000 次。区间反映任务不确定性，不代表仅凭两次训练已经充分估计训练随机性。')

section('类别与效率：GUI 收益较稳定，采集和战斗仍有不确定性')
add('| 开发集未见类别 | ec0 − e4 | ec1 − e4b | 两次平均差 [95% 区间] |')
add('|---|---:|---:|---:|')
fams={'craft3x3':'3×3 合成','craft2x2':'2×2 合成','mine':'采集','kill':'战斗','smelt':'熔炼'}
for f,label in fams.items():
    a=D['development_comparisons']['ec0_minus_e4']['unseen']['families'][f]
    b=D['development_comparisons']['ec1_minus_e4b']['unseen']['families'][f];m=R['unseen']['mean']['families'][f]
    add(f"| {label} | {100*(a['b']-a['a']):+.2f} | {100*(b['b']-b['a']):+.2f} | {100*(m['b']-m['a']):+.2f} {ci(m['ci95'])} |")
add()
add('熔炼和两类合成在两条序列上均为正；两次平均的采集和战斗区间包含零，暂不作稳定类别提升结论。类别区间未做多重比较校正。这是新完成的开发集证据，不能直接套用前期训练中的类别差异。')
add()
add('| 未见任务指标 | e4b | ec1 |')
add('|---|---:|---:|')
for budget in [100,200,300,400,600]:
    vals=[M['models'][m]['unseen']['benchmark_weighted']['success_by_budget'][str(budget)] for m in ['e4b','ec1']]
    add(f"| {budget} 步内加权成功率 | {pc(vals[0])}% | {pc(vals[1])}% |")
for field,label in [('AUC_exact','0–600 步归一化曲线面积'),('FT_task_equal','至少成功一次的任务比例'),('all8_success_task_equal','8 局全部成功的任务比例'),('Steps_success_pooled','各自成功局平均步数')]:
    vals=[M['models'][m]['unseen']['benchmark_weighted'][field] for m in ['e4b','ec1']]
    vv=[(f'{v:.4f}' if field=='AUC_exact' else f'{v:.2f}' if field=='Steps_success_pooled' else pc(v)+'%') for v in vals]
    add('| '+label+' | '+' | '.join(vv)+' |')
add()
q=D['development_paired_steps']['ec1_minus_e4b']['unseen']
add(f"双方都成功的 {q['paired_success_episodes']} 局中，平均步数为 {q['paired_steps_base']:.2f}→{q['paired_steps_method']:.2f}，ec1 少 {abs(q['paired_steps_difference']):.2f} 步；未见任务逐任务胜/平/负为 61/55/21。各自成功集不同，不能用它们的成功局平均步数直接判定哪一个模型更快。FT 和全 8 局成功比例是任务等权，ASR 与预算曲线采用基准家族权重。")
add()
add(f"![开发集复现与预算曲线]({P/'development_results.png'})")

section('完整训练与末次 SFT')
add('e4b 完成 150 次更新、9,600 个训练槽位；3 个环境故障组整组排除后保留 9,576 局，训练成功率 67.68%。9,600 个请求配置与 ec1 对应，实际初始状态哈希有 755 处不同。完整训练帧验收已通过，诊断总量为 448 局。')
add()
add('| 更新窗口 | ec0 − e4（训练百分点） | ec1 − e4b（训练百分点） |')
add('|---|---:|---:|')
for start in range(1,151,25):
    rr=[r for r in D['training_paired_windows'] if r['start_update']==start]
    add(f"| {start}–{start+24}"+('（汇总排除）' if start==1 else '')+' | '+' | '.join(f"{100*r['difference']:+.2f}" for r in rr)+' |')
add()
add('按最新说明，训练合计排除巩固前的第 1 段。第 26–150 次的共同有效局均增益为序列 0 +5.65、序列 1 +2.57 个百分点；若固定基准家族权重、家族内任务名等权，则分别 +5.62 [4.18,7.10]、+2.35 [0.94,3.81]。此处明确列出两种训练汇总口径，均为在训练过程中变化的策略所采样的数据，不是最终评测或因果估计。')
add()
add('序列 1 后两段训练收益增至 +3.69、+5.06；最后 25 次 e4b/ec1 成功率为 69.81%/74.88%。最后 10 次 entropy 为 e4b 0.5156、ec1 0.4821，未显示 EC 特有的更高熵。该日志是更新前 token 均值诊断，包含框架 padding，不等于轨迹加权熵正则项。')
add()
add('e4bF 使用 213,194 个样本，覆盖 463 个任务，来自筛选后的 5,324 条成功轨迹；每任务最多 600 样本、新的优先。执行 1 epoch、3,331 次优化器更新，有效 batch 64，学习率 3e−6，最长实际序列 513，0 截断。平均训练 loss 0.5042，日志范围 0.4754–0.5340，梯度和 loss 均有限。')
add()
q=D['e4bF_diagnostic']
add(f"末次 SFT 前后的 64 局诊断为 40/64→41/64，即 +1.56 个百分点，任务聚类区间 {ci(q['ci95'])}。这不足以判断末次巩固收益，且诊断不包含熔炼；完整开发集正在运行。")
add()
add(f"![完整训练与诊断曲线]({P/'training_complete.png'})")
add()
add(f"![末次 SFT loss 与梯度]({P/'e4bF_sft.png'})")
add()
costs={n:json.loads((P/(n+'.done.json')).read_text()) for n in ['train_e4b','sft_e4bF','health_e4bF','eval_e4b']}
add('| 阶段 | 实测墙钟小时 | 分配 GPU 小时 |')
add('|---|---:|---:|')
for n,label in [('train_e4b','e4b RL + 训练诊断'),('sft_e4bF','e4bF SFT 完整进程'),('health_e4bF','e4bF 64 局诊断'),('eval_e4b','e4b 开发集评测')]:
    q=costs[n];add(f"| {label} | {q['wall_seconds']/3600:.3f} | {q['allocated_GPU_hours']:.3f} |")
add()
add('其中 SFT 内部报告的纯训练计算为 6.782 GPUh；完整进程分配为 7.409 GPUh，两者包括的加载/保存开销不同。训练与 SFT/诊断总分配约 184.393 GPUh，开发集评测单独记账。')

section('All 与仍待解决的归因问题')
add('当前没有新增 e4b All 成绩。已有 All 三类宏平均仍为 GROW 58.44%、e4 63.83%、ec0 68.95%、ec1 71.81%、EC 两次均值 70.38%；本次已确认 ec1 All 分析文件与上一快照一致。All 的三类等权宏平均与开发集的家族比例加权总分是不同指标。')
add()
add('开发集两次配对复现已经满足预设标准。还需要 e4bF − e4b、ec1 − e4bF 判断末次巩固和周期巩固的差异；e4c 判断等计算收益，重置优化器消融另按规划处理。当前不能将已有提升全部归因于周期巩固本身。')
add()
add('恢复队列接下来自动完成 e4bF 开发集→两次复现及末次 SFT 对照分析→e4b All；此控制器仍覆盖原计划第 1–2 步。e4c/e4L 与后续任务尚未启动。e4b 开发集实测约 3.58 小时，可作为 e4bF 吞吐参考，但不承诺完成时间，也不将部分评测分数外推为完整结果。')

section('可复核产物')
for n,label in [('development_metrics.csv','开发集 ASR/SD/Steps/预算/稳定性 CSV'),('paired_development_comparisons.csv','各次训练及两次均值配对比较 CSV'),
                ('training_paired_windows.csv','完整训练分段配对 CSV'),('e4bF_sft_curve.csv','末次 SFT 损失曲线 CSV'),
                ('paired_two_sequence.json','预设复现门槛与完整分类统计'),('analysis.json','完整分析和曲线数据'),
                ('development_results.pdf','开发集结果图 PDF'),('training_complete.pdf','完整训练图 PDF'),('e4bF_sft.pdf','末次 SFT 图 PDF'),
                ('live_status.json','恢复后的实时进度与首批验收'),('analyze_current.py','本次分析脚本'),('plot_results.py','绘图脚本')]:
    add('- '+link(n,label))
(P/'report.md').write_text('\n'.join(lines)+'\n')
print(P/'report.md')
