from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json

P=Path(__file__).resolve().parent
D=json.loads((P/'analysis.json').read_text())
L=json.loads((P/'live_status.json').read_text())
E=json.loads((P/'ec1_all_complete.json').read_text())
ROOT=P.parents[2]
lines=[]
def add(x=''):lines.append(x)
def pct(x):return f'{100*x:.2f}'
def ci(x):return f'[{100*x[0]:+.2f}, {100*x[1]:+.2f}]'
def link(file,label=None):return f'[{label or file}]({P/file})'

add('# ec1 All 与 ec0 比较、e4b/e4bF 队列进度')
add()
add(f"状态核验时间：{L['checked_at']}（洛杉矶）；训练曲线固定快照：{D['snapshot']['checked_at']}，截至第 49 次更新。")
add()
add('ec1 All 已完成。ec1 的三类宏平均为 71.81%，ec0 为 68.95%，差 +2.86 个百分点；95% 配对区间为 [−0.04, +5.74]，尚不足以认定 ec1 稳定优于 ec0。相对 e4，ec0/ec1 均有提升；两次 EC 对两次基线的最终复现判定仍待 e4b。')
add()
add(f"e4b 当前已完成 {L['status']['completed_local_updates']}/150 次更新，检查点 {L['checkpoint']} 已保存；e4bF 尚未启动，正在等待 e4b 完成。控制进程与子训练进程均存活，未触发停止标记。")
add()
add('## All 主表')
add()
add('每格为 ASR（%）±任务间标准差 / 成功局平均环境动作步数。三类宏平均对采集、GUI、战斗各赋 1/3 权重。任务间标准差不是置信区间，也不是两次训练之间的标准差。')
add()
add('| 模型 | 采集（153 条） | GUI（596 条） | 战斗（49 条） | 三类宏平均（%） | 按配置总体（%） |')
add('|---|---:|---:|---:|---:|---:|')
for m in ['GROW','e4','ec0','ec1']:
    a=D['All_metrics']['models'][m]['all']
    cells=[f"{pct(a['groups'][g]['ASR'])} ± {pct(a['groups'][g]['task_std'])} / {a['groups'][g]['Steps_success_pooled']:.1f}" for g in ['collection','gui','combat']]
    add('| '+m+' | '+' | '.join(cells)+f" | {pct(a['macro_ASR'])} | {pct(a['overall']['ASR'])} |")
a=D['All_metrics']['two_training_runs']['EC']
cells=[f"{pct(a[g]['ASR'])} ± {pct(a[g]['task_std'])} / {a[g]['Steps_success_pooled']:.1f}" for g in ['collection','gui','combat']]
weighted=sum(D['All_metrics']['models'][m]['all']['overall']['ASR'] for m in ['ec0','ec1'])/2
add('| EC 两次均值 | '+' | '.join(cells)+f" | {pct(a['macro_ASR'])} | {pct(weighted)} |")
add()
add('EC 均值行先对每条配置的两次训练 ASR 求平均，再计算任务间标准差；Steps 合并两次的成功局。它不会把 6 次评测当成 6 次独立训练。')
add()
add('## ec1 与 ec0 的差异')
add()
add('| 比较口径 | ec1 − ec0（百分点） | 95% 配对 bootstrap 区间 |')
add('|---|---:|---:|')
q=D['macro_comparisons']['ec1_minus_ec0'];add(f"| 三类宏平均 | {100*q['difference']:+.2f} | {ci(q['ci95'])} |")
for key,label in [('all','按配置总体'),('trained','当前 RL 训练池内'),('unseen','当前 RL 训练池外')]:
    q=D['ec1_vs_ec0'][key];add(f"| {label} | {100*q['ASR_difference']:+.2f} | {ci(q['ci95'])} |")
add()
add('按任务名聚类进行 10,000 次配对重采样，保留官方重复配置权重；宏平均额外按三大类分层。区间描述评测任务不确定性，不涵盖训练随机性。下列类别区间未做多重比较校正。')
add()
add('| 子类别 | ec0（%） | ec1（%） | 差（百分点） | 95% 区间 |')
add('|---|---:|---:|---:|---:|')
for f,label in [('mine','采集'),('craft3x3','3×3 合成'),('craft2x2','2×2 合成'),('smelt','熔炼'),('kill','战斗')]:
    q=D['families'][f];c=q['ec1_minus_ec0'];add(f"| {label} | {pct(q['scores']['ec0']['ASR'])} | {pct(q['scores']['ec1']['ASR'])} | {100*c['ASR_difference']:+.2f} | {ci(c['ci95'])} |")
add()
add('GUI 总分基本持平（+0.06 个百分点），内部存在 3×3 合成上升、2×2 合成和熔炼下降的抵消。训练池外的按配置总体从 84.37% 降到 82.70%，但三类宏平均从 75.62% 升到 76.54%：池外 GUI 从 88.53% 降到 84.96%，采集和战斗上升，而 GUI 占池外配置的 215/289。因此不能将 ec1 概括为各方面都更强。这里的“池外”只指当前 RL 任务池，不能推断为预训练未见任务。')
add()
add('## 步数、预算与稳定性')
add()
add('| 指标 | ec0 | ec1 |')
add('|---|---:|---:|')
for key,label in [('Steps_success_pooled','所有成功局平均步数'),('FT_record','至少成功一次的配置比例（%）'),('normalized_AUC_0_600','0–600 步归一化成功曲线面积')]:
    vals=[D['All_metrics']['models'][m]['all']['overall'][key] for m in ['ec0','ec1']]
    formatted=[pct(v) if key=='FT_record' else (f'{v:.4f}' if 'AUC' in key else f'{v:.2f}') for v in vals]
    add(f"| {label} | {' | '.join(formatted)} |")
add(f"| 三局全部成功的配置比例（%，797 条完整配置） | {pct(D['reliability']['ec0']['all3_fraction'])} | {pct(D['reliability']['ec1']['all3_fraction'])} |")
for b in [100,200,300,400,600]:
    vals=[D['All_metrics']['models'][m]['all']['overall']['success_by_budget'][str(b)] for m in ['ec0','ec1']]
    add(f"| {b} 步内成功率（%） | {' | '.join(pct(v) for v in vals)} |")
add()
q=D['ec1_vs_ec0']['all']
add(f"在两者都成功的 {q['paired_success_episodes']} 个同位置评测中，ec0/ec1 平均步数为 {q['paired_steps_base']:.2f}/{q['paired_steps_method']:.2f}，相差 {q['paired_steps_difference']:.2f} 步；整体速度没有明显变化。ec1 的预算曲线优势主要出现在约 300–600 步。各自成功集上的采集步数从 107.1 增至 112.9，与采集 ASR 提高同时出现，不能直接解读为动作效率退化。")
add()
add('配对局结果：两者都成功 1,621；都失败 305；ec1 成功/ec0 失败 248；ec0 成功/ec1 失败 219。按 788 个任务名汇总，ec1 胜/平/负为 163/483/142。')
add()
add(f"![All 结果与预算曲线]({P/'All_results.png'})")
add()
add('## 结果之间的关系与尚待验证的部分')
add()
add('e4 是连续 RL150；ec0/ec1 是两次独立的周期巩固训练；e4b 是与 ec1 任务/种子序列相配的第二次连续 RL150 基线；e4bF 在 e4b 结束后仅做一次成功轨迹 SFT，用来比较“周期巩固”与“最后巩固一次”。')
add()
add('| 对比 | 三类宏平均差（百分点） | 95% 配对区间 |')
add('|---|---:|---:|')
for k,label in [('ec0_minus_e4','ec0 − e4'),('ec1_minus_e4','ec1 − e4'),('EC_mean_minus_e4','EC 两次均值 − 单次 e4')]:
    q=D['macro_comparisons'][k];add(f"| {label} | {100*q['difference']:+.2f} | {ci(q['ci95'])} |")
add()
add('EC 相对现有 e4 的效果方向一致，但目前不能完成“两次 EC 对两次 RL 基线”的最终复现判定，也不能把增益归因于周期巩固机制。e4bF、等计算 e4c 和后续重置优化器消融分别解决不同的归因问题。')
add()
add('## e4b/e4bF 进度与健康')
add()
completed=datetime.fromisoformat(E['utc']).astimezone(ZoneInfo('America/Los_Angeles'))
add(f"ec1 All 于 {completed:%Y-%m-%d %H:%M:%S %Z} 完成，共 2,394 局；用时 {E['wall_seconds']/3600:.2f} 小时，分配 GPU 时长 {E['allocated_GPU_hours']:.2f} GPUh。e4b 于同日 10:54 PST 自动启动。")
add()
add(f"截至 {datetime.fromisoformat(L['checked_at']):%H:%M %Z}，e4b 已完成 {L['status']['completed_local_updates']}/150 次更新（{L['status']['completed_local_updates']/1.5:.1f}%），检查点为 {L['checkpoint']}。第 50 次更新训练成功率为 76.6%，token entropy 为 0.548。单批成功率易受当批任务影响，不用它预测最终 All 成绩。")
add()
p=D['e4b_progress']
add('在固定到第 49 次更新的快照中：')
add()
add(f"- 已提交 {p['included_updated_training_slots']:,} 个训练槽位，排除 1 个 8 局故障组后保留 {p['retained_updated_slots']:,} 局；保留局训练成功率 {pct(p['training_success_retained'])}%。最近 10 次更新平均成功率 66.41%，平均 entropy 0.5762。")
add('- 前两个 25-update 窗口的首 5 次平均 entropy 为 0.5676/0.5762，均高于既定 0.30 阈值。连续 e4b 没有中途重置优化器。')
add('- 唯一故障组位于第 7 次更新、group 7、mine_block:cyan_bed，出现环境 dtype 转换异常；8 个同组槽位整组排除，未发现后续新增故障组。')
add(f"- {p['compared_configurations']:,} 个已提交槽位与 ec1 的任务、种子、请求配置全部对应；{p['observed_state_mismatches']} 个实际初始画面哈希不同，因此仅声称配置与种子配对。")
add(f"- {p['frame_metadata_validated']:,} 个保留槽位的帧元数据全部核对通过，抽查 {p['sampled_image_files_present']} 张起始/中间/末尾图像均存在。当前 e4bF 数据前置条件正常；训练结束时队列还会执行完整验收。")
add(f"- {L['frozen_files_checked']:,} 个冻结文件指纹全部一致；控制进程与训练子进程身份校验通过，无 STOP_REQUESTED。")
add()
add('| 相同任务/种子窗口 | 有效配对训练局 | e4b 成功率（%） | ec1 成功率（%） |')
add('|---|---:|---:|---:|')
for w in p['paired_training_windows']:
    add(f"| 更新 {w['start_update']}–{w['end_update']} | {w['paired_valid_episodes']} | {pct(w['e4b_success'])} | {pct(w['ec1_success'])} |")
add()
add('前期训练曲线接近；这是各自策略采样的训练数据描述，不是留出评测，也不是因果估计。固定 64 槽位诊断上，e4b 起始为 37/64、第 25 次为 35/64；这个小样本诊断覆盖训练池任务，不能当作开发集或 All 的退化证据。')
add()
add(f"![训练曲线与诊断]({P/'training_progress.png'})")
add()
add('后续自动顺序为 e4b RL150 → e4bF 最后一次 SFT → e4bF 64 槽位诊断 → e4b/e4bF 开发集评测 → 两次训练的配对统计 → e4b All。e4bF 尚无结果，属于正常依赖等待。')
add()
add(f"按快照中近期速度，剩余 RL 约 {p['estimated_RL_hours_remaining_from_recent_updates']:.1f} 小时；按已耗时含开销估算约 {p['estimated_RL_hours_remaining_including_elapsed_overhead']:.1f} 小时，即洛杉矶时间 12 月 8 日上午附近。该估算只含 RL，不含合并检查点、SFT、诊断和后续评测，受吞吐与环境开销影响。")
add()
add(f"当前队列自动覆盖 Claude 最新计划的第 1–2 步；后面的 e4c/e4L、ecL 等尚未启动。最新规划见 [Claude 说明]({ROOT/'docs/claude_notes_20261207.md'})。本次仅进行 CPU 读取、复核和出图，未改变运行中的训练。")
add()
add('## 数据口径与可复核产物')
add()
add('官方 All 共 798 条配置、788 个任务名，保留 10 条官方重复记录，不含 13 个交互任务。每配置 3 局，最多 600 个环境动作。GROW 有 1 局最终环境故障，对四个模型取相同位置的共同排除；每模型保留 2,393 局。ec1 无重试、无无效局、无无效动作调用。复算核验了 32 个 worker 结果文件哈希及 9,576 条终态记录，重现了既存指标。')
add()
add('主表按配置先求局平均再聚合；三类宏平均消除 GUI 占 74.7% 配置的影响。Steps 仅对成功局取平均，容易受成功集合变化影响，因此另报告共同成功局步数。FT 为至少一次成功的配置比例，其中 1 条仅有 2 个有效试验；三局全成功率仅使用 797 条完整配置。没有从 3 次重复外推 pass@8。')
add()
for f,label in [('All_metrics.csv','各模型、训练池划分、三类及总体指标 CSV'),('per_record.csv','798 条配置逐条结果 CSV'),('analysis.json','完整统计、区间与曲线数据 JSON'),('live_status.json','最新进程、检查点与冻结文件核验'),('All_results.pdf','All 图 PDF'),('training_progress.pdf','训练图 PDF'),('analyze.py','可复算分析脚本'),('plot_results.py','可复算绘图脚本')]:
    add('- '+link(f,label))
for m in ['e4','ec0','ec1','e4b']:add('- '+link(m+'_updates.csv',m+' 逐更新指标 CSV'))
add()
(P/'report.md').write_text('\n'.join(lines)+'\n')
print(P/'report.md')
