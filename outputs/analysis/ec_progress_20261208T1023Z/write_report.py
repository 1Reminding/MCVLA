from pathlib import Path
from datetime import datetime
import json

P=Path(__file__).resolve().parent;ROOT=P.parents[2]
D=json.loads((P/'analysis.json').read_text());X=json.loads((P/'changes.json').read_text())
L=json.loads((P/'live_status.json').read_text());G=D['e4b_progress'];C=G['cutoff_update']
lines=[]
def add(t=''):lines.append(t)
def pc(x):return f'{100*x:.2f}'
def interval(a):return f'[{a[0]*100:+.2f}, {a[1]*100:+.2f}]'
def section(t):add();add('## '+t);add()
def link(name,label):return f'[{label}]({P/name})'

add('# 实验进度、曲线与当前证据：2026-12-08')
add()
add(f"训练统计快照：{D['snapshot']['checked_at']}（洛杉矶），固定到第 {C} 次更新；最新队列检查：{L['checked_at']}。")
add()
add(f"e4b 已完成 {L['status']['completed_local_updates']}/150 次连续 RL 更新，检查点 {L['checkpoint']} 已保存。e4bF 尚未开始，正常等待 RL150。ec1 All 已完成，当前没有新增 e4b/e4bF 正式评测结果。运行中训练、种子、超参数和队列未改动。")
add()
add('新增发现是：e4b 前期训练成功率上升，第 76–100 次窗口出现回落，第 101–104 次又回升。固定诊断也存在波动；配对区间暂不支持明确的性能退化结论。ec1 在第 76–100 次的同序列训练上较高，差距主要来自采集，但这不能替代正式评测。同期 ec1 熵并不更高，当前曲线也不支持把 EC 收益直接归因于更高探索熵。')

section('阶段与队列健康')
add('| 阶段 | 当前情况 |')
add('|---|---|')
add('| GROW/e4/ec0/ec1 All | 均完成，结果与上次一致 |')
add(f"| e4b 连续 RL150 | 最新 {L['status']['completed_local_updates']}/150；统计快照 {C}/150 |")
add('| e4bF 最后一次 SFT | 等待 e4b RL150 完成与训练帧验收 |')
add('| e4b/e4bF 开发集与 e4b All | 等待前置训练完成 |')
add('| e4c/e4L、ecL 与额外评测 | 尚未启动；在现有队列后续规划中 |')
add()
add(f"控制进程 PID {L['processes']['controller']['pid']} 与训练子进程 PID {L['processes']['train_e4b']['pid']} 的身份及存活校验通过，无停止标记，{L['frozen_files_checked']:,} 个冻结文件指纹一致。快照中已运行 {G['elapsed_wall_hours']:.2f} 小时、分配 GPU 时长 {G['elapsed_allocated_GPU_hours']:.2f} GPUh；共享盘余量 {L['status']['disk_free_GiB']/1024:.2f} TiB。GPU 实时利用率随 rollout 与更新阶段变化，已观察到活动负载。")
add()
add(f"已提交 {G['included_updated_training_slots']:,} 个训练槽位。第 7、65、96 次更新各出现 1 个环境 dtype 转换故障组，累计排除 24 局（{pc(X['infra_summary']['excluded_slot_fraction'])}%），剩余 {G['retained_updated_slots']:,} 局。没有将故障计为普通策略失败；每次最多 1 组，未触及既定停止门槛。")
add()
add(f"{G['compared_configurations']:,} 个已提交槽位与 ec1 的任务、种子、请求配置全部一致；实际初始状态哈希存在 {G['observed_state_mismatches']} 处差异，因此仅声称配置与种子配对。{G['frame_metadata_validated']:,} 个保留槽位的帧元数据全部验收，抽查 {G['sampled_image_files_present']} 张起始/中间/末尾图像均存在，e4bF 当前的数据前置条件正常。")
add()
add('完整训练日志的更新编号连续，已解析的指标均有限；entropy、梯度、行数等校验通过。前四个窗口的首 5 次平均 entropy 为 0.5676、0.5762、0.5824、0.5444，均高于既定 0.30 健康阈值。')
if L.get('latest_health'):
    h=L['latest_health'];add(f"补充的第 {h['updates'][0]}–{h['updates'][-1]} 次健康检查已通过：平均 entropy {h['entropy_mean']:.4f}，日志训练成功率均值 {pc(h['train_success_mean'])}%。")

section('训练曲线：上升后存在波动，不能据此宣布收敛')
add('下表对 ec1/e4b 使用同一任务/种子位置，并共同排除任一侧的故障组；表中为有效训练局的平均成功率。相邻窗口的任务不同，窗口间下降不能直接解释为同一任务上的能力退化。')
add()
add('| 更新窗口 | 配对有效局数 | e4b 成功率 | ec1 成功率 | ec1 − e4b（百分点） |')
add('|---|---:|---:|---:|---:|')
for w in G['paired_training_windows']:
    label=f"{w['start_update']}–{w['end_update']}"+('（未满 25 次）' if w['end_update']-w['start_update']+1<25 else '')
    add(f"| {label} | {w['paired_valid_episodes']} | {pc(w['e4b_success'])}% | {pc(w['ec1_success'])}% | {w['ec1_minus_e4b_pp']:+.2f} |")
add()
add('e4b 在 51–75 次窗口为 69.97%，76–100 次为 67.71%，随后 101–104 次为 72.27%。ec1 与 e4b 的差距随窗口变化；不能挑选第 76–100 次的差距作为最终优势，也不能用最后 4 次的小窗口宣布反超。上述均为各自策略采样的训练数据，不是独立开发集或 All。')
add()
add('| 同一全局更新 95–104，最近 10 次 | 有效训练局成功率 | 平均 token entropy | 平均 grad norm |')
add('|---|---:|---:|---:|')
for m in ['e4','ec0','ec1','e4b']:
    q=X['recent_at_same_update'][m]['10'];add(f"| {m} | {pc(q['ASR'])}% | {q['entropy']:.4f} | {q['grad_norm']:.3f} |")
add()
add('训练曲线的 10 次移动均值对更新等权；本表按有效训练局加权，故障组所在更新会导致二者有轻微差异。e4/ec0 使用序列 0，ec1/e4b 使用序列 1，跨序列的训练曲线仅作背景参考。')
add()
add('第 76–100 次窗口内进一步按任务家族比较：')
add()
add('| 家族 | 共同有效局 | e4b | ec1 | 差（百分点） |')
add('|---|---:|---:|---:|---:|')
labels={'mine':'采集','craft':'合成','kill':'战斗','smelt':'熔炼'}
for q in X['paired_training_families']:
    if q['start_update']==76:
        add(f"| {labels[q['family']]} | {q['episodes']} | {pc(q['e4b_ASR'])}% | {pc(q['ec1_ASR'])}% | {q['ec1_minus_e4b_pp']:+.2f} |")
add()
add('该窗口 ec1 净多成功 54 局，其中采集贡献 31 局（57.4%），熔炼 19 局、普通合成 1 局、战斗 3 局。熔炼窗口只有 9 个任务名、10 个任务种子组、80 局，局数不能当作 80 个独立任务。家族按日志实际分派的 fam 字段区分，不能按任务名前缀判断：craft_item 同时包含合成与熔炼。')
add()
add('为避免只看局部窗口，下面汇总截至第 104 次的全部配对有效训练局：')
add()
add('| 家族 | 任务名数 | 配对有效局 | e4b | ec1 | ec1 − e4b（百分点） |')
add('|---|---:|---:|---:|---:|---:|')
for q in X['paired_training_families_all_observed']:
    add(f"| {labels[q['family']]} | {q['task_names']} | {q['episodes']} | {pc(q['e4b_ASR'])}% | {pc(q['ec1_ASR'])}% | {q['ec1_minus_e4b_pp']:+.2f} |")
add()
add('当前全部 506 个训练任务名均已覆盖。累计差距仍较集中于熔炼，普通合成接近；这是一个值得后续正式评测验证的方向，不能直接解释为泛化或巩固机制收益。训练中有 232 个熔炼槽位，而固定 64 局诊断没有熔炼，因此固定诊断并不覆盖这一信号。')
add()
add('e4b 的窗口平均 entropy 从前期约 0.57 降至 76–100 次的 0.5299，最近 10 次为 0.5445；ec1 同期最近 10 次为 0.5174。当前未见熵坍塌，也没有“EC 特有地维持更高熵”的证据。此指标是包含框架 padding 的更新前 token 均值，源日志保留三位小数，不等于优化器实际使用的轨迹加权熵正则项。')
add()
add(f"![训练曲线]({P/'training_progress.png'})")

section('固定 64 局诊断：尚不能证明退化或 ec1 明确胜出')
add('固定诊断为 32 个训练池任务各 2 局（合成 46 局、采集 14 局、战斗 4 局），没有熔炼。它不等同于开发集或官方 All。')
add()
add('| e4b 更新数 | 成功局 | 成功率 |')
add('|---|---:|---:|')
for q in D['diagnostic_validation']['e4b']:add(f"| {q['update']} | {int(q['wins'])}/{q['valid']} | {pc(q['ASR'])}% |")
add()
add('| 配对比较 | 差（百分点） | 95% 任务聚类 bootstrap 区间 |')
add('|---|---:|---:|')
for k,label in [('e4b100_minus_e4b75','e4b 第 100 次 − 第 75 次'),('e4b100_minus_e4b0','e4b 第 100 次 − 起点'),
                ('ec1_100_pre_SFT_minus_e4b100','ec1 第 100 次、SFT 前 − e4b 第 100 次'),
                ('ec1_100_post_SFT_minus_e4b100','ec1 第 100 次、SFT 后 − e4b 第 100 次')]:
    q=X['diagnostic_comparisons'][k];add(f"| {label} | {q['difference']*100:+.2f} | {interval(q['ci95'])} |")
add()
add('各比较按相同任务/种子配对且请求配置哈希一致，任务名聚类重采样 10,000 次；实际初始状态仍有少量差异。这些诊断区间未做多重比较校正，均包含零。ec1 第 100 次巩固后为 45/64（70.31%），e4b 为 39/64（60.94%）；点估计相差 6 局，尚不足以作最终优势判断。继续执行事先固定的 RL150 与后续评测，不根据小样本诊断更换检查点。')

section('正式 All：结果未变，效果证据与机制证据仍需区分')
add('已核对 ec1 All 完成标记与分析文件和上次快照逐字节一致；重新复算原始记录，32 个 worker 文件哈希、9,576 条终态及已存指标一致。每模型共有 2,394 个计划槽位，共同排除 GROW 的 1 个最终无效槽位后保留 2,393 局。')
add()
add('每格为 ASR（%）±任务间标准差 / 成功局平均环境动作步数；三类等权宏平均为主口径，按配置总体受 GUI 占 74.7% 的影响。')
add()
add('| 模型 | 采集 | GUI | 战斗 | 宏平均（%） | 按配置总体（%） |')
add('|---|---:|---:|---:|---:|---:|')
for m in ['GROW','e4','ec0','ec1']:
    a=D['All_metrics']['models'][m]['all'];cells=[f"{pc(a['groups'][g]['ASR'])} ± {pc(a['groups'][g]['task_std'])} / {a['groups'][g]['Steps_success_pooled']:.1f}" for g in ['collection','gui','combat']]
    add('| '+m+' | '+' | '.join(cells)+f" | {pc(a['macro_ASR'])} | {pc(a['overall']['ASR'])} |")
a=D['All_metrics']['two_training_runs']['EC'];cells=[f"{pc(a[g]['ASR'])} ± {pc(a[g]['task_std'])} / {a[g]['Steps_success_pooled']:.1f}" for g in ['collection','gui','combat']]
add('| EC 两次均值 | '+' | '.join(cells)+f" | {pc(a['macro_ASR'])} | 77.50 |")
add()
add('ec1 − ec0 宏平均 +2.86 个百分点，任务聚类配对 95% 区间 [−0.04,+5.74]，不能声称第二次 EC 稳定更好。EC 两次均值相对单次 e4 宏平均 +6.55 [3.98,9.09]，说明已有 All 效果方向一致，但不能替代第二次基线 e4b。区间反映评测任务的不确定性，不代表已经充分估计训练随机性。')
add()
add('ec1 不是全面提升：相对 ec0，采集 +5.12、战斗 +3.40、GUI +0.06 个百分点；当前 RL 训练池外的按配置总体从 84.37% 降到 82.70%，而池外宏平均略升，原因是池外 GUI 下降与类别权重不同。共同成功局平均步数 153.85→153.75，速度基本持平；完整三局都成功的配置比例 60.48%→61.36%。')
add()
add(f"![All 结果与预算曲线]({P/'All_results.png'})")
add()
add('当前结论是“已有两次 EC 相对现有 e4 的效果证据，配对第二次基线和机制归因仍未完成”。e4b 用于第二次基线复现，e4bF 比较周期巩固与最后一次巩固；e4c 补足等计算对照，优化器重置消融仍需按既定规划后续处理。')

section('后续执行与时间估计')
add('现有串行控制器继续执行 e4b RL150 → e4bF 最后一次 SFT → 64 局诊断 → e4b/e4bF 开发集评测 → 两次训练配对统计 → e4b All。该控制器覆盖 Claude 最新计划的第 1–2 步；e4c/e4L、ecL 和额外评测属于后续规划，尚未启动。')
add()
add(f"固定快照中最近 10 次平均每次更新 {G['recent_mean_update_seconds']/60:.2f} 分钟。剩余 RL 约 {G['estimated_RL_hours_remaining_from_recent_updates']:.1f}–{G['estimated_RL_hours_remaining_including_elapsed_overhead']:.1f} 小时，粗略对应洛杉矶时间 12 月 8 日 {datetime.fromisoformat(X['projected_RL_finish_PST'][0]):%H:%M}–{datetime.fromisoformat(X['projected_RL_finish_PST'][1]):%H:%M}。这只是按当前吞吐外推，不包括合并检查点、SFT、诊断和正式评测。")

section('文件与复算')
for name,label in [('training_progress.pdf','训练曲线 PDF'),('All_results.pdf','All 指标与预算曲线 PDF'),
                   ('paired_training_windows.csv','相同任务与种子的训练窗口 CSV'),('paired_training_families.csv','训练窗口家族拆分 CSV'),
                   ('training_windows.csv','全部模型训练窗口指标 CSV'),('e4b_updates.csv','e4b 逐次更新指标 CSV'),
                   ('All_metrics.csv','All 各模型与各划分指标 CSV'),('per_record.csv','All 逐配置 CSV'),
                   ('changes.json','新增诊断比较与配对区间 JSON'),('analysis.json','完整统计与曲线数据 JSON'),
                   ('snapshot.json','固定快照说明'),('live_status.json','最新队列与进程核验'),
                   ('analyze.py','快照分析脚本'),('analyze_changes.py','新增变化分析脚本'),('plot_results.py','绘图脚本')]:
    add('- '+link(name,label))
add()
add('保留原始快照和上次报告，未覆盖运行中数据。本次工作只消耗 CPU 读取/分析资源，没有新增训练或环境交互。')
(P/'report.md').write_text('\n'.join(lines)+'\n')
print(P/'report.md')
