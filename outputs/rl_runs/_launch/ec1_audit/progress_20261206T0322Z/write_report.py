from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
import json,shutil
P=Path(__file__).resolve().parent;ROOT=Path('/mnt/chenhanting/liyang/xingqinghua/MCVLA');A=P.parent
D=json.loads((P/'comparison.json').read_text());status=json.loads((A/'status.json').read_text());now=datetime.now(timezone.utc);free=shutil.disk_usage(ROOT).free/2**40
live=status['segment_base_round']+status['completed_local_updates']
md=['# EC1：第100次更新后的四次巩固与种子复核','',f"统计快照：{D['snapshot_PST']}（洛杉矶时间）。表和曲线统一截至第100次RL更新、第四次巩固。生成报告时最新进度：第{status['current_stage']}/6段，{live}/150次更新。",'',
 '**结论：第二次巩固的大幅下降没有持续，训练正常推进。** 第三、四次巩固分别45→44、43→45，连续大幅下降计数已归零。尚未开始ec1完整开发集或All评测，不能宣布复现成立。','',
 '## 训练轨迹与数据规模','', '| 区间 | ec0 | ec1 | e4 |','|---|---:|---:|---:|']
for k in range(1,5):
 rr={r['arm']:r for r in D['stages'] if r['stage']==k};md.append(f"|{25*(k-1)+1}–{25*k}|{rr['ec0']['sr']:.2%}|{rr['ec1']['sr']:.2%}|{rr['e4']['sr']:.2%}|")
t=D['totals'];md.append(f"|累计|{t['ec0']['sr']:.2%}|{t['ec1']['sr']:.2%}|{t['e4']['sr']:.2%}|")
md+=['', '三组前100次均6400局，排除各自的1组8局后均6392局。ec1成功4296局，ec0成功4243局，e4成功4066局。ec1与旧两组任务顺序/重置种子不同；旧ec0与e4同序列。不能把ec1−e4的训练差值当作正式配对方法效果。','',
 '第94次更新完成752条加权任务池的首轮轮换，三组都覆盖全部506个不同训练任务。截至100次，至少成功过一次的任务数是ec1=459、ec0=458、e4=456。成功覆盖的差异很小，而成功局数存在较大差别；这与第一阶段“更稳定地完成已经会做的任务”的现象相容，尚不是正式pass@k或泛化证据。','',
 '## 固定诊断与退步恢复','', '| 巩固节点 | ec0前→后 | ec1前→后 | ec1净变化 |','|---|---:|---:|---:|']
for k in range(1,5):
 rr={r['arm']:r for r in D['consolidations'] if r['consolidation']==k and r['family']=='ALL'};a,b=rr['ec0'],rr['ec1'];md.append(f"|{25*k}次|{a['before']}→{a['after']}|{b['before']}→{b['after']}|{b['after']-b['before']:+d}|")
md+=['','第二次巩固失去的14个成功任务/种子组合，第三段RL后有11个恢复、第三次巩固后9个、第四段RL后11个、第四次巩固后12个。14个在后续预定诊断中都至少成功过一次；最新失败的blackstone_stairs和orange_terracotta也曾中途成功，不能把这组结果解释为不可恢复遗忘。','',
 '第四次巩固后两个种子都是45/64，各类也完全一致：3×3合成23/34、2×2合成10/12、挖掘9/14、战斗3/4。但逐局仍有14对胜负不同（各赢7对），所以汇总相同不等于行为相同或噪声消失。','',
 '**对机制解释的修正：不能把EC讲成“每次SFT立即抬高成功率”。** 在这个小诊断上，ec0四次SFT即时净变化合计+11局，RL区间净变化+5局；ec1分别−6局和+18局，两者最终同为45/64。起始分别29和33，结果符合29+11+5=45与33−6+18=45。相邻检查点的算术分解不能分离长期因果贡献：SFT改变了后续RL起点、数据和优化器状态，评测自身也有波动。它提示我们区分“即时SFT收益”和“交替训练的整体收益”，支持保留已计划的e4bF及后续经批准的机制对照，不支持临时改配方。','',
 '所有巩固前后64对有效、请求初始化配置相同；实际初始状态签名仍有少量差异。第四次巩固前后ec1为5对、ec0为8对。诊断仅32个训练任务×2局，无熔炼、无未见任务；不能据此确认主指标通过。','',
 '## 类别与第一阶段现象的关联','', '| 子类 | ec1第3段 | ec1第4段 | ec0第4段 | e4第4段 |','|---|---:|---:|---:|---:|']
for fam,label in [('craft3x3','3×3合成'),('craft2x2','2×2合成'),('mine','挖掘'),('kill','战斗'),('smelt','熔炼')]:
 def rr(a,k):return next(r for r in D['training_families'] if r['arm']==a and r['stage']==k and r['family']==fam)
 vals=[rr('ec1',3),rr('ec1',4),rr('ec0',4),rr('e4',4)];md.append('|'+label+'|'+'|'.join(f"{x['wins']}/{x['episodes']} ({x['sr']:.1%})" for x in vals)+'|')
md+=['','2×2合成第4段恢复到78.5%，3×3为74.7%；熔炼第3/4段分别23/32=71.9%、53/80=66.3%，都高于其前两段47.9%、42.9%。这是与第一阶段GUI/熔炼改善相容的训练迹象，但每段任务身份、数量不同，熔炼样本尤其小，不能替代未见熔炼评测。','',
 '挖掘第4段三组均约54–55%，当前仍是弱项。ec1在此段从69.4%降到55.3%，不能仅凭该曲线判定遗忘，因为任务换了；旧序列同段也较低。当前未进入成功池的47个任务包含19个挖掘、17个3×3、6个2×2、4个战斗、1个熔炼。它们没有自己的成功示范，仍可得到其他任务迁移，不能声称永远无法改善。','',
 '## 巩固数据、熵与验收','', '| 巩固 | ec0样本/任务 | ec1样本/任务 | ec1 SFT损失 |','|---|---:|---:|---:|']
for k in range(1,5):
 rr={r['arm']:r for r in D['sft'] if r['consolidation']==k};a,b=rr['ec0'],rr['ec1'];md.append(f"|{k}|{a['samples']:,}/{a['tasks']}|{b['samples']:,}/{b['tasks']}|{b['loss']:.4f}|")
md+=['','前四次SFT累计样本呈现次数ec1=456805，ec0=448239，多1.91%；累计数据被重复使用，不能把该数当成独立采集样本数。第四次熔炼成功池覆盖ec1=17/18任务、8730行；ec0=18/18任务、8904行。ec1尚无成功数据的熔炼任务是craft_item:nether_brick，未修改任务池。','',
 '四次SFT均lr=3e-6、1 epoch、有效batch64；最长序列不超过513，零截断，每次20个提示词token/图像/标签验收通过。冻结1506文件哈希未变，前100次6400条任务/种子与配对计划吻合，错误组排除标记一致。未引入额外任务、交互或实验。','',
 '已完成四段的前5次更新熵精确均值：0.57437、0.56569、0.55792、0.52253，都高于0.30。第4段全段记录熵ec1=0.509、ec0=0.515、e4=0.504，差异小；不存在熵骤然塌缩证据。记录熵为更新前token均值、含框架padding，不是实际优化的轨迹加权熵项。已解析日志数值均有限，梯度范数无数值爆炸证据。第5段完整健康结论须等前5次更新齐全。','',
 '环境错误仍为第7次更新的cyan_bed组；累计1/800组=0.125%，未新增异常组，未触及同轮>2组或累计>36组的停机线。两次连续巩固下降≥7局的计数当前为0。','',
 f"实测已完成GPU阶段（四段RL+诊断、四次SFT含启动保存开销）合计{sum(x['GPUh'] for x in D['cost_completed_gpu_stages']):.2f} GPU小时，不含当前第5段和CPU准备，不是总任务已用时间。正式ec1开发评测与All尚未运行；ec1未见加权差≥3个百分点的继续条件尚未判定。",'',
 f"共享盘余量 {free:.2f} TiB。本次只进行CPU分析、作图和日志记录。",'',f"![训练及诊断曲线]({P/'ec1_progress.png'})",'',f"![分类训练曲线]({P/'training_families.png'})"]
(P/'report.md').write_text('\n'.join(md)+'\n')
(P/'latest_status.json').write_text(json.dumps(dict(observed_UTC=now.isoformat(),observed_PST=now.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),phase=status['phase'],updates=live,disk_TiB=free),indent=2)+'\n')
print((P/'latest_status.json').read_text())
