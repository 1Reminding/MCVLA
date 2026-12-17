"""Collect per-checkpoint ASR, dispersion, success steps and coverage with suite-specific weights."""
from pathlib import Path
import csv, json, statistics as st
p=Path(__file__).resolve().parent
e=p.parents[1]/'eval'
mc=p.parent/'ec_eval_review_20261214T1431Z'
md=p.parent/'ec_minedojo_six_20261215T1101Z'
read=lambda f: json.loads(f.read_text())
def rows(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def save(name,data):
    with (p/name).open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
dev=read(e.parent/'rl_runs/_launch/ec_remaining_20261210/final/paper_metrics.json')['models']
prior={'zero':read(e/'ec_phase2_all/extensions/ecL/analysis.json')['models'],
       'hard':read(e/'ec_robust_20261213/hard/analysis.json')['models'],
       'mini':read(e/'ec_mcu_mini_extra_20261215/mini/analysis.json')['models']}
prior['zero']['e4L']={'all': read(e/'ec_phase2_all/extensions/e4L/analysis.json')['seven_model_supplement']['models']['e4L']}
modelrows=rows(p/'scores.csv')
groups=['collection','gui','combat']
orig=['Embodied','GUI','Combat']
ft={}; calls=[]
def add(k,m,g,nn,mean,sd,steps,coverage):
    calls.append(dict(suite=k,model=m,group=g,tasks_or_records=nn,asr=mean,sd=sd,success_steps=steps,coverage=coverage))
    return f'{mean:.2f} ± {sd:.2f} / {steps:.1f}'
text=['# 逐模型、逐类成绩','','各分项依次为成功率百分数 ± 任务间标准差 / 成功局平均环境步数。标准差描述任务难度分布，不表示重新训练的波动或方法差值的置信区间。覆盖率按不同任务名至少成功一次统计。所有分项在[明细 CSV](categories.csv)中另列任务数与分类覆盖率。','',
'开发集沿用原任务族权重，训练池复测沿用共同有效掩码。MCU All 以配置为类内单元，三类等权，覆盖率去重。Mini 每类 10 项，合计 30 项等权。MineDojo 以全部 300 项等权，采集为 Harvest，战斗为 Combat。总分独立按对应协议计算。成功局步数用本项目预先声明的成功局合并口径，未据此认定与外部论文所有 Steps 数字完全可比。','']
titles={'zero':'MCU All zero','hard':'MCU All hard','mini':'MCU Mini','MineDojo':'MineDojo-300','dev137':'开发集 137 项','train138':'训练池复测 138 项'}
zt=rows(md/'task_hits.csv')
mdr={(r['model'],r['group']):r for r in rows(md/'models.csv')}
for k,title in titles.items():
    text+=['## '+title,'','| 模型 | 采集 | GUI | 战斗 | 总成功率 | 覆盖率 |','|---|---:|---:|---:|---:|---:|']
    for row in modelrows:
        m=row['model']
        if m in ['RL150','EC150'] or not row[k]:continue
        allmean=float(row[k])
        lines=[]
        if k in ['dev137','train138']:
            d=dev['ebf' if m=='e4bF' else m]['unseen' if k=='dev137' else 'trained']
            v=d['benchmark_weighted']
            assert abs(v['ASR']*100-allmean)<1e-6
            cov=v['FT_task_equal']*100
            for g,g0 in zip(groups,orig):
                q=d['columns'][g0]
                lines.append(add(k,m,g,q['tasks'],q['ASR']*100,q['task_SD']*100,q['Steps_success_pooled'],q['FT_task_equal']*100))
        elif k=='MineDojo':
            cov=float(mdr[m,'overall']['FT1'])
            for g in ['harvest',None,'combat']:
                if not g:
                    lines.append('—')
                    continue
                rates=[100*float(r[m])/3 for r in zt if r['group']==g]
                q=mdr[m,g]
                assert abs(st.mean(rates)-float(q['asr']))<1e-6
                lines.append(add(k,m,g,len(rates),st.mean(rates),st.pstdev(rates),float(q['success_steps']),float(q['FT1'])))
        else:
            item=prior[k][m]
            if k=='zero':item=item['all']
            cov=item['overall']['FT_distinct_task']*100
            assert abs(sum(t['ASR'] for t in item['groups'].values())*100/3-allmean)<1e-6
            for g in groups:
                q=item['groups'][g]
                lines.append(add(k,m,g,q['records'],100*q['ASR'],100*q['task_std'],q['Steps_success_pooled'],q['FT_distinct_task']*100))
        text.append('| '+m+' | '+' | '.join(lines)+f' | {allmean:.2f} | {cov:.2f} |')
    text.append('')
text+=['[双序列主表与分析](README.md) · [250 次更新的四模型补测](extension.md)']
save('categories.csv',calls)
(p/'categories.md').write_text('\n'.join(text)+'\n')
print('category rows',len(calls))

