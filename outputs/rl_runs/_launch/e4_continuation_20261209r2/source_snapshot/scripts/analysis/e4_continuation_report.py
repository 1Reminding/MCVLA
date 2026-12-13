"""Produce standalone continuation curves/report after both dev suites pass."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rl'))
from ec_training_diagnostics import parse_log


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True)
    args=parser.parse_args();out=args.audit
    plan=json.loads((out/'plan.json').read_text())
    checkpoint=json.loads((out/'e4c_checkpoint.json').read_text())
    receipt=json.loads((out/'train_e4L.done.json').read_text())
    paper=json.loads((out/'paper_metrics.json').read_text())
    updates=list(map(json.loads,(out/'updates.jsonl').read_text().splitlines()))
    if [r['global_step'] for r in updates]!=list(range(151,251)):
        raise ValueError('Incomplete continuation updates')
    old,_=parse_log(ROOT/'outputs/rl_runs/e4/train.log','e4',expected_steps=150,allow_partial=False)
    series=[dict(step=r['global_step'],success=r['train_success_rate'],entropy=r['entropy_token_mean']) for r in old]
    series.extend(dict(step=r['global_step'],success=r['metrics']['episode/success_rate'],
                       entropy=r['metrics']['actor/entropy_loss']) for r in updates)
    with (out/'training_curve.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['step','success','entropy']);writer.writeheader();writer.writerows(series)
    chosen=checkpoint['global_step']
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,key,label in [(axes[0,0],'success','Training success rate'),(axes[0,1],'entropy','Pre-update token-mean entropy')]:
        xs=np.array([r['step'] for r in series]);ys=np.array([r[key] for r in series])
        ax.plot(xs,ys,color='#457b9d',alpha=.3,lw=.8)
        ax.plot(xs[4:],np.convolve(ys,np.ones(5)/5,mode='valid'),color='#1d3557',label='5-update mean')
        ax.axvline(150,color='gray',linestyle=':',label='Resume from 150')
        ax.axvline(chosen,color='#e76f51',linestyle='--',label=f'e4c: {chosen}')
        ax.set(xlabel='Completed global update',ylabel=label,xlim=(1,250));ax.grid(alpha=.2);ax.legend(fontsize=8)
    models=paper['models'];names=['e4','e4c','e4L'];steps=[150,chosen,250]
    for split,color in [('unseen','#e76f51'),('trained','#2a9d8f')]:
        values=[models[n][split]['benchmark_weighted']['ASR']*100 for n in names]
        axes[1,0].plot(steps,values,'o-',color=color,label=f'RL: {split}')
        baseline=models['ec0'][split]['benchmark_weighted']['ASR']*100
        axes[1,0].axhline(baseline,color=color,linestyle='--',alpha=.6,label=f'ec0: {split}')
    axes[1,0].set(xlabel='Completed global update',ylabel='Development weighted ASR (%)')
    axes[1,0].grid(alpha=.2);axes[1,0].legend(fontsize=8)
    for name in ['e4','ec0','e4c','e4L']:
        curve=models[name]['unseen']['benchmark_weighted']['success_by_budget']
        axes[1,1].plot([int(x) for x in curve],[100*v for v in curve.values()],'o-',label=name)
    axes[1,1].set(xlabel='Environment-step budget',ylabel='Unseen weighted success (%)')
    axes[1,1].grid(alpha=.2);axes[1,1].legend(fontsize=8)
    fig.suptitle(f'e4 continuation: compute checkpoint at update {chosen}, final at 250')
    fig.savefig(out/'continuation_curves.png',dpi=180)
    fig.savefig(out/'continuation_curves.pdf')
    plt.close(fig)
    table=['| 模型 | 全局更新 | 未见任务加权 ASR | 已见任务加权 ASR |', '|---|---:|---:|---:|']
    for name,step in [('e4',150),('ec0',150),('e4c',chosen),('e4L',250)]:
        a=models[name]['unseen']['benchmark_weighted']['ASR']*100
        b=models[name]['trained']['benchmark_weighted']['ASR']*100
        table.append(f'| {name} | {step} | {a:.2f}% | {b:.2f}% |')
    text=f'''# e4c / e4L 连续训练与开发集评测

训练从源 e4 的第 150 次更新检查点恢复，从更新 151、零起算轮次 150 开始，训练序列 0。
同一次进程连续完成 100 次新增更新、6,400 个训练槽位，到更新 250；另有 4×64 个诊断槽位。
e4c 按计算量选择，实际为更新 **{chosen}**，不依赖评测分数；e4L 为预定的更新 **250**。

原 e4 实测 {plan['original_e4_GPU_hours']:.6f} GPU 小时，
零交互启动失败另计 {plan['prior_failed_launch_GPU_hours']:.6f} GPU 小时，
无策略/环境交互的八卡绑定检查另计 {plan['gpu_binding_preflight_GPU_hours']:.6f} GPU 小时，
本次成功续训的计费起点为 {plan['base_GPU_hours']:.6f} GPU 小时。
e4c 前一完整边界 {checkpoint['previous_boundary_GPU_hours']:.6f} GPU 小时，
首次达标边界 {checkpoint['selection_boundary']['cumulative_GPU_hours']:.6f} GPU 小时，
保存完成 {checkpoint['after_checkpoint']['cumulative_GPU_hours']:.6f} GPU 小时，目标 207.1988。
最终含退出开销的累计训练用量为 {receipt['cumulative_GPU_hours']:.6f} GPU 小时。
按八卡墙钟计费，包含恢复、诊断、检查点及续训开销；开发集评测单独记账。
该预算只选择检查点，不用于按时长终止训练。

{plan['rng_note']}
此处统计等价是保持随机采样配置与配方的实验假设；不声称逐位复现或已证明指标分布相同。
没有设置 actor_rollout_ref.rollout.seed。权重、Adam 全部动量与计数、调度器、八进程已保存 RNG、
DataLoader 状态、全局轮次和环境错误组账本均有恢复验收凭据。

{chr(10).join(table)}

开发集每模型 2,392 个原始槽位，其中 2,200 个计分槽位（137 未见任务 + 138 已见任务，各 8 局）。
比较使用所有列入模型的共同无效样本掩码；GUI 子类使用固定基准权重。这些是开发集指标，不是官方 All。
三栏 ASR、任务间标准差、成功局平均 Steps、FT、各步数预算成功率与 AUC、逐任务胜平负、配对成功局步数和配对置信区间见 paper_metrics.json 与各对比 JSON。
e4bF 在已有评测中的文件别名为 ebf。

![训练与开发集曲线]({out/'continuation_curves.png'})

训练熵为原框架的更新前 token 平均诊断（包含 padding），不等于轨迹加权优化目标中的熵项。
前 150 次训练来自旧控制台日志、精度为三位小数；新增 100 次来自完整精度边界记录。
训练任务随轮次轮换，训练成功率的短时起伏不能独立解释为模型退化。

队列范围为 e4c/e4L 及两次开发集评测。ecL 未由本队列启动。
'''
    (out/'report.md').write_text(text)
    print(json.dumps(dict(e4c_update=chosen,e4L_update=250,report=str(out/'report.md'),
                         curves=str(out/'continuation_curves.png')),ensure_ascii=False))


if __name__=='__main__':
    main()
