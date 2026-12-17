"""Interpret the accepted four-checkpoint extension. Write only to this analysis directory."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv,json,time,sys,hashlib,fcntl,collections,itertools
here=Path(__file__).resolve().parent
evalroot=here.parents[1]/'eval'
base=evalroot/'ec_phase2_all'
ext=base/'extensions/e4L'
queue=evalroot/'ec_paper_resume_20261217'
report=here/'extension.md'
read=lambda p:json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(s):
    temp=report.with_suffix('.md.tmp')
    temp.write_text(s+'\n')
    temp.replace(report)
def live():
    p=read(queue/'process.json')
    stat=Path('/proc')/str(p['pid'])/'stat'
    return stat.is_file() and str(p['start_ticks'])==stat.read_text().rsplit(')',1)[1].split()[19]
def stamp(s):
    return datetime.fromisoformat(s.replace('Z','+00:00')).astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M:%S')
title='# MCU All zero 的 150 / 250 次更新比较'
def pending(failed=False):
    t='评测中断，需要检查失败记录。' if failed else '等待官方汇总及完整性回执。'
    write(title+'\n\n'+t+'[恢复队列](../../eval/ec_paper_resume_20261217/status.json) · [All 进度](../../eval/ec_phase2_all/extensions/e4L/status.json)\n\n本项复用序列 0 的 e4、ec0、ecL，并补测 e4L。全部 2,394 局按原协议验收后才计算新模型成绩。\n\n主要比较是 250 次更新时 EC 与 RL 的差。检验增益是否随训练延长而扩大，另看两次差的差 (ecL − ec0) − (e4L − e4) 及其任务配对区间。开发集的相应结果为 +8.52 和 +1.03 [−2.67, +4.81] 个百分点。')
def run():
    r=read(ext/'complete.json')
    assert r['phase']=='All_extension_complete' and r['episodes']==2394 and r['accepted_first_batch']
    assert r['analysis_sha256']==sha(ext/'analysis.json') and r['plan_sha256']==sha(base/'preparation/plan.json')
    j=read(ext/'analysis.json')
    assert j['model']=='e4L' and j['train_sequence']==0 and j['retained_per_model']==r['retained_per_model']
    arms=['e4','ec0','e4L','ecL']
    assert set(j['models'])==set(arms)
    score={m:100*j['models'][m]['macro_ASR'] for m in arms}
    mask=set(j['exclusions']['trial_ids'])
    assert len(mask)+j['retained_per_model']==2394
    out=[title,'',f"洛杉矶时间 {stamp(r['utc'])} 完成。四个序列 0 检查点各保留 {j['retained_per_model']:,} 局。e4L 共重试 {j['retry_episodes']} 局，无效动作调用 {j['invalid_actions']} 次。已核对模型、结果哈希、计划哈希和有效试次。",'','| 模型 | 100 步 | 200 步 | 400 步 | 600 步 | 归一化面积 |','|---|---:|---:|---:|---:|---:|']
    series={}
    for m in arms:
        agg=collections.defaultdict(lambda:collections.defaultdict(list))
        ids=set()
        for f in sorted((base/m).glob('worker?/results.jsonl')):
            for line in f.open():
                z=json.loads(line)
                key=z['trial_id']
                assert key not in ids and z['model_id']==m
                ids.add(key)
                if key in mask:continue
                assert z['status']=='complete'
                agg[z['report_group']][z['record_id']].append(z['environment_action_steps'] if z['success'] else 601)
        assert len(ids)==2394 and mask<=ids and len(agg)==3 and sum(len(rr) for rr in agg.values())==798
        if m=='e4':ref=ids
        assert ref==ids
        increments=[0.0]*602
        for cells in agg.values():
            for steps in cells.values():
                for x in steps:increments[x]+=100/3/len(cells)/len(steps)
        seq=list(itertools.accumulate(increments[:601]))
        assert abs(score[m]-seq[-1])<1e-7
        series[m]=seq
        values=[seq[i] for i in (100,200,400,600)]+[sum(seq[:-1])/600]
        out.append('| '+m+' | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    with (here/'extension_curves.csv').open('w') as fp:
        writer=csv.writer(fp)
        writer.writerow(['step']+arms)
        writer.writerows([[i]+[series[m][i] for m in arms] for i in range(601)])
    out+=['','| 同序列比较 | 差值和 95% 任务区间（百分点） |','|---|---:|']
    t=j['contrasts']['macro']
    assert abs(t['difference_in_differences']['delta_pp']-(score['ecL']-score['ec0']-score['e4L']+score['e4']))<1e-6
    for key,label in [('ec0-e4','150 次的 EC 优势'),('ecL-e4L','250 次的 EC 优势'),('e4L-e4','RL 延长增益'),('ecL-ec0','EC 延长增益'),('difference_in_differences','两种延长增益的差')]:
        v=t[key]
        lo,hi=v['ci95_pp']
        out.append(f"| {label} | {v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    def decide(key,up,down,wide):
        lo,hi=t[key]['ci95_pp']
        return up if lo>0 else down if hi<0 else wide
    comment=decide('ecL-e4L','250 次更新时 EC 仍显著领先。','250 次更新时普通 RL 更高。','250 次更新时的方法差异尚不明确。')
    comment+=decide('difference_in_differences','EC 的延长增益大于普通 RL。','延长后 EC 的相对优势有所缩小。','两种延长增益之差的区间含 0，证据不足以声称任一方法延长后增长更快。')
    comment+=decide('e4L-e4','普通 RL 的延长增益为正，不能将早期状态视为固定上限。','普通 RL 延长后出现下降。','普通 RL 的延长增益尚不明确，不能视作已经证明饱和。')
    out+=['',comment,'','这些区间以四个固定检查点为条件，三类分层后按任务名成组重采样 10,000 次。四模型采用自己的共同掩码。保留原六模型主表，七模型补充比较另存。','',
          '[逐步曲线数据](extension_curves.csv) · [分项成绩与对比](../../eval/ec_phase2_all/extensions/e4L/table.md) · [完整回执](../../eval/ec_phase2_all/extensions/e4L/complete.json)']
    write('\n'.join(out))
if __name__=='__main__':
    with (here/'extension.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ext/'complete.json').is_file():run()
        elif '--wait' in sys.argv:
            pending()
            while not (ext/'complete.json').is_file():
                if (queue/'failure.json').exists() or not live():
                    if (ext/'complete.json').exists():break
                    pending(True)
                    sys.exit(1)
                time.sleep(45)
            run()
        else:
            assert live()
            pending()

