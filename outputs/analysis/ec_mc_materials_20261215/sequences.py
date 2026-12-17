"""Optional self-contained frame sequences. No actions or model payloads are copied."""
from inventory import *
import hashlib,zipfile,io
B=D/'MC_frames'
cs=json.load(open(B/'catalog.json'))
paths=[(c['id'],a['side'],a['model'],R/a['dir'],c['source']) for c in cs for a in c['arms']]
ps=getpairs()
for j in [48,49,50,51,54,55]:
    for s,m in [('RL','e4b'),('EC','ec1')]:
        paths.append((f'G01_env{j}',s,m,src(ps[f'110-{j}'],s.lower()),'training'))
assert len(set(d for _,_,_,d,_ in paths))==len(paths)==66
out=D/'MC_sequences.zip'
index=[]
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED) as z:
    for tag,side,arm,d,kind in paths:
        m=json.load(open(d/'meta.json'))
        assert m['turn_ends'][-1]==m['steps']
        for j,t in enumerate(m['turn_ends']):
            fp=d/f't{j:03d}.jpg'
            path=f'{tag}/{side}_{arm}/t{j:03d}_s{t:03d}.jpg'
            raw=fp.read_bytes()
            assert raw.startswith(b'\xff\xd8') and raw.endswith(b'\xff\xd9')
            digest=hashlib.sha256(raw).hexdigest()
            z.writestr(path,raw)
            index.append(dict(file=path,source=kind,case=tag,task=m['task'],side=side,arm=arm,frame=j,step=t,last_step=m['steps'],success=int(m['won']),seed=m['seed'],sha256=digest,origin=str(fp.relative_to(R))))
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(index[0]));w.writeheader();w.writerows(index)
    z.writestr('sequence_index.csv',buf.getvalue().encode('utf-8-sig'),compress_type=zipfile.ZIP_DEFLATED)
    z.writestr('README.txt',('索引在 sequence_index.csv。t 为观测帧号，s 为真实环境步，t000 为重置完成。每次推理最多执行四步，文件不是逐游戏步的连续录像。\n'
      'R 组是 MCU All zero 记录动作的 CPU 重渲染，非当时保存的屏幕。其余为训练时保存的原始观测。取材经过视觉筛选，不能据此计算总体成功率。\n'
      '27 组匹配案例外，附熟鲑鱼 G01 同批的其余六对。env52、53 分别对应 S04、S03，不重复保存。\n'
      '正反例、对照图、统计与出处详见配套 MC_frames.zip。').encode('utf-8-sig'))
with zipfile.ZipFile(out) as z:assert z.testzip() is None
print('Archives',len(paths),len(index),out.stat().st_size)
print('Training/replay',collections.Counter(x['source'] for x in index))

