"""Render a proposed HF transfer list from static local inventories. No archive, network, or project imports."""
import csv, json, hashlib, io, collections
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from string import Template
D=Path(__file__).resolve().parent
R=D.parents[2]
P=R.parent
assert R.name=='MCVLA' and D.name=='hf_postcleanup_20261213'
doc=R/'docs/hf_upload_manifest_20261213.md'
plan=D/'hf_upload_list.tsv'
summary=D/'summary.json'
local=lambda p: p.relative_to(P).as_posix()
read=lambda rel:json.loads((D/rel).read_text())
def table(rel):
    with (D/rel).open(newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
def tsv(rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,list(rows[0]),delimiter='\t',lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return s.getvalue().encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(obj):return (json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode()
def row(repo,kind,rel,category,n,files=1,raw=None,digest='',part=''):
    return dict(repository=repo,package=kind,remote_path=rel,category=category,source_files=files,source_bytes=n if raw is None else raw,estimated_upload_bytes=n,sha256_if_available=digest,part_table_row=part)
direct=table('files_now.tsv')
frozen=read('validation.json')
assert not frozen['issues'] and frozen['direct_files_checked']==len(direct)
ck=[x for x in table('checkpoint_roots.tsv') if x['batch']=='now']
assert all('eor' not in x['source'] for x in ck)
(D/'checkpoint_roots_now.tsv').write_bytes(tsv(ck))
digests={x['source']:x['sha256'] for x in table('static_text_sha256.tsv')}
for a in read('sft_references.json')['files']:
    digests['MCVLA/'+a['path']]=a['sha256']
rows=[row(a['repository'],'direct',a['source'],a['category'],int(a['bytes']),digest=digests.get(a['source'],'')) for a in direct]
for i,a in enumerate(table('archive_parts.tsv'),1):
    rows.append(row('workspace','tar_planned',a['remote'],a['category'],int(a['estimated_tar_bytes']),int(a['regular_files']),int(a['source_bytes']),part=i))
assert sum(x['source_bytes'] for x in rows)==2324114866743
assert sum(x['estimated_upload_bytes'] for x in rows)==2327358532393
assert len(rows)==27915
controls=['optional_audit_model.json','files_now.tsv','checkpoint_roots_now.tsv','archive_roots.tsv','archive_parts.tsv','archive_plan.json',
          'project_links.json','pinned_downloads.json','formal_sft_inputs.json','sft_frame_coverage.json',
          'sft_references.json','environment_source_review.json','static_text_review.json','static_text_sha256.tsv','validation.json']
for a in table('archive_roots.tsv'):
    controls.extend([a['member_table'],a['link_table']])
assert len(controls)==len(set(controls))
for rel in sorted(controls):
    p=D/rel
    b=p.read_bytes()
    rows.append(row('workspace','control',local(p),'manifest',len(b),digest=sha(b)))
families={
    'HF 研究模型（含 ecL）':['HF_research','HF_ecL'],
    'FSDP 完整状态（含 ecL）':['FSDP_resume','FSDP_ecL'],
    'FSDP 仅模型，同一步无 HF':['FSDP_model_unique'],
    'FSDP 仅模型，同一步另有 HF':['FSDP_model_exported'],
    'CrossAgent 本地基座':['CrossAgent'],
    '项目代码、文档与 GROW 工作树':['code_docs','vendor_source'],
    '训练、评测、分析、日志及清理记录':['results','hydra_logs','historical_metadata','ckpt_trackers','historical_engine_logs'],
    'SFT 输入与摘要':['SFT_inputs'],
    '训练与诊断帧（14 个目录）':['frame_archive'],
    '旧探针记录（含失败记录）':['probe_archive'],
    '运行环境、绘图环境和外部源码':['runtime','external_runtime','external_editable_source','plot_env'],
    '清单、报告、索引和链接表':['manifest']}
lookup={c:k for k,v in families.items() for c in v}
def agg(rows,key):
    result={}
    for r in rows:
        grp=key(r)
        a=result.setdefault(grp,dict(source_files=0,source_bytes=0,hf_files=0,estimated_upload_bytes=0))
        for k in a:a[k]+=1 if k=='hf_files' else r[k]
    return result
def gb(n):return f'{n/1e9:,.3f}'
def pst(t):return datetime.fromisoformat(t).astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M:%S PST')
def report(data):
    t=data['total']; w=data['repositories']['workspace']; m=data['repositories']['ckpts']
    def line(title,r):
        return f"| {title} | {r['source_files']:,} | {gb(r['source_bytes'])} | {r['hf_files']:,} | {gb(r['estimated_upload_bytes'])} |"
    tbl='\n'.join([line(k,data['groups'][k]) for k in families]+[line('**合计**',t)])
    n=t['estimated_upload_bytes'];raw=t['source_bytes']; q=data['control']
    return Template((D/'report_template.md').read_text()).substitute(
        observed=pst(data['snapshot_utc']),verified=pst(data['validation_utc']),
        groups=tbl, srcbytes=f'{raw:,}', estbytes=f'{n:,}', estimate=gb(n), raw=gb(raw), tib=f'{n/2**40:.3f}',
        ws=gb(w['estimated_upload_bytes']), wsfiles=f"{w['hf_files']:,}",ck=gb(m['estimated_upload_bytes']),
        ckfiles=f"{m['hf_files']:,}", restore=gb(data['restored_logical_bytes_with_pinned_models']),
        controls=q['hf_files'],controlmb=f"{q['source_bytes']/1e6:.3f}",nfiles=f"{t['hf_files']:,}",
        noec=gb(n-530937592248), offline=gb(n+data['pinned_download_bytes'])
    ).encode()
def compile_plan():
    old=[row('workspace','control',local(q),'manifest',0) for q in [doc,summary,plan]]
    for i in range(10):
        R0=rows+old
        totals=agg(R0,lambda r:'all')['all']
        groups=agg(R0,lambda r:lookup[r['category']])
        base=sum(p['logical_bytes'] for p in read('pinned_downloads.json'))
        reps=agg(R0,lambda r:r['repository'])
        s=dict(status='plan_only_no_archive_or_upload',snapshot_utc=read('project_stats.json')['observed_utc'],validation_utc=frozen['observed_utc'],
               units='bytes, decimal GB=10^9, TB=10^12', total=totals,repositories=reps,
               groups={k:groups[k] for k in families},by_category=agg(R0,lambda r:r['category']),
               control=groups['清单、报告、索引和链接表'],pinned_download_bytes=base,
               restored_logical_bytes_with_pinned_models=totals['source_bytes']+base,
               deferred=['eor and combined results','ec_robust, hard, benchmark audits and new outputs after snapshot','shared OpenHA logs since eor, Xvfb and transient engine files'],
               scope='Only direct and control paths in hf_upload_list.tsv, plus the listed planned tar parts. SHA-256 is partial. Empty cells require verification when materializing. Direct and control source paths equal remote_path relative to parent of MCVLA. No symlink dereferencing.')
        data=report(s);jb=encode(s)
        new=[row('workspace','control',local(q),'manifest',len(b),digest=sha(b)) for q,b in [(doc,data),(summary,jb)]]
        rr=rows+new+[old[-1]]
        output=tsv(rr)
        new.append(row('workspace','control',local(plan),'manifest',len(output)))
        if old==new:
            assert len({r['remote_path'] for r in rr})==len(rr)==totals['hf_files']
            assert all(not (r['remote_path'].startswith('MCVLA/outputs/') and ('/eor/' in r['remote_path'] or '/ec_robust_' in r['remote_path'] or '/ec_hard_' in r['remote_path'] or '/ec_benchmark_audit_' in r['remote_path'])) for r in rr)
            assert reps['ckpts']['source_bytes']==2141100099287
            doc.write_bytes(data);summary.write_bytes(jb);plan.write_bytes(output)
            print(json.dumps([totals,reps,s['control'],sha(output)],ensure_ascii=False))
            return
        old=new
    raise ValueError('unstable manifest length')
if __name__=='__main__':compile_plan()
