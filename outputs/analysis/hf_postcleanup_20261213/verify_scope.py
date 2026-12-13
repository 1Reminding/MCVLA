"""Check transfer inventory and measure only live output metadata at the observation time."""
from pathlib import Path
from collections import Counter,defaultdict
from measure_trees import R,P,D,put,now
from inventory_project import write_table,sha
import collections,gzip,hashlib,csv,json,datetime,math,os,re,stat,time
def read(name):return json.loads((D/name).read_text())
def table(name):
    with (D/name).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def statrow(p):
    s=p.stat()
    return dict(source=p.relative_to(P).as_posix(),bytes=s.st_size,mtime_ns=s.st_mtime_ns,mode=oct(stat.S_IMODE(s.st_mode)))
def update_eval():
    ongoing=R/'outputs/eval/ec_robust_20261213'
    previous=R/'outputs/rl_runs/_launch/ec_remaining_20261210'
    parent=json.loads((ongoing/'process.json').read_text())
    try: alive=(Path('/proc')/str(parent['pid'])/'stat').read_text().rsplit(')',1)[1].split()[19]==parent['proc_start_ticks']
    except FileNotFoundError:alive=False
    frozen=json.loads((ongoing/'preparation/acceptance.json').read_text())['files']
    bad=[k for k,v in frozen.items() if sha(R/k)!=v]
    status=json.loads((ongoing/'status.json').read_text())
    level=json.loads((ongoing/'decision.json').read_text())['selected']
    plan=json.loads((ongoing/'preparation'/f'{level}.json').read_text())
    cases=plan['episodes_per_model']
    roots=[ongoing]+sorted(x for x in (R/'outputs/analysis').iterdir() if x.name.startswith(('ec_hard_', 'ec_robust_', 'ec_benchmark_audit_')))
    totals=Counter(); bymodel=Counter(); bysuffix=Counter(); seen=0
    for root in roots:
        for p in root.rglob('*'):
            if not p.is_file() or p.is_symlink():continue
            try:s=p.stat()
            except FileNotFoundError:continue
            seen+=1;totals[root.relative_to(R).as_posix()]+=s.st_size; bysuffix[p.suffix]+=s.st_size
            if root==ongoing and p.relative_to(ongoing).parts[0]==level:
                bymodel[p.relative_to(ongoing).parts[1]]+=s.st_size
    observed=[];finished=[]
    for run in plan['models']:
        p=ongoing/level/run
        if (p/'complete.json').exists():
            completed=json.loads((p/'complete.json').read_text())['completed'];finished.append(bymodel[run])
        elif run==status.get('model'):completed=status['completed']
        else:completed=0
        observed.append(dict(model=run,completed=completed,scheduled=cases,logical_bytes=bymodel[run],complete=(p/'complete.json').exists()))
    remaining=sum(x['scheduled']-x['completed'] for x in observed)
    estimate=round(sum(finished)/len(finished)*remaining/cases) if finished else None
    obj=dict(observed_utc=now(),previous_queue=json.loads((previous/'complete.json').read_text()),current_status=status,controller_matches_start_ticks=alive,controller_pid=parent['pid'],frozen_count=len(frozen),frozen_mismatches=bad,selected=level,formal=observed,formal_scheduled=cases*len(observed),formal_remaining=remaining,completed_models=len(finished),estimated_remaining_bytes_for_formal_eval=estimate,observed_complete_model_bytes=[min(finished),max(finished)] if finished else [],deferred_active_roots=dict(totals),active_regular_files=seen,active_source_bytes=sum(totals.values()),active_suffix_bytes=dict(bysuffix),shared_live_log_bytes=(R/'logs/xvfb_server.log').stat().st_size,notes='All current evaluation output and progress roots deferred. Estimate uses the per-episode mean of completed formal models and excludes transient simulator data, engine logs, retries beyond observations and any future jobs.')
    put(D/'evaluation_snapshot.json',obj)
    print('evaluation',status.get('phase'),status.get('model'),status.get('completed'),remaining,estimate,len(bad),alive)
    assert not bad
def extras():
    threshold=datetime.datetime.fromisoformat('2026-12-12T21:00:02.267581+00:00').timestamp()*1e9
    start=datetime.datetime.fromisoformat('2026-12-11T18:52:24.012061+00:00').timestamp()*1e9
    base=R/'third_party/GROW/third_party/OpenHA/logs'
    candidates=read('archives/30_logs.skips.json')
    extra=[]
    for rel,kind,n in candidates:
        assert kind=='generated_during_eor_or_later'
        p=base/rel
        if p.exists() and not p.is_symlink():
            r=statrow(p)
            if start<=r['mtime_ns']<=threshold:extra.append(r)
    write_table('engine_logs_eor_window.tsv',extra,['source','bytes','mtime_ns','mode'])
    d=dict(observed_utc=now(),engine_logs_excluded_at_snapshot=len(candidates),size_at_snapshot=sum(r[2] for r in candidates),eor_window_files=len(extra),eor_window_logical_bytes=sum(x['bytes'] for x in extra),notes='Estimated attribution by elapsed training/evaluation window for generic OpenHA logs. All such post-cutoff logs are outside the current upload scope.')
    put(D/'deferred_engine_window.json',d)
    print('deferred engine',d)
def verify():
    rows=table('files_now.tsv');lookup={r['source']:r for r in rows}
    postponed=table('files_eor.tsv')
    dirs=table('archive_roots.tsv');parts=table('archive_parts.tsv')
    cks=table('checkpoint_roots.tsv')
    unique={p['root'] for p in dirs}
    problems=[]; inside=Counter(); srcs=set(); broken=[];missing=[]; link_count=0
    def check(condition,message):
        if not condition:problems.append(message)
    check(len(rows)==len(lookup),'duplicate direct files')
    check(len(dirs)==len(unique)==31,'archive roots')
    check(not set(lookup).intersection(r['source'] for r in postponed),'direct/deferred overlap')
    check(not any(x['issues'] for x in cks),'checkpoint errors')
    check(read('project_stats.json')['errors']==[],'unexpected payload')
    verify_count=0; between=[]
    for rec in rows:
        rel=rec['source'];p=P/rel
        s=p.lstat()
        if not stat.S_ISREG(s.st_mode) or (s.st_size,s.st_mtime_ns)!=(int(rec['bytes']),int(rec['mtime_ns'])):between.append(rel)
        if rel.startswith('MCVLA/outputs/') and re.search(r'(?i)(?:^|[/_.-])eor(?:[_.\-/]|$)|/ec_(?:hard|robust)_',rel):problems.append('later output '+rel)
        if set(Path(rel).parts)&{'API','.git','stored_tokens','.aws','.ssh','.netrc','token'}:problems.append('prohibited path '+rel)
        if 'chat_backups' in rel and not rel.endswith('/chat_backups/backup.py'):problems.append('conversation '+rel)
        if rel.startswith('MCVLA/outputs/') and rel.endswith('.safetensors'):verify_count+=1
    check(not between,'changed direct files')
    check(verify_count==188,'research shards')
    for path in ['cleanup_tier1_execution_20261211','disposable_payload_cleanup_20261211']:
        journal=R/'outputs/analysis'/path/'deletion_journal.jsonl'
        for line in journal.open():
            rec=json.loads(line);r='MCVLA/'+rec['path']
            check(r not in lookup,'deleted payload '+r)
    checks=[]
    for p in sorted((R/'outputs/sft').glob('*/rft_args.json')):
        if p.parent.name in ['ec_smoke','ec_smoke2']:continue
        a=json.loads(p.read_text());model=a['model'].split('/MCVLA/')[-1];db=a['data'].split('/MCVLA/')[-1]
        ok='MCVLA/'+db in lookup and (model=='assets/models/GROW-b7d0a0b886b8' or 'MCVLA/'+model+'/model-00001-of-00004.safetensors' in lookup)
        check(ok,'SFT '+p.parent.name);checks.append(dict(output=p.parent.relative_to(R).as_posix(),input_model=model,input_data=db,covered=ok))
    put(D/'formal_sft_inputs.json',checks)
    crosschecked=0
    for row in read('project_links.json'):
        if not row['target_exists']:broken.append([row['source'],row['target']])
    for d in dirs:
        root=d['root'];links=read(d['link_table']);link_count+=len(links)
        check(len(links)==int(d['links']),'link count '+root)
        check(sha(D/d['member_table'])==d['member_table_sha256'],'member list hash '+root)
        group=[x for x in parts if x['root']==root]
        check(sum(int(x['source_bytes']) for x in group)==int(d['logical_bytes']),'bytes '+root)
        check(sum(int(x['regular_files']) for x in group)==int(d['files']),'file count '+root)
        check(sum(int(x['estimated_tar_bytes']) for x in group)==int(d['estimated_tar_bytes']),'part bytes '+root)
        expected=1
        for x in group:
            check(int(x['first_record'])==expected and int(x['last_record'])-expected+1==int(x['regular_files']),'part record range '+root)
            expected=int(x['last_record'])+1
        for rel,tgt in links:
            p=P/root/rel
            if not p.exists(): broken.append([root+'/'+rel,tgt])
        if not any(x.startswith(root+'/') for x in lookup):continue
        with gzip.open(D/d['member_table'],'rt',newline='') as f:
            for item in csv.DictReader(f,delimiter='\t'):
                name=root+'/'+item['member'];crosschecked+=1
                if name in lookup:problems.append('direct/archive overlap '+name)
                if name.startswith('MCVLA/third_party/GROW/third_party/OpenHA/logs/') and root!='MCVLA/third_party/GROW/third_party/OpenHA/logs':problems.append('engine logs double count')
    check(read('sft_frame_coverage.json')['missing_count']==0,'uncovered SFT images')
    check(not read('static_text_review.json')['flagged_files_and_types'],'flagged direct texts')
    ck_counts=Counter(x['category'] for x in cks if x['batch']=='now')
    check(dict(ck_counts)==dict(HF_research=39,HF_ecL=8,FSDP_resume=3,FSDP_ecL=8,FSDP_model_exported=17,FSDP_model_unique=31,historical_metadata=25),'checkpoint counts')
    val=dict(observed_utc=now(),direct_files_checked=len(rows),direct_files_changed=between,excluded_deleted_paths=740,formal_SFT_model_data_pairs=len(checks),research_model_shards=verify_count,checkpoints_by_category=dict(ck_counts),tree_count=len(dirs),tar_plan_count=len(parts),archive_links=link_count,project_links=len(read('project_links.json')),existing_unresolved_links=broken,direct_overlap_checked_in_nested_roots=crosschecked,issues=problems,limits='Checks cover file identities, sizes, headers and paths. Physical bytes, server-side deduplication, whole tensor hashes, secret clearance of all log/binary payloads and a clean restore test were not measured.')
    put(D/'validation.json',val)
    print('verification',str(val)[:1300])
    assert not problems
if __name__=='__main__':
    import sys
    for action in sys.argv[1:]:{'eval':update_eval,'extras':extras,'verify':verify}[action]()
