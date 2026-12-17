from inventory import *
import hashlib,os,shutil
from PIL import Image
B=D/'MC_frames'
B.mkdir(exist_ok=True)
pmap=getpairs()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,q):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(q,ensure_ascii=False,indent=2)+'\n')
def full(p):
    return str(p.relative_to(R))
def ref(folder):
    return json.load(open(folder/'meta.json'))
def same(keys,m,n):return all(k in m and m[k]==n[k] for k in keys)
def get_dir(k,side):
    if '_' not in k:return src(pmap[k],side)
    names=['e4b','ec1'] if k=='0223_r1' else ['e4','ec0']
    return D/'work/replay'/k/names[side=='ec']
def passed(k):
    for a in ['rl','ec']:
        ck=get_dir(k,a)/'check.json'
        if not ck.exists() or not all(json.load(open(ck))['check'].values()):return False
    return True
def record(tag,key,cn,en,ns,ex1,ex2):
    replay='_' in key
    if replay:
        assert passed(key)
        arms=['e4b','ec1'] if key=='0223_r1' else ['e4','ec0']
    else:
        arms=['e4b','ec1']
        row=pmap[key]
        assert row['match']==row['valid']=='1' and int(row['prior_EC'])>0
    paths=[get_dir(key,a) for a in ('rl','ec')]
    m,n=[ref(p) for p in paths]
    assert same(['seed','effective_reset_seed','task_config_sha256','initial_state_sha256','task','fam','world_seed','initial_state'],m,n)
    assert not any(s[t] for s in [m,n] for t in ['hinted','history_enabled','infra_error','steps_lower_bound'])
    assert m['seed']==n['effective_reset_seed']
    if not replay:
        assert same(['round','env_id','train_seq'],m,n) and m['train_seq']==1
        assert m['round']==int(row['rnd']) and m['env_id']==int(row['env']) and m['task']==row['task']
        assert m['run_tag']=='e4b' and n['run_tag']=='ec1s'+str(m['round']//25+1)
    assert len(ns)==3 and ns==sorted(set(ns)) and all(m['turn_ends'][i]==n['turn_ends'][i] for i in ns)
    title,desc,note,use=cp[tag]
    result=dict(id=tag,key=key,cn=cn,en=en,task=m['task'],family=m['fam'],title=title,desc=desc,note=note,use=use,
         source=('replay' if replay else 'training'),seed=m['seed'],world=m['world_seed'],round=m.get('round'),env=m['env_id'],
         n_prior=None if replay else int(row['prior_EC']),cfg=m['task_config_sha256'],initial=m['initial_state_sha256'],
         aligned_steps=[m['turn_ends'][i] for i in ns],outcome=''.join(str(int(u['won'])) for u in [m,n]),arms=[])
    for ix,(u,d,arm,extras) in enumerate(zip((m,n),paths,arms,(ex1,ex2))):
        end=len(u['actions'])
        assert len(u['turn_ends'])==end+1 and u['turn_ends'][-1]==u['steps'] and u['turn_ends'][0]==0 and ns[-1]<end
        assert u['turn_ends']==sorted(set(u['turn_ends']))
        assert u['terminal_reason']==('success' if u['won'] else 'time_limit')
        if not replay:
            assert int(row[['rl','ec'][ix]])==u['steps'] and int(row['outcome'][ix])==u['won']
            logs=str((runs/u['run_tag']/'episodes.jsonl').relative_to(R))
        else:
            chk=json.load(open(d/'check.json'))
            assert u['initial_state_sha256']==chk['init'] and u['task_config_sha256']==chk['cfg'] and u['steps']==chk['steps'] and u['won']==chk['won']
            assert u['seed']==chk['reset'] and u['task']==chk['task'] and chk['model']==arm
            result.update(trial=chk['trial_id'],inference=chk['inference'],pool=chk['seen'])
            logs=chk['results']
        side=['RL','EC'][ix]
        stages=ns+[end]
        keys=sorted(set([0]+stages+extras))
        # Cache the original bytes unchanged and limit the portable edition to selected frames.
        frames=[]
        for j in keys:
            f=d/f't{j:03d}.jpg'
            step=u['turn_ends'][j]
            name=f"{tag}_{side}_{arm}_t{j:03d}_s{step:03d}.jpg"
            dest=B/'frames'/tag/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists() or sha(f)!=sha(dest):shutil.copyfile(f,dest)
            with Image.open(dest) as im:
                assert im.size==(640,360) and im.format=='JPEG'
                im.verify()
            h=sha(dest)
            assert h==sha(f)
            panel=stages.index(j)+1 if j in stages else 0
            frames.append(dict(t=j,step=step,file=str(dest.relative_to(B)),panel=panel))
            files.append(dict(case=tag,task=m['task'],source=result['source'],key=key,side=side,arm=arm,run=u.get('run_tag') if not replay else arm,reset_seed=u['seed'],round=result['round'],env_id=u['env_id'] if not replay else '',frame=j,env_step=step,column=panel or 'extra',terminal_step=u['steps'],terminal_reason=u['terminal_reason'],success=int(u['won']),file=str(dest.relative_to(B)),sha256=h,origin=full(f),record=logs,initial_sha256=result['initial'],config_sha256=result['cfg']))
        result['arms'].append(dict(model=arm,side=side,won=u['won'],steps=u['steps'],frames=frames,dir=full(d),results=logs))
    return result

def collect():
    global cp,files
    files=[]
    cp=json.load(open(D/'captions.json'))
    lst=json.load(open(D/'cases.json'))
    cases=[record(*r) for r in lst if '_' not in r[1] or passed(r[1])]
    assert len({c['id'] for c in cases})==len(cases)
    # Include every replica in the matched salmon group. No additional pairs enter the headline count.
    salmon=[]
    for j in range(48,56):
        key='110-'+str(j)
        p=pmap[key]
        assert p['match']==p['valid']=='1' and p['task']=='craft_item:cooked_salmon'
        for side,a in [('RL','rl'),('EC','ec')]:
            d=src(p,a);m=ref(d);i=len(m['turn_ends'])-1
            assert m['turn_ends'][-1]==int(p[a]) and m['won']==int(p['outcome'][int(a=='ec')])
            f=d/f't{i:03d}.jpg'
            dest=B/'frames'/'G01'/f'G01_{side}_env{j}_t{i:03d}_s{m["steps"]:03d}.jpg'
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists() or sha(f)!=sha(dest):shutil.copyfile(f,dest)
            assert sha(dest)==sha(f)
            salmon.append(dict(env=j,side=side,seed=m['seed'],steps=m['steps'],won=int(m['won']),file=str(dest.relative_to(B)),sha256=sha(dest),origin=full(f),initial_sha256=m['initial_state_sha256'],config_sha256=m['task_config_sha256']))
    assert len(set((x['initial_sha256'],x['config_sha256'],x['seed']) for x in salmon))==1
    assert [sum(x['won'] for x in salmon if x['side']==s) for s in ('RL','EC')]==[5,8]
    write('MC_frames/frames.csv',files)
    write('MC_frames/G01_salmon.csv',salmon)
    dump(B/'catalog.json',cases)
    write('MC_frames/cases.csv',[{**{k:v for k,v in c.items() if k in ['id','cn','task','source','key','use','note','title','desc','seed','n_prior','aligned_steps']},**{x['side']+'_'+k:x[k] for x in c['arms'] for k in ['model','steps','won','dir']}} for c in cases])
    audits=[]
    for p in sorted((D/'work/replay').glob('*/*')):
        if not p.is_dir():continue
        if (p/'check.json').is_file():
            q=json.load(open(p/'check.json'))
            failures=[k for k,v in q['check'].items() if not v]
            audits.append(dict(trial=q['trial_id'],model=p.name,task=q['task'],result_steps=q['steps'],replay_steps=q['observed_steps'],won=int(q['won']),replay_won=int(q['observed_won']),matches=int(not failures),mismatches=' '.join(failures),published_case=next((c['id'] for c in cases if c['key']==p.parent.name and p.name in [x['model'] for x in c['arms']]),'')))
            dump(B/'checks'/f'{p.parent.name}_{p.name}.json',q)
        else:
            audits.append(dict(trial=p.parent.name,model=p.name,task='',result_steps='',replay_steps='',won='',replay_won='',matches='',mismatches='incomplete',published_case=''))
    if audits:write('MC_frames/replay_checks.csv',audits)
    print('Pairs',len(cases),'panel & extra files',len(files),'group',len(salmon),'distinct JPEG digests',len({f['sha256'] for f in files+salmon}),'passed',[(c['id'],c['key']) for c in cases if c['source']=='replay'],flush=True)
    return cases
if __name__=='__main__':collect()
