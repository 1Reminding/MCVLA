from pathlib import Path
import csv, collections
folder=Path("outputs/analysis/ec_minedojo_six_20261215T1101Z")
out=folder.parent/"ec_minedojo_budget_20261215"
out.mkdir(exist_ok=True)
def read(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))
pairs=read("paired_episodes.csv")
assert len(pairs)==len({x["episode"] for x in pairs})==900
assert set(collections.Counter(x["task"] for x in pairs).values())=={3}
assert sorted(collections.Counter(x["category"] for x in pairs).values())==[300,600]
curves={int(x['step']):x for x in read("curves.csv") if x['group']=='overall'}
groups={m:[m] for m in ["GROW","e4","e4b","ec0","ec1","ecL"]}
groups.update(EC150=["ec0","ec1"],RL150=["e4","e4b"])
results={}
with (out/"budget_and_steps.csv").open('w') as f:
    w=csv.writer(f)
    w.writerow(["group","total","budget_env_ticks","successes","ASR_percent","mean_ticks_success_only","mean_ticks_failure_at_budget"])
    for k,models in groups.items():
        valid=[(int(x[m+'_hit']),int(x[m+'_steps'])) for m in models for x in pairs]
        assert all(1<=s<=1000 and v in [0,1] for v,s in valid)
        N=len(valid)
        c=collections.Counter(s for v,s in valid if v)
        count=ticks=0
        results[k]=[]
        for b in range(1001):
            count+=c[b]
            ticks+=b*c[b]
            results[k].append(count)
            asr=100*count/N
            assert abs(asr-float(curves[b][k]))<1e-7,(b,k,asr)
            if b in [100,200,300,400,600,800,1000]:
                w.writerow([k,N,b,count,round(asr,6),round(ticks/count,6),round((ticks+b*(N-count))/N,6)])
        print(k,N,count,ticks/count,(ticks+1000*(N-count))/N)
diff=[a-b for a,b in zip(results['EC150'],results['RL150'])]
print("max",max(diff),[i for i,v in enumerate(diff) if v==max(diff)])
