"""Use the existing two-training-run statistic with a shared invalid-pair mask."""
from pathlib import Path
import argparse
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/rl'))
from analyze_clean import C,model,evaluation_exclusions,compare
from analyze_seeds import mean_over


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm',nargs='+',default=['ec0','ec1'])
    parser.add_argument('--base',nargs='+',default=['e4','e4b'])
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    meta=json.loads((C/'atlas_meta.json').read_text())
    test=set(json.loads((C/'clean_test_tasks.json').read_text()))
    trained=set(json.loads((C/'clean_eval_trained_tasks.json').read_text()))
    excluded,exclusion_report=evaluation_exclusions(args.arm+args.base)
    groups=[[model(n,meta['category'],test,trained,excluded_pairs=excluded) for n in names]
            for names in (args.arm,args.base)]
    result={'arms':args.arm,'baselines':args.base,'exclusions':exclusion_report,
            'method':'Existing analyze_seeds mean_over + analyze_clean.compare; common invalid pairs removed first'}
    for split in ('unseen','trained'):
        arm,base=groups
        out={'mean':compare(mean_over(base,split),mean_over(arm,split),meta['pool_sizes'],
                            f'{split}: mean method - mean baseline')}
        for label,runs in [('method',arm),('baseline',base)]:
            out[label+'_run_to_run']=compare(runs[0][split],runs[1][split],meta['pool_sizes'],label+' run1-run0')
        result[split]=out
    comparison=result['unseen']['mean']
    gain=100*(comparison['weighted'][1]-comparison['weighted'][0])
    threshold_pass=gain>=3 or math.isclose(gain,3,abs_tol=1e-12)
    result['replication_gate']={'unseen_mean_gain_pp':gain,'ci95_pp':[100*v for v in comparison['weighted_ci95']],
        'confirmed':bool(threshold_pass and comparison['weighted_ci95'][0]>0),
        'rule':'Mean paired improvement >= 3pp and task-cluster CI excludes zero'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['replication_gate']),flush=True)


if __name__=='__main__':main()
