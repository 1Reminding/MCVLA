"""Descriptive memory-related signals, using only states before turns 0..39.

These are observational proxies, not a causal test of memory. GUI results retain
frame evidence for review. Missing mob observations are unknown, never evidence
that a target was invisible. Short successes are reported separately.
"""
from __future__ import annotations
import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from mcvla.state import gui_parser as gp


def longest_run(values):
    best = run = 0
    for x in values:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


def gui_state(image):
    det = gp.detect(image)
    if det is None:
        return None
    layout, origin, score = det
    spec = gp.LAYOUTS[layout]
    coords = spec.get('grid', [spec[k] for k in ('input','fuel') if k in spec])
    patches = [gp.crop(image, xy, origin) for xy in coords]
    occupied = [not gp.is_empty(p) and not gp.is_ghost(p) for p in patches]
    result = gp.crop(image, spec['result'], origin)
    result_filled = not gp.is_empty(result) and not gp.is_ghost(result)
    # Slot-only signatures exclude moving background/cursor away from the slots.
    icons = []
    for patch, filled in zip(patches, occupied):
        if not filled:
            icons.append('empty')
        else:
            small = np.asarray(Image.fromarray(patch.astype(np.uint8)).resize((4,4), Image.Resampling.BOX))
            icons.append(hashlib.md5((small//32).tobytes()).hexdigest())
    signature = (layout, origin[0], tuple(icons), result_filled)
    return {'signature':signature, 'occupied':sum(occupied), 'result':result_filled, 'layout':layout, 'score':score}


def one(file):
    directory = file.parent
    m = json.loads(file.read_text())
    n = min(40, len(m['actions']))  # exclude terminal state, even for short successes
    row = {'task':m['task'], 'seed':m['seed'], 'won':m['won'], 'turns_observed':n,
           'episode_turns':len(m['actions']), 'feature':False, 'evidence':[], 'directory':str(directory)}
    if m['fam'] == 'mine':
        pos = np.asarray(m['pos'][:n], dtype=float); seen = np.asarray(m['seen'][:n]) > .5
        eligible = [i for i in range(20,n) if not seen[i]]
        revisits = [i for i in eligible if np.any(np.linalg.norm(pos[:i-19,:3]-pos[i,:3],axis=1)<=2.)]
        fraction = len(revisits)/len(eligible) if eligible else None
        yaw = pos[:30,3]
        travel = float(np.abs((np.diff(yaw)+180)%360-180).sum()) if len(yaw)>1 else 0.
        insufficient_search = travel<270 if n>=30 else None
        row.update(unseen_eligible_turns=len(eligible), unseen_revisit_turns=len(revisits), unseen_revisit_fraction=fraction,
                   first30_yaw_travel_degrees=travel if n>=30 else None, insufficient_search=insufficient_search,
                   feature=(fraction is not None and fraction>=.3) or insufficient_search is True)
        if row['feature']: row['evidence']=revisits[:5] if revisits else [0,29]
        row['eligible_for_full_window']=n==40
    elif m['fam'] == 'kill':
        seen = np.asarray(m['seen'][:n]) > .5
        target = m['task'].split(':',1)[1].replace('_','')
        coverage = [any(target in str(x.get('name','')).lower().replace('_','') for x in (v or [])) for v in m['mobs'][:n]]
        run = longest_run(~seen)
        # The current mobs API may omit hostile mobs: all-zero seen alone cannot establish invisibility.
        row.update(longest_unseen_run=run, target_position_observed_turns=sum(coverage),
                   raw_seen_feature=run>=10, feature=run>=10 if any(coverage) else None,
                   eligible_for_full_window=n==40)
        if row['feature']: row['evidence']=[i for i,v in enumerate(seen) if not v][:10]
    else:
        states = []
        for t in range(n):
            with Image.open(directory/f't{t:03d}.jpg') as image:
                states.append(gui_state(np.asarray(image.convert('RGB'))))
        ms = m.get('ms') or [0]*(n+1)
        progress = [0 if x in (0,7) else x for x in ms[:n]]
        clears=[]; returns=[]
        for i in range(1,n):
            prev,now=states[i-1],states[i]
            if prev and now and prev['layout']==now['layout'] and prev['occupied']>0 and now['occupied']==0 and not prev['result'] and not now['result']:
                clears.append(i)
            if now:
                for j in range(i-10,-1,-1):
                    old=states[j]
                    if old and old['signature']==now['signature'] and any(s and s['signature']!=now['signature'] for s in states[j+1:i]) and max(progress[j:i+1],default=0)<=progress[j]:
                        returns.append([j,i]); break
        row.update(gui_detected_turns=sum(s is not None for s in states), clear_cycles=len(clears),
                   repeated_states_without_milestone_progress=returns, feature=len(clears)>=2 or bool(returns),
                   eligible_for_full_window=n==40, diagnostic_type='GUI slot image proxy; detector requires visual audit')
        row['evidence']=clears[:4] + [t for pair in returns[:2] for t in pair]
    return row


def summarize(rows, cat, pool):
    result={}
    for family in pool:
        es=[r for r in rows if cat[r['task']]==family]
        groups={}
        for won in (False,True):
            ss=[r for r in es if r['won']==won]; known=[r for r in ss if r['feature'] is not None]
            groups['success' if won else 'failure']={'episodes':len(ss),'known':len(known),'unknown':len(ss)-len(known),
                'flagged':sum(r['feature'] is True for r in ss),'feature_rate_known':sum(r['feature'] is True for r in known)/len(known) if known else None,
                'full40_episodes':sum(r['turns_observed']==40 for r in ss)}
        fail,success=groups['failure'],groups['success']
        a,b=fail['feature_rate_known'],success['feature_rate_known']
        groups['failure_at_least_twice_success']=(a>=2*b and a>0) if a is not None and b is not None else None
        result[family]=groups
    denom=lower=upper=0.
    for f,groups in result.items():
        total=groups['success']['episodes']+groups['failure']['episodes']; failure=groups['failure']
        if not total:continue
        denom+=pool[f]*failure['episodes']/total
        lower+=pool[f]*failure['flagged']/total
        upper+=pool[f]*(failure['flagged']+failure['unknown'])/total
    return {'families':result,'benchmark_weighted_featured_fraction_of_failures_bounds':[lower/denom,upper/denom] if denom else None,
            'families_failure_at_least_twice_success':sum(g['failure_at_least_twice_success'] is True for g in result.values())}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--frames',default=str(ROOT/'outputs/rl_runs/memprobe_frames'))
    ap.add_argument('--out',default=str(ROOT/'outputs/rl_runs/_launch/memprobe_audit/features.json'));ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args(); files=sorted(Path(args.frames).glob('*/meta.json'))
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows=list(ex.map(one,files,chunksize=8))
    meta=json.loads((ROOT/'configs/atlas_meta.json').read_text());cat,pool=meta['category'],meta['pool_sizes']
    out=Path(args.out)
    out.with_suffix('.episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report={'episodes':len(rows),'window':'before turns 0..39 only; terminal frames excluded',
            'all_episodes':summarize(rows,cat,pool),'full40_sensitivity':summarize([r for r in rows if r['turns_observed']==40],cat,pool),
            'limitations':['GUI occupancy/state recurrence is an image-based proxy; ghost filtering and layout detection are imperfect. Review evidence frames before accepting gate 1.',
                           'A target never reported by the mobs API is marked unknown, not invisible.',
                           'Short successes have fewer opportunities; full40 sensitivity is also reported and is selected by episode length.',
                           'These descriptive signals do not identify absence of memory as the cause of failure.']}
    out.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
