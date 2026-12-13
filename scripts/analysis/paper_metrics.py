import json, re, glob, collections, numpy as np
ROOT = "/mnt/liyang/xingqinghua/MCVLA"; R = f"{ROOT}/outputs/rl_runs"
meta = json.load(open(f"{ROOT}/configs/atlas_meta.json")); cat, pool = meta["category"], meta["pool_sizes"]
test = set(json.load(open(f"{ROOT}/configs/clean_test_tasks.json"))); trained = set(json.load(open(f"{ROOT}/configs/clean_eval_trained_tasks.json")))
COLS = {"Embodied": ["mine"], "GUI": ["craft3x3", "craft2x2", "smelt"], "Combat": ["kill"]}
def load(name):
    suf = f"_{name}" if name else ""
    pat = re.compile(rf"^eval_.+_s\d+_(atlas|etr|r4probe2){re.escape(suf)}_c(\d+)$")
    d = collections.defaultdict(list)
    for f in glob.glob(f"{R}/eval_*/episodes.jsonl"):
        m = pat.match(f.split("/")[-2])
        if not m: continue
        for l in open(f):
            e = json.loads(l); c = cat.get(e["task"])
            if e["split"] != "val" or c is None or (m.group(1) == "r4probe2" and c != "smelt"): continue
            if e["task"] in test or e["task"] in trained: d[e["task"]].append((float(e["won"] > .5), int(e["steps"])))
    return d
names = {"GROW": "", "c0g": "c0g", "e4": "e4", "ma": "ma", "EC": "ec0"}
D = {k: load(v) for k, v in names.items()}
def col_stats(d, tasks, fams):
    # GUI mean weighted by benchmark pool across sub-families; std = across tasks (unweighted), like paper tables
    sub = {f: [t for t in tasks if cat[t] == f and len(d.get(t, [])) >= 8] for f in fams}
    W = sum(pool[f] for f in fams if sub[f])
    mean = sum(pool[f] / W * np.mean([np.mean([w for w, _ in d[t]]) for t in sub[f]]) for f in fams if sub[f])
    allt = [t for f in fams for t in sub[f]]
    # 开发集上类别内各子类按基准比例加权：均值和标准差用同一套权重（官方 All 评测时任务构成即基准，直接按任务等权）
    var = sum(pool[f] / W * np.mean([(np.mean([w for w, _ in d[t]]) - mean) ** 2 for t in sub[f]]) for f in fams if sub[f])
    std = float(np.sqrt(var))
    steps = np.mean([s for t in allt for w, s in d[t] if w])
    ft = np.mean([max(w for w, _ in d[t]) for t in allt]); stable = np.mean([np.mean([w for w, _ in d[t]]) == 1 for t in allt])
    return mean, std, steps, ft, stable, len(allt)
for split, tasks in [("unseen", test), ("trained", trained)]:
    print(f"\n=== {split} (paper-style: ASR % mean±std over tasks, Steps = mean env steps of successful episodes, FT = tasks with >=1 success, Stable = tasks 8/8)")
    print(f"  {'model':6s} " + "  ".join(f"{c:>34s}" for c in COLS) + "   macroAvg")
    for k, d in D.items():
        cells, avg = [], []
        for c, fams in COLS.items():
            m, s, st, ft, sb, n = col_stats(d, tasks, fams); avg.append(m)
            cells.append(f"ASR {100*m:4.1f}±{100*s:4.1f} St {st:3.0f} FT {100*ft:3.0f} 8/8 {100*sb:3.0f}")
        print(f"  {k:6s} " + "  ".join(f"{x:>34s}" for x in cells) + f"   {100*np.mean(avg):.1f}")
print("\n=== success within a step budget (unseen+trained, benchmark-weighted over 5 families): SR@B and normalized area under the curve")
FAMS = ["craft3x3", "craft2x2", "mine", "kill", "smelt"]; W = sum(pool[f] for f in FAMS)
for k, d in D.items():
    out = []
    for B in (100, 200, 300, 400, 600):
        v = sum(pool[f] / W * np.mean([np.mean([w and s <= B for w, s in d[t]]) for t in d if cat[t] == f and len(d[t]) >= 8]) for f in FAMS)
        out.append(v)
    Bs = np.arange(10, 601, 10)
    auc = np.mean([sum(pool[f] / W * np.mean([np.mean([w and s <= B for w, s in d[t]]) for t in d if cat[t] == f and len(d[t]) >= 8]) for f in FAMS) for B in Bs])
    print(f"  {k:6s} SR@100 {100*out[0]:4.1f}  @200 {100*out[1]:4.1f}  @300 {100*out[2]:4.1f}  @400 {100*out[3]:4.1f}  @600 {100*out[4]:4.1f}   AUC(0-600) {100*auc:4.1f}")
print("\n=== per-task win / tie / loss vs e4 (275 tasks, by per-task success over 8 episodes)")
for k in ["GROW", "c0g", "ma", "EC"]:
    wtl = collections.Counter()
    for t in D["e4"]:
        if t in D[k] and len(D[k][t]) >= 8 and len(D["e4"][t]) >= 8:
            a, b = np.mean([w for w, _ in D[k][t]]), np.mean([w for w, _ in D["e4"][t]])
            wtl["win" if a > b else ("loss" if a < b else "tie")] += 1
    print(f"  {k:6s} vs e4: win {wtl['win']} / tie {wtl['tie']} / loss {wtl['loss']}")
