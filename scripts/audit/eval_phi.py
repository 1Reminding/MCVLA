"""用已有的强模型评审标签（金标准）评估当前代码版本的 Φ 片段标签，不需要再调用 API。

按轨迹哈希把抽查条目分为开发集（dev）和测试集（test）：在 dev 上改 Φ，test 只在最后报告一次。
用法（远端，先 source scripts/env.sh）：
  python scripts/audit/eval_phi.py --audit outputs/audit_v3 --split dev [--compare-v1]
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "audit"), os.environ["OPENHA_ROOT"]]
from mcvla.credit import phi as P  # noqa: E402
from report import LABELS, OURS, acc, binarize, kappa, wilson  # noqa: E402

EPS = 0.02
JUDGES = ("judge_gpt-6_1-sol.jsonl", "judge_claude-opus-5-5.jsonl")
TIEBREAK = "judge_claude-opus-5.jsonl"


def split_of(traj: str) -> str:
    return "dev" if int(hashlib.md5(traj.encode()).hexdigest(), 16) % 2 == 0 else "test"


def build_gold(root: Path, key: dict) -> dict:
    load = lambda f: {j["id"]: j for j in map(json.loads, open(root / f))} if (root / f).exists() else {}  # noqa: E731
    j0, j1, t = load(JUDGES[0]), load(JUDGES[1]), load(TIEBREAK)
    gold = {}
    for i in key:
        a, b = j0.get(i, {}).get("label"), j1.get(i, {}).get("label")
        if a not in LABELS or b not in LABELS:
            continue
        if a == b:
            gold[i] = a
        elif t.get(i, {}).get("label") in LABELS:
            lab, n = Counter([a, b, t[i]["label"]]).most_common(1)[0]
            if n >= 2:
                gold[i] = lab
    return gold


def metrics(pairs_by_part: dict) -> dict:
    out = {}
    for part, pp in pairs_by_part.items():
        if not pp:
            continue
        prec = {}
        for lab in LABELS:
            sel = [g for p, g in pp if p == lab]
            prec[lab] = {"n": len(sel), "precision": acc([(lab, g) for g in sel]),
                         "ci95": wilson(sum(g == lab for g in sel), len(sel))}
        gp = [p for p, g in pp if g == "PROGRESS"]
        out[part] = {"n": len(pp), "agree_3class": acc(pp), "kappa_3class": kappa(pp),
                     "agree_bin": acc(binarize(pp)), "kappa_bin": kappa(binarize(pp)),
                     "precision": {k: v["precision"] for k, v in prec.items()},
                     "precision_n": {k: v["n"] for k, v in prec.items()},
                     "recall_progress": acc([("PROGRESS", p) for p in gp]), "n_gold_progress": len(gp),
                     "confusion(phi->gold)": dict(sorted(Counter(f"{p}->{g}" for p, g in pp).items()))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="outputs/audit_v3")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--phi-cache", default="outputs/phi_v2/components.pkl", help="只用来读取 t_break")
    ap.add_argument("--compare-v1", action="store_true", help="同时报告抽查时的 Φ v1 标签")
    ap.add_argument("--dump", default="", help="把逐条结果写到这个 jsonl 文件")
    a = ap.parse_args()
    root = Path(a.audit)
    key = {k["id"]: k for k in map(json.loads, open(root / "key.jsonl"))}
    gold = build_gold(root, key)
    ids = [i for i in key if i in gold and (a.split == "all" or split_of(key[i]["traj"]) == a.split)]

    import pickle

    from openagents.agents.base_agent import MineCraftAgent

    mapper, tr = MineCraftAgent.init_action_mapper_and_transformer()
    t_break = pickle.load(open(a.phi_cache, "rb")).get("__t_break__", {})
    recipes_cache = {}
    phi_of = {}
    for traj in sorted({key[i]["traj"] for i in ids}):
        d = Path("outputs") / traj
        rows = [json.loads(l) for l in open(d / "steps.jsonl")]
        k0 = next(key[i] for i in ids if key[i]["traj"] == traj)
        fam, task = k0["fam"], k0["task"]
        target = task.split(":", 1)[1]
        if fam == "mine":
            c = P.components_mine(rows, target, P.decode_attack(rows, mapper, tr), t_break)
        elif fam == "kill":
            c = P.components_kill(rows, target, P.decode_attack(rows, mapper, tr))
        else:
            if target not in recipes_cache:
                recipes_cache[target] = P.load_recipes(os.environ["OPENHA_ROOT"], target)
            recs = [r for r in recipes_cache[target] if (r.kind == "smelting") == (fam == "smelt")]
            frames = {int(p.stem): np.asarray(Image.open(p).convert("RGB")) for p in (d / "frames").glob("*.jpg")}
            c = P.components_gui(rows, target, recs, frames, fam == "smelt")
        phi_of[traj] = P.combine(fam, c)

    new_pairs, old_pairs, dump = {"A": [], "B": []}, {"A": [], "B": []}, []
    fam_pairs = {}
    for i in ids:
        k = key[i]
        phi = phi_of[k["traj"]]
        d = float(phi[k["e"] - 1] - phi[k["s"] - 1])
        lab = "PROGRESS" if d > EPS else "REGRESS" if d < -EPS else "NO_CHANGE"
        new_pairs[k["part"]].append((lab, gold[i]))
        old_pairs[k["part"]].append((OURS[k["label"]], gold[i]))
        fam_pairs.setdefault((k["part"], k["fam"]), []).append((lab, gold[i]))
        dump.append({"id": i, "part": k["part"], "fam": k["fam"], "task": k["task"], "gold": gold[i],
                     "v1": OURS[k["label"]], "v1_dphi": k["dphi"], "new": lab, "new_dphi": round(d, 3)})
    res = {"split": a.split, "n": len(ids), "new": metrics(new_pairs)}
    if a.compare_v1:
        res["v1"] = metrics(old_pairs)
    res["new_by_family_bin_acc"] = {f"{p}/{f}": acc(binarize(pp)) for (p, f), pp in sorted(fam_pairs.items())}
    if a.dump:
        with open(a.dump, "w") as f:
            for x in dump:
                f.write(json.dumps(x) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
