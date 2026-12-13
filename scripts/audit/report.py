"""汇总强模型评审结果，构建金标准，评估 Φ 片段标签，并按预先定好的标准给出结论。

用法：
  python scripts/audit/report.py outputs/audit_v3 \
      --judges judge_gpt-6_1-sol.jsonl judge_claude-opus-5-5.jsonl \
      --tiebreak judge_claude-opus-5.jsonl
输出：<audit>/report.json、<audit>/report.md、<audit>/disagreements.jsonl

金标准（gold）规则（事先确定，不看结果再改）：
  1. 两个主评审标签一致 → gold = 该标签（high_conf=True）。
  2. 不一致且有第三评审（tiebreak）→ 三者多数票；仍无多数 → 记为 ambiguous，不计入。
  3. 任一主评审未给出有效标签 → 不计入。

判定标准（事先确定）：
  评审可靠性：两主评审之间「推进 vs 非推进」κ ≥ 0.60 才把它们当作可信金标准；
              0.40–0.60 只作参考，需要人工标注一小部分裁决；< 0.40 视为评审任务本身太模糊。
  Φ 合格线（在金标准上）：
    B 部分（自然分布）：推进 vs 非推进 准确率 ≥ 0.80 且 κ ≥ 0.60；
    A 部分（分层）：Φ=推进 的精确率 ≥ 0.80，Φ=停滞 的精确率 ≥ 0.80，Φ=倒退 的精确率 ≥ 0.60；
    B 部分「金标准为推进」的召回率 ≥ 0.70（Φ 是否漏掉真实进展）。
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("PROGRESS", "NO_CHANGE", "REGRESS")
OURS = {"progress": "PROGRESS", "neutral": "NO_CHANGE", "regress": "REGRESS"}
TH = {"judge_kappa_bin_ok": 0.60, "judge_kappa_bin_weak": 0.40,
      "B_bin_acc": 0.80, "B_bin_kappa": 0.60, "A_prec_progress": 0.80, "A_prec_neutral": 0.80,
      "A_prec_regress": 0.60, "B_recall_progress": 0.70}


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def acc(pairs):
    return round(sum(a == b for a, b in pairs) / len(pairs), 3) if pairs else None


def binarize(pairs):
    return [(a == "PROGRESS", b == "PROGRESS") for a, b in pairs]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return [round((c - r) / d, 3), round((c + r) / d, 3)]


def load(root, f):
    p = root / f
    if not p.exists():
        return {}
    return {j["id"]: j for j in map(json.loads, open(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audit")
    ap.add_argument("--judges", nargs=2, required=True)
    ap.add_argument("--tiebreak", default=None)
    a = ap.parse_args()
    root = Path(a.audit)
    key = {k["id"]: k for k in map(json.loads, open(root / "key.jsonl"))}
    J = [load(root, f) for f in a.judges]
    T = load(root, a.tiebreak) if a.tiebreak else {}
    names = [Path(f).stem.replace("judge_", "") for f in a.judges]

    rep = {"n_items": len(key), "thresholds": TH, "coverage": {}, "inter_judge": {}, "judge_vs_phi": {},
           "gold": {}, "phi_vs_gold": {}, "verdict": {}}
    for nm, j in zip(names, J):
        ok = sum(1 for i in key if j.get(i, {}).get("label") in LABELS)
        rep["coverage"][nm] = {"valid": ok, "missing_or_invalid": len(key) - ok,
                               "label_dist": dict(Counter(j[i]["label"] for i in key if j.get(i, {}).get("label") in LABELS))}
    if T:
        rep["coverage"]["tiebreak"] = {"valid": sum(1 for i in key if T.get(i, {}).get("label") in LABELS)}

    # 评审之间的一致性
    both = [i for i in key if all(j.get(i, {}).get("label") in LABELS for j in J)]
    pairs = [(J[0][i]["label"], J[1][i]["label"]) for i in both]
    rep["inter_judge"] = {"n": len(pairs), "agree_3class": acc(pairs), "kappa_3class": kappa(pairs),
                          "agree_bin": acc(binarize(pairs)), "kappa_bin": kappa(binarize(pairs)),
                          "by_family": {}}
    for fam in ("mine", "kill", "craft", "smelt"):
        fp = [(J[0][i]["label"], J[1][i]["label"]) for i in both if key[i]["fam"] == fam]
        rep["inter_judge"]["by_family"][fam] = {"n": len(fp), "agree_3class": acc(fp), "kappa_bin": kappa(binarize(fp))}

    # 每个评审单独与 Φ 比较
    for nm, j in zip(names, J):
        pp = [(OURS[key[i]["label"]], j[i]["label"]) for i in key if j.get(i, {}).get("label") in LABELS]
        rep["judge_vs_phi"][nm] = {"n": len(pp), "agree_3class": acc(pp), "kappa_3class": kappa(pp),
                                   "agree_bin": acc(binarize(pp)), "kappa_bin": kappa(binarize(pp))}

    # 金标准
    gold, how = {}, Counter()
    for i in both:
        l0, l1 = J[0][i]["label"], J[1][i]["label"]
        if l0 == l1:
            gold[i] = (l0, True)
            how["agree"] += 1
        elif T.get(i, {}).get("label") in LABELS:
            votes = Counter([l0, l1, T[i]["label"]]).most_common(1)[0]
            if votes[1] >= 2:
                gold[i] = (votes[0], False)
                how["tiebreak"] += 1
            else:
                how["ambiguous"] += 1
        else:
            how["disagree_no_tiebreak"] += 1
    rep["gold"] = {"n_gold": len(gold), **how,
                   "gold_dist": dict(Counter(g for g, _ in gold.values()))}

    # Φ vs 金标准
    def block(ids):
        pp = [(OURS[key[i]["label"]], gold[i][0]) for i in ids]
        conf = Counter(f"{x}->{y}" for x, y in pp)
        out = {"n": len(pp), "agree_3class": acc(pp), "kappa_3class": kappa(pp),
               "agree_bin": acc(binarize(pp)), "kappa_bin": kappa(binarize(pp)),
               "confusion(phi->gold)": dict(sorted(conf.items()))}
        return out, pp

    for part in ("A", "B"):
        ids = [i for i in gold if key[i].get("part", "A") == part]
        if not ids:
            continue
        out, pp = block(ids)
        prec = {}
        for lab in LABELS:
            sel = [g for p, g in pp if p == lab]
            prec[lab] = {"n": len(sel), "precision": acc([(lab, g) for g in sel]),
                         "ci95": wilson(sum(g == lab for g in sel), len(sel))}
        out["precision_by_phi_label"] = prec
        gp = [p for p, g in pp if g == "PROGRESS"]
        out["recall_progress"] = {"n": len(gp), "recall": acc([("PROGRESS", p) for p in gp]),
                                  "ci95": wilson(sum(p == "PROGRESS" for p in gp), len(gp))}
        out["by_family"] = {}
        for fam in ("mine", "kill", "craft", "smelt"):
            fi = [i for i in ids if key[i]["fam"] == fam]
            if fi:
                fo, _ = block(fi)
                out["by_family"][fam] = {k: fo[k] for k in ("n", "agree_3class", "agree_bin", "kappa_bin")}
        rep["phi_vs_gold"][part] = out

    # 结论
    kb = rep["inter_judge"]["kappa_bin"] or 0
    v = rep["verdict"]
    v["judges"] = ("reliable" if kb >= TH["judge_kappa_bin_ok"] else
                   "weak: need human adjudication on a subset" if kb >= TH["judge_kappa_bin_weak"] else
                   "unreliable: task too ambiguous for model judges")
    A, B = rep["phi_vs_gold"].get("A"), rep["phi_vs_gold"].get("B")
    checks = {}
    if B:
        checks["B_bin_acc"] = (B["agree_bin"], TH["B_bin_acc"])
        checks["B_bin_kappa"] = (B["kappa_bin"], TH["B_bin_kappa"])
        checks["B_recall_progress"] = (B["recall_progress"]["recall"], TH["B_recall_progress"])
    if A:
        checks["A_prec_progress"] = (A["precision_by_phi_label"]["PROGRESS"]["precision"], TH["A_prec_progress"])
        checks["A_prec_neutral"] = (A["precision_by_phi_label"]["NO_CHANGE"]["precision"], TH["A_prec_neutral"])
        checks["A_prec_regress"] = (A["precision_by_phi_label"]["REGRESS"]["precision"], TH["A_prec_regress"])
    v["checks"] = {k: {"value": val, "threshold": th, "pass": (val is not None and val >= th)}
                   for k, (val, th) in checks.items()}
    v["phi_pass"] = all(c["pass"] for c in v["checks"].values()) if v["checks"] else None

    # 两个主评审一致、但与 Φ 不同的条目：给人工复查用
    with open(root / "disagreements.jsonl", "w") as f:
        for i, (g, hc) in gold.items():
            if hc and OURS[key[i]["label"]] != g:
                f.write(json.dumps({"id": i, "image": f"img/{i}.png", "part": key[i].get("part"), "fam": key[i]["fam"],
                                    "task": key[i]["task"], "phi_label": key[i]["label"], "dphi": key[i]["dphi"],
                                    "gold": g, "reasons": [J[0][i].get("reason"), J[1][i].get("reason")],
                                    "traj": key[i]["traj"], "s": key[i]["s"], "e": key[i]["e"]}) + "\n")

    json.dump(rep, open(root / "report.json", "w"), indent=1)
    md = ["# 抽查评审报告", "", f"条目数：{rep['n_items']}", "",
          "## 评审覆盖与分布", "```", json.dumps(rep["coverage"], indent=1, ensure_ascii=False), "```",
          "## 评审之间", "```", json.dumps(rep["inter_judge"], indent=1), "```",
          "## 各评审 vs Φ", "```", json.dumps(rep["judge_vs_phi"], indent=1), "```",
          "## 金标准", "```", json.dumps(rep["gold"], indent=1), "```",
          "## Φ vs 金标准", "```", json.dumps(rep["phi_vs_gold"], indent=1), "```",
          "## 结论", "```", json.dumps(rep["verdict"], indent=1, ensure_ascii=False), "```"]
    (root / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(rep["verdict"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
