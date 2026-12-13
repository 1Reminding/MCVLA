"""分析人工标注结果：人工 vs 两个模型评审 vs Φ v1 / v2，按分组（D/P/C）和任务族统计。

用法（远端）：
  python3 scripts/audit/analyze_human.py --human outputs/human_audit_v1/human_labels.json \
      --key outputs/human_audit_v1/key_hidden.jsonl
「不确定」的条目单独计数，不计入一致率。
"""
import argparse
import json
from collections import Counter, defaultdict

OURS = {"progress": "PROGRESS", "neutral": "NO_CHANGE", "regress": "REGRESS"}
VALID = ("PROGRESS", "NO_CHANGE", "REGRESS")


def rate(pairs):
    return f"{sum(a == b for a, b in pairs)}/{len(pairs)} = {sum(a == b for a, b in pairs) / len(pairs):.2f}" if pairs else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", required=True)
    ap.add_argument("--key", required=True)
    a = ap.parse_args()
    hum = {h["hid"]: h for h in json.load(open(a.human, encoding="utf-8"))}
    key = [json.loads(l) for l in open(a.key, encoding="utf-8")]
    out = {"n": len(key), "labeled": sum(1 for k in key if hum.get(k["hid"], {}).get("label")),
           "unsure": sum(1 for k in key if hum.get(k["hid"], {}).get("label") == "UNSURE"), "by_group": {}}
    for grp in ("D", "P", "C", "ALL"):
        ks = [k for k in key if (grp == "ALL" or k["group"] == grp) and hum.get(k["hid"], {}).get("label") in VALID]
        h = lambda k: hum[k["hid"]]["label"]  # noqa: E731
        res = {"n": len(ks),
               "human_vs_gpt": rate([(h(k), k["gpt"]) for k in ks]),
               "human_vs_claude": rate([(h(k), k["claude"]) for k in ks]),
               "human_vs_phi_v2": rate([(h(k), k["phi_v2"]) for k in ks if k.get("phi_v2")]),
               "human_vs_phi_v1": rate([(h(k), OURS.get(k["phi_v1"], k["phi_v1"])) for k in ks]),
               "human_dist": dict(Counter(h(k) for k in ks))}
        if grp == "P":
            # P 组：两评审一致但 Φ v2 不同 —— 人工更支持谁？
            res["human_sides_with_judges"] = sum(h(k) == k["gpt"] for k in ks)
            res["human_sides_with_phi_v2"] = sum(h(k) == k["phi_v2"] for k in ks)
            res["human_neither"] = sum(h(k) not in (k["gpt"], k["phi_v2"]) for k in ks)
        fam = defaultdict(list)
        for k in ks:
            fam[k["fam"]].append((h(k), k["phi_v2"]))
        res["human_vs_phi_v2_by_family"] = {f: rate(v) for f, v in fam.items()}
        out["by_group"][grp] = res
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
