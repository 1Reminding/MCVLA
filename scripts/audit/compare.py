"""比较评审结果与 Φ 标签：三分类一致率、Cohen's kappa、二分类（推进 vs 非推进）一致率、混淆矩阵、分任务族。

用法：python scripts/audit/compare.py outputs/audit_v1 judge_qwen.jsonl [judge_claude.jsonl judge_self.jsonl ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import LABELS, OURS_TO_JUDGE  # noqa: E402


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def report(root: Path, judge_file: str, key: dict) -> dict:
    ans = {j["id"]: j for j in map(json.loads, open(root / judge_file))}
    pairs, rows = [], []
    for iid, k in key.items():
        j = ans.get(iid)
        if not j or j.get("label") not in LABELS:
            continue
        ours = OURS_TO_JUDGE[k["label"]]
        pairs.append((ours, j["label"]))
        rows.append((k["fam"], ours, j["label"]))
    binp = [(a == "PROGRESS", b == "PROGRESS") for a, b in pairs]
    out = {
        "judge": judge_file, "n": len(pairs), "unanswered": len(key) - len(pairs),
        "agree_3class": round(sum(a == b for a, b in pairs) / max(len(pairs), 1), 3),
        "kappa_3class": kappa(pairs),
        "agree_progress_vs_not": round(sum(a == b for a, b in binp) / max(len(binp), 1), 3),
        "kappa_progress_vs_not": kappa(binp),
        "confusion(ours->judge)": {f"{a}->{b}": c for (a, b), c in sorted(Counter(pairs).items())},
        "by_family_agree": {},
    }
    for fam in ("mine", "kill", "craft", "smelt"):
        fr = [(a, b) for f, a, b in rows if f == fam]
        if fr:
            out["by_family_agree"][fam] = f"{sum(a == b for a, b in fr)}/{len(fr)}"
    return out


def main():
    root = Path(sys.argv[1])
    key = {k["id"]: k for k in map(json.loads, open(root / "key.jsonl"))}
    res = [report(root, f, key) for f in sys.argv[2:] if (root / f).exists()]
    # 评审者之间的一致性（衡量任务本身的模糊程度）
    if len(sys.argv) > 3:
        files = [f for f in sys.argv[2:] if (root / f).exists()]
        ans = {f: {j["id"]: j.get("label") for j in map(json.loads, open(root / f))} for f in files}
        for i in range(len(files)):
            for jx in range(i + 1, len(files)):
                ids = [x for x in key if ans[files[i]].get(x) in LABELS and ans[files[jx]].get(x) in LABELS]
                pairs = [(ans[files[i]][x], ans[files[jx]][x]) for x in ids]
                res.append({"inter_judge": f"{files[i]} vs {files[jx]}", "n": len(pairs),
                            "agree_3class": round(sum(a == b for a, b in pairs) / max(len(pairs), 1), 3),
                            "kappa_3class": kappa(pairs)})
    print(json.dumps(res, indent=1))
    json.dump(res, open(root / "compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()
