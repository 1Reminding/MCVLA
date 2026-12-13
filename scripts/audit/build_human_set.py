"""从 audit_v3 中挑选人工标注的条目，生成一个离线可用的标注网页。

挑选（固定随机种子，按任务族尽量均衡）：
  - D 组：两个主评审意见不一致的条目（估计评审本身的错误、裁决模糊样本）
  - P 组：两个主评审一致、但与 Φ v2 不一致的条目（检验到底是 Φ 错还是评审错）
  - C 组：两个主评审与 Φ v2 三者一致的条目（对照组，估计「大家都同意」时的真实准确率）
标注者看不到任何标签与分组。

用法（远端）：python scripts/audit/build_human_set.py --audit outputs/audit_v3 --eval outputs/audit_v3/eval_v2_all.jsonl \
        --out outputs/human_audit_v1 --n-d 25 --n-p 25 --n-c 10
"""
import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

LABELS = ("PROGRESS", "NO_CHANGE", "REGRESS")
FAMS = ("mine", "kill", "craft", "smelt")


def pick(pool, n, rng):
    """按任务族轮流抽取，尽量均衡。"""
    by = defaultdict(list)
    for x in pool:
        by[x["fam"]].append(x)
    for v in by.values():
        rng.shuffle(v)
    out = []
    while len(out) < n and any(by.values()):
        for f in FAMS:
            if by[f] and len(out) < n:
                out.append(by[f].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="outputs/audit_v3")
    ap.add_argument("--eval", default="outputs/audit_v3/eval_v2_all.jsonl")
    ap.add_argument("--out", default="outputs/human_audit_v1")
    ap.add_argument("--n-d", type=int, default=25)
    ap.add_argument("--n-p", type=int, default=25)
    ap.add_argument("--n-c", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    root, out = Path(a.audit), Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    items = {j["id"]: j for j in map(json.loads, open(root / "items.jsonl"))}
    key = {j["id"]: j for j in map(json.loads, open(root / "key.jsonl"))}
    j0 = {j["id"]: j for j in map(json.loads, open(root / "judge_gpt-6_1-sol.jsonl"))}
    j1 = {j["id"]: j for j in map(json.loads, open(root / "judge_claude-opus-5-5.jsonl"))}
    ev = {j["id"]: j for j in map(json.loads, open(a.eval))}

    D, Pg, C = [], [], []
    for i in items:
        a0, a1 = j0.get(i, {}).get("label"), j1.get(i, {}).get("label")
        if a0 not in LABELS or a1 not in LABELS:
            continue
        rec = {"id": i, "fam": key[i]["fam"]}
        if a0 != a1:
            D.append(rec)
        elif i in ev and ev[i]["new"] != a0:
            Pg.append(rec)
        elif i in ev and ev[i]["new"] == a0:
            C.append(rec)
    rng = random.Random(a.seed)
    chosen = [("D", x) for x in pick(D, a.n_d, rng)] + [("P", x) for x in pick(Pg, a.n_p, rng)] + \
             [("C", x) for x in pick(C, a.n_c, rng)]
    rng.shuffle(chosen)

    pub, hidden = [], []
    for n, (grp, x) in enumerate(chosen):
        i = x["id"]
        hid = f"h{n:02d}"
        shutil.copy(root / items[i]["image"], out / "img" / f"{hid}.png")
        it = items[i]
        pub.append({"hid": hid, "image": f"img/{hid}.png", "task": it["task"], "n_steps": it["n_steps"],
                    "seconds": it["seconds"], "gui": it["gui"], "actions": it["actions"]})
        hidden.append({"hid": hid, "audit_id": i, "group": grp, "fam": x["fam"], "task": key[i]["task"],
                       "gpt": j0[i]["label"], "claude": j1[i]["label"],
                       "phi_v2": ev.get(i, {}).get("new"), "phi_v1": key[i]["label"]})
    json.dump(pub, open(out / "items_public.json", "w"), indent=1, ensure_ascii=False)
    with open(out / "key_hidden.jsonl", "w") as f:
        for h in hidden:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    tpl = (Path(__file__).resolve().parent / "human_label_template.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(tpl.replace("__ITEMS_JSON__", json.dumps(pub, ensure_ascii=False)), encoding="utf-8")
    print("pools: D", len(D), "P", len(Pg), "C", len(C), "| chosen", len(pub))


if __name__ == "__main__":
    main()
