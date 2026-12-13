"""调试：打印若干抽查条目对应片段内 Φ 各分量的逐步数值。
用法：python scripts/audit/trace_items.py --audit outputs/audit_v3 a010 a455 ...
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), os.environ["OPENHA_ROOT"]]
from mcvla.credit import phi as P  # noqa: E402
from mcvla.state import gui_parser as gp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", default="outputs/audit_v3")
    ap.add_argument("ids", nargs="+")
    a = ap.parse_args()
    key = {k["id"]: k for k in map(json.loads, open(Path(a.audit) / "key.jsonl"))}
    from openagents.agents.base_agent import MineCraftAgent

    mapper, tr = MineCraftAgent.init_action_mapper_and_transformer()
    t_break = pickle.load(open("outputs/phi_v2/components.pkl", "rb")).get("__t_break__", {})
    for i in a.ids:
        k = key[i]
        d = Path("outputs") / k["traj"]
        rows = [json.loads(l) for l in open(d / "steps.jsonl")]
        target = k["task"].split(":", 1)[1]
        fam = k["fam"]
        print(f"===== {i} {fam} {k['task']} seg [{k['s']},{k['e']}) v1={k['label']}")
        if fam == "mine":
            c = P.components_mine(rows, target, P.decode_attack(rows, mapper, tr), t_break)
            names = {}
            for r in rows[k["s"] - 1:k["e"]]:
                for v in (r.get("voxels") or []):
                    names[v["type"]] = names.get(v["type"], 0) + 1
            print("  voxel types near target name:", {n: c_ for n, c_ in names.items() if target.split("_")[-1] in n})
        elif fam == "kill":
            c = P.components_kill(rows, target, P.decode_attack(rows, mapper, tr))
            ms = {}
            for r in rows:
                for m in (r.get("mobs") or []):
                    ms[m.get("name")] = ms.get(m.get("name"), 0) + 1
            print("  mob names over episode:", ms, "diag:", c["diag"])
        else:
            frames = {int(p.stem): np.asarray(Image.open(p).convert("RGB")) for p in (d / "frames").glob("*.jpg")}
            recs = [r for r in P.load_recipes(os.environ["OPENHA_ROOT"], target) if (r.kind == "smelting") == (fam == "smelt")]
            print("  recipes:", [(r.kind, r.h, r.w, [str(x[2]) for x in r.cells][:3] or r.ingredients) for r in recs])
            c = P.components_gui(rows, target, recs, frames, fam == "smelt")
            bank = gp.IconBank()
            for r in rows[: k["e"]]:
                img = frames.get(r["step"])
                if img is None:
                    continue
                p = gp.parse(img, bank, r["inventory"])
                if r["step"] in (k["s"], (k["s"] + k["e"]) // 2, k["e"]) and p:
                    print("   parse@", r["step"], {kk: p.get(kk) for kk in ("layout", "grid", "input", "fuel", "result_filled", "lit", "arrow_progress")})
            print("   bank:", sorted(bank.bank))
        phi = P.combine(fam, c)
        comps = [x for x in c if isinstance(c[x], np.ndarray) and x not in ("done", "phase")]
        for t in range(k["s"] - 1, k["e"], max(1, (k["e"] - k["s"]) // 6)):
            print(f"   t={t + 1:4d} phi={phi[t]:+.3f} " + " ".join(f"{x}={c[x][t]:.2f}" for x in comps) + f" phase={c['phase'][t]}")


if __name__ == "__main__":
    main()
