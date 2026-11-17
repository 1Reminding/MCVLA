"""本地画 Φ 曲线（远端环境没有 matplotlib）。

用法：python scripts/analysis/plot_phi.py outputs/phi_v1/phi_arrays.npz outputs/phi_v1/trajectories.csv outputs/phi_v1/phi_curves.png
"""
import csv
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

arr = np.load(sys.argv[1])
rows = list(csv.DictReader(open(sys.argv[2])))
fams = ["mine", "kill", "craft", "smelt"]
titles = {"mine": "Mine (Embodied)", "kill": "Kill (Combat)", "craft": "Craft (GUI)", "smelt": "Smelt (GUI)"}
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8), sharey=True)
for ax, fam in zip(axes, fams):
    for r in rows:
        if r["fam"] != fam:
            continue
        y = arr[f"{fam}|{r['task']}|{r['rep']}"]
        ok = r["success"] == "True"
        ax.plot(np.arange(len(y)), y, lw=1.0, ls="-" if ok else "--",
                color="#1b7f5a" if ok else "#c0392b", alpha=0.7)
    n_ok = sum(1 for r in rows if r["fam"] == fam and r["success"] == "True")
    n = sum(1 for r in rows if r["fam"] == fam)
    ax.set_title(f"{titles[fam]}  ({n_ok}/{n} success)")
    ax.set_xlabel("env step")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("progress potential Φ")
axes[-1].plot([], [], color="#1b7f5a", label="success")
axes[-1].plot([], [], color="#c0392b", ls="--", label="failure")
axes[-1].legend(loc="lower right")
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=110)
print("saved", sys.argv[3])
