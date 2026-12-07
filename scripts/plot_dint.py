"""Intrinsic-dimension chart (Li et al. 2018 style) for the presentation.

Adam's test accuracy relative to the full network (mean over 3 seeds, error bars = std
of the ratio) against d, for MNIST and Fashion-MNIST, from out_final*/ runs. The first
measured d reaching 90% (d_int90) is highlighted. A lighter line shows an independent
implementation's single-seed values (team notebook: random theta0, up to 100 epochs),
which also covers d = 5000 and 10000 on MNIST.

Usage (repository root): python scripts/plot_dint.py
"""
import glob
import json
import os
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(Path(__file__).resolve().parents[1])

# Independent implementation (team notebook, legacy random theta0, 1 seed): relative test accuracy.
INDEPENDENT = {
    "mnist": ([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
              [0.1065, 0.1042, 0.1263, 0.1920, 0.2845, 0.5200, 0.6627, 0.8060, 0.9153, 0.9541, 0.9743, 0.9940, 1.0003]),
    "fashionmnist": ([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000],
                     [0.1148, 0.1148, 0.1148, 0.1202, 0.3414, 0.6812, 0.8075, 0.8700, 0.9395, 0.9644, 0.9807]),
}
NAVY, LIGHT, GREY = "#14213D", "#9AA5C4", "#8A94A6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#4A5568", "axes.labelcolor": NAVY, "xtick.color": "#4A5568", "ytick.color": "#4A5568"})

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), dpi=150, sharey=True)
fig.patch.set_facecolor("#FBFBF8")
for ax, (ds, out, title) in zip(axes, [("mnist", "out_final", "MNIST"), ("fashionmnist", "out_final_fashionmnist", "Fashion-MNIST")]):
    ax.set_facecolor("#FBFBF8")
    acc = {}
    for s in glob.glob(f"{out}/*/summary.json"):
        c = json.load(open(s.replace("summary.json", "config.json")))
        if c["args"]["optimizer"] == "adam":
            acc.setdefault(c["dim"] or -1, []).append(json.load(open(s))["test_acc"])
    base = st.mean(acc.pop(-1))
    dims = sorted(acc)
    rel = [st.mean(acc[d]) / base for d in dims]
    err = [st.stdev(acc[d]) / base for d in dims]
    ax.axhline(1.0, color=GREY, lw=1.2); ax.axhline(0.9, color=GREY, ls="--", lw=1.2)
    xi, yi = INDEPENDENT[ds]
    ax.plot(xi, yi, color=LIGHT, lw=1.8, ls="--", marker="o", ms=6, mfc="#FBFBF8", mec=LIGHT, label="independent implementation (1 seed)")
    ax.errorbar(dims, rel, yerr=err, color=NAVY, lw=2.6, marker="o", ms=7, capsize=3, label="this work: Adam, 3 seeds")
    i90 = next(i for i, r in enumerate(rel) if r >= 0.9)
    ax.plot(dims[i90], rel[i90], "o", ms=13, color="#D9622B", zorder=5)
    ax.annotate(f"d_int90 = {dims[i90]}", (dims[i90], rel[i90]), xytext=(dims[i90] * 0.9, 0.62), fontsize=15, color="#B44D1C",
                fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", color="#B44D1C", lw=1.5))
    if ds == "mnist":
        ax.annotate("100% at d ≈ 10000", (10000, 1.0), xytext=(1800, 1.06), fontsize=13, color="#4A5568",
                    arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))
    ax.set_xscale("log"); ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1", "10", "100", "1000", "10000"])
    ax.set_xlim(0.7, 15000); ax.set_ylim(0, 1.12)
    ax.set_title(f"{title} (full network {base * 100:.1f}%)", fontsize=15, color=NAVY)
    ax.set_xlabel("subspace dimension d (log scale)"); ax.grid(axis="y", color="#E3E1DA")
axes[0].set_ylabel("accuracy relative to full network")
axes[0].legend(loc="lower right", frameon=False, fontsize=12)
fig.tight_layout()
fig.savefig("figures/final/slide_intrinsic_dim.png", facecolor=fig.get_facecolor())
print("wrote figures/final/slide_intrinsic_dim.png")
