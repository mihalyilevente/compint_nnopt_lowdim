"""Presentation charts from the final runs (out_final/).

Writes figures/final/slide_accuracy_vs_d.png (test accuracy vs d, mean +/- std over
seeds, full-network baseline and its 90% line) and figures/final/slide_convergence_d1000.png
(best training loss vs fitness evaluations at d = 1000, mean with min-max band).

Usage (repository root): python scripts/plot_slides.py [--dataset mnist|fashionmnist]
(fashionmnist reads out_final_fashionmnist/ and writes to figures/final_fashionmnist/)
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])  # paths below are relative to the repository root
import argparse
_ap = argparse.ArgumentParser(); _ap.add_argument("--dataset", choices=["mnist", "fashionmnist"], default="mnist")
DATASET = _ap.parse_args().dataset
OUT = "out_final" if DATASET == "mnist" else f"out_final_{DATASET}"
FIG = "figures/final" if DATASET == "mnist" else f"figures/final_{DATASET}"
import json, glob, csv, statistics as st
from collections import defaultdict
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#4A5568", "axes.labelcolor": "#14213D", "xtick.color": "#4A5568", "ytick.color": "#4A5568"})
COL = {"adam": "#14213D", "ga": "#D9622B", "pso": "#2F6FB3", "gwo": "#2E9E6B", "mpa": "#8A5CC2"}
NAME = {"adam": "Adam (gradient)", "ga": "GA", "pso": "PSO", "gwo": "GWO", "mpa": "MPA"}
acc = defaultdict(list); runs = defaultdict(list); full = []
for d in glob.glob(f"{OUT}/*/"):
    s = json.load(open(d + "summary.json")); c = json.load(open(d + "config.json")); o = c["args"]["optimizer"]
    if c["dim"] is None: full.append(s["test_acc"]); continue
    acc[(o, c["dim"])].append(s["test_acc"]); runs[(o, c["dim"])].append(d)
base = st.mean(full)
fig, ax = plt.subplots(figsize=(12, 6.4), dpi=150)
fig.patch.set_facecolor("#FBFBF8"); ax.set_facecolor("#FBFBF8")
dims = [25, 100, 250, 500, 1000]
ax.axhline(base, color="#14213D", ls="--", lw=1.2); ax.text(21, base + 0.012, f"full network {base*100:.1f}%", va="bottom", fontsize=13, color="#14213D")
ax.axhline(0.9 * base, color="#8A94A6", ls=":", lw=1.5); ax.text(21, 0.9 * base + 0.012, f"90% of full network ({0.9*base*100:.1f}%)", va="bottom", fontsize=13, color="#4A5568")
for o in ["adam", "ga", "pso", "gwo", "mpa"]:
    m = [100 * st.mean(acc[(o, d)]) for d in dims]; s = [100 * st.stdev(acc[(o, d)]) for d in dims]
    ax.errorbar(dims, np.array(m) / 100, yerr=np.array(s) / 100, color=COL[o], marker="o", ms=7, lw=2.6 if o in ("adam", "ga") else 2, capsize=4, label=NAME[o])
    ax.text(1030, m[-1] / 100 + 0, f"{NAME[o].split(' ')[0]} {m[-1]:.1f}%", color=COL[o], va="center", fontsize=13, fontweight="bold")
ax.set_xscale("log"); ax.set_xticks(dims); ax.set_xticklabels([str(d) for d in dims]); ax.minorticks_off()
ax.set_xlim(20, 1600); ax.set_ylim(0.2, 1.0); ax.set_yticks(np.arange(0.2, 1.01, 0.2)); ax.set_yticklabels([f"{int(v*100)}%" for v in np.arange(0.2, 1.01, 0.2)])
ax.set_xlabel("subspace dimension d (log scale)"); ax.set_ylabel("test accuracy"); ax.grid(axis="y", color="#E3E1DA")
fig.tight_layout(); fig.savefig(f"{FIG}/slide_accuracy_vs_d.png", facecolor=fig.get_facecolor()); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 6.4), dpi=150)
fig.patch.set_facecolor("#FBFBF8"); ax.set_facecolor("#FBFBF8")
for o in ["ga", "pso", "gwo", "mpa"]:
    curves = []
    for d in runs[(o, 1000)]:
        rows = [r for r in csv.DictReader(open(d + "metrics.csv")) if r["kind"] == "iteration"]
        curves.append(np.array([[float(r["candidate_evals"]), -float(r["best_fitness"])] for r in rows]))
    n = min(len(c) for c in curves); x = curves[0][:n, 0] / 1000; Y = np.stack([c[:n, 1] for c in curves])
    ax.plot(x, Y.mean(0), color=COL[o], lw=2.6, label=NAME[o]); ax.fill_between(x, Y.min(0), Y.max(0), color=COL[o], alpha=0.15, lw=0)
    ax.text(x[-1] + 3, Y.mean(0)[-1], NAME[o], color=COL[o], va="center", fontsize=14, fontweight="bold")
# Adam reference: training loss at the epoch Adam kept (best validation loss), mean over seeds.
adam_loss = []
for d in runs[("adam", 1000)]:
    epochs = [r for r in csv.DictReader(open(d + "metrics.csv")) if r["kind"] == "epoch"]
    best = min(epochs, key=lambda r: float(r["val_loss"]))
    adam_loss.append(float(best["train_loss"]))
ax.axhline(st.mean(adam_loss), color=COL["adam"], ls="--", lw=2.2)
ax.text(4, st.mean(adam_loss) - 0.03, f"Adam (gradient-based): final training loss {st.mean(adam_loss):.2f}; uses gradients, not fitness evaluations",
        color=COL["adam"], va="top", fontsize=12)
ax.set_ylim(bottom=min(ax.get_ylim()[0], st.mean(adam_loss) - 0.15))
print("adam train loss", [round(v, 3) for v in adam_loss])
ax.set_xlabel("fitness evaluations (thousands)"); ax.set_ylabel("best training loss (cross-entropy)")
ax.set_xlim(0, 285); ax.grid(axis="y", color="#E3E1DA")
fig.tight_layout(); fig.savefig(f"{FIG}/slide_convergence_d1000.png", facecolor=fig.get_facecolor()); plt.close(fig)
print("ok", round(base, 4))
