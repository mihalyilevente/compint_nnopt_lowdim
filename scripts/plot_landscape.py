"""Loss-landscape pictures for the presentation (needs PyTorch; a few minutes on a GPU).

Left:  d = 2, the whole search space around theta0 (z = 0), with Adam's solution marked.
Right: d = 1000, a 2D slice through GA's and Adam's solutions of the same seed (same theta0
       and projection A): horizontal axis = the line from GA's solution to Adam's,
       vertical axis = a random direction orthogonal to it.
Colour: training cross-entropy on 2000 training images (the first 2000 of the runs' fitness
subset), log scale, shared by both panels. The grid values are cached in
figures/final/landscape_data.npz; --recompute evaluates them again.

Usage (repository root): python scripts/plot_landscape.py [--grid 400] [--recompute]
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "figures/final/landscape_data.npz"
FIG = ROOT / "figures/final/slide_landscape.png"


def find_run(optimizer, dim, seed=0, out="out_final"):
    for cfg_path in sorted((ROOT / out).glob("*/config.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg["args"]["optimizer"] == optimizer and cfg["dim"] == dim and cfg["seed"] == seed:
            summary = json.loads(cfg_path.with_name("summary.json").read_text(encoding="utf-8"))
            if summary.get("status") == "completed":
                return cfg, cfg_path.parent
    raise SystemExit(f"no completed {optimizer} run with d={dim}, seed={seed} in {out}")


def namespace(cfg):
    return SimpleNamespace(**dict(cfg["args"], data_root=ROOT / "data"))


def loss_grid(model, center, u, v, a_vals, b_vals, loader, device, block=4096):
    import torch
    from utils.fitness_function import FitnessFunction
    """Training loss at center + a*u + b*v for every (a, b); rows follow b, columns follow a."""
    grid_a, grid_b = np.meshgrid(a_vals, b_vals)
    points = np.stack([grid_a.ravel(), grid_b.ravel()], axis=1)
    fitness = FitnessFunction(model, loader, 64, device, metric="neg_ce")
    center, u, v = center.to(device), u.to(device), v.to(device)
    losses = []
    for start in range(0, len(points), block):
        p = torch.tensor(points[start:start + block], dtype=torch.float32, device=device)
        z = center[None] + p[:, :1] * u[None] + p[:, 1:] * v[None]
        losses.append((-fitness(z)).cpu().numpy())
        print(f"  {min(start + block, len(points))}/{len(points)} points", end="\r", flush=True)
    print()
    return np.concatenate(losses).reshape(grid_a.shape)


def compute(n):
    # PyTorch is only needed here; plotting from the cache works without it.
    import torch
    from torch.utils.data import DataLoader, Subset
    import run
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg2, dir2 = find_run("adam", 2)
    cfg_adam, dir_adam = find_run("adam", 1000)
    cfg_ga, dir_ga = find_run("ga", 1000)
    assert cfg_adam["seeds"]["init"] == cfg_ga["seeds"]["init"] and cfg_adam["seeds"]["proj"] == cfg_ga["seeds"]["proj"]
    data = run.load_data(namespace(cfg2))
    pool = data["train_idx"]
    chosen = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(cfg2["seeds"]["opt"]))[:2000]]
    loader = DataLoader(Subset(data["train"].dataset, chosen.tolist()), batch_size=2000)

    # d = 2: the whole space around theta0
    model2 = run.build_model(namespace(cfg2), 2, cfg2["seeds"]).to(device)
    z_adam2 = torch.load(dir2 / "z.pt", map_location="cpu")["z"].float()
    radius = float(max(15.0, 1.5 * z_adam2.abs().max()))
    axis2 = np.linspace(-radius, radius, n)
    print(f"d = 2 grid, radius {radius:.1f}")
    loss2 = loss_grid(model2, torch.zeros(2), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), axis2, axis2, loader, device)

    # d = 1000: slice through GA's and Adam's solutions
    model = run.build_model(namespace(cfg_adam), 1000, cfg_adam["seeds"]).to(device)
    z_adam = torch.load(dir_adam / "z.pt", map_location="cpu")["z"].float()
    z_ga = torch.load(dir_ga / "z.pt", map_location="cpu")["z"].float()
    diff = z_adam - z_ga
    dist = float(diff.norm())
    u = diff / dist
    r = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    r = r - (r @ u) * u
    v = r / r.norm()
    axis_a = np.linspace(-0.6 * dist, 1.6 * dist, n)
    axis_b = np.linspace(-1.1 * dist, 1.1 * dist, n)
    print(f"d = 1000 slice, distance GA -> Adam {dist:.2f}")
    loss1000 = loss_grid(model, z_ga, u, v, axis_a, axis_b, loader, device)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, loss2=loss2, axis2=axis2, z_adam2=z_adam2.numpy(), loss1000=loss1000,
             axis_a=axis_a, axis_b=axis_b, dist=dist)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    d = np.load(CACHE)
    navy, orange = "#14213D", "#D9622B"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.labelcolor": navy,
                         "xtick.color": "#4A5568", "ytick.color": "#4A5568"})
    vmin = float(min(d["loss2"].min(), d["loss1000"].min()))
    vmax = float(np.percentile(np.concatenate([d["loss2"].ravel(), d["loss1000"].ravel()]), 99))
    norm = LogNorm(vmin=vmin, vmax=vmax)
    levels = np.geomspace(vmin, vmax, 12)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=150, gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor("#FBFBF8")

    ax = axes[0]
    a2 = d["axis2"]
    im = ax.imshow(d["loss2"], origin="lower", extent=[a2[0], a2[-1], a2[0], a2[-1]], cmap="viridis", norm=norm, aspect="equal")
    ax.contour(a2, a2, d["loss2"], levels=levels, colors="white", linewidths=0.6, alpha=0.6)
    ax.plot(0, 0, "X", ms=13, color="white", mec=navy, label="start (θ₀)")
    z2 = d["z_adam2"]
    ax.plot(z2[0], z2[1], "*", ms=20, color=orange, mec="white", label="Adam solution")
    ax.text(0, 9.5, f"loss {d['loss2'].min():.2f}–{d['loss2'].max():.2f} everywhere\n≈ random guessing (2.30)",
            ha="center", va="center", color="white", fontsize=14, fontweight="bold")
    ax.set_title("d = 2: the whole search space", color=navy, fontsize=15)
    ax.set_xlabel("z₁"); ax.set_ylabel("z₂")
    ax.legend(loc="lower left", fontsize=11, framealpha=0.85)

    ax = axes[1]
    aa, bb, dist = d["axis_a"], d["axis_b"], float(d["dist"])
    ax.imshow(d["loss1000"], origin="lower", extent=[aa[0], aa[-1], bb[0], bb[-1]], cmap="viridis", norm=norm, aspect="equal")
    ax.contour(aa, bb, d["loss1000"], levels=levels, colors="white", linewidths=0.6, alpha=0.6)
    ax.plot(0, 0, "o", ms=13, color="white", mec=navy, label="GA solution")
    ax.plot(dist, 0, "*", ms=20, color=orange, mec="white", label="Adam solution")
    j0 = int(np.argmin(abs(bb))); ig = int(np.argmin(abs(aa))); ia = int(np.argmin(abs(aa - dist)))
    line = d["loss1000"][j0]; k = ig + int(np.argmax(line[ig:ia + 1]))
    ax.annotate(f"{line[ig]:.2f}", (0, 0), xytext=(0, 0.16 * dist), ha="center", color="white", fontsize=13, fontweight="bold")
    ax.annotate(f"{line[ia]:.2f}", (dist, 0), xytext=(dist, 0.16 * dist), ha="center", color="white", fontsize=13, fontweight="bold")
    ax.annotate(f"ridge {line[k]:.2f}", (aa[k], 0), xytext=(aa[k], -0.24 * dist), ha="center", color="white", fontsize=13,
                fontweight="bold", arrowprops=dict(arrowstyle="->", color="white", lw=1.2))
    ax.set_title("d = 1000: a 2D slice through GA’s and Adam’s solutions", color=navy, fontsize=15)
    ax.set_xlabel("direction GA → Adam"); ax.set_ylabel("random direction")
    ax.legend(loc="lower left", fontsize=11, framealpha=0.85)

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("training loss (cross-entropy, log scale)")
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print("wrote", FIG, "| loss range", round(vmin, 3), "-", round(vmax, 3),
          "| d=2 min", round(float(d["loss2"].min()), 3), "| d=1000 min", round(float(d["loss1000"].min()), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=int, default=400, help="points per axis")
    ap.add_argument("--recompute", action="store_true")
    opts = ap.parse_args()
    if opts.recompute or not CACHE.exists():
        compute(opts.grid)
    plot()


if __name__ == "__main__":
    main()
