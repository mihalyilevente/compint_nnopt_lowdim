# Neural network weight optimisation in low-dimensional subspaces

Computational Intelligence course project. Instead of searching all 199,210 weights of a
784-200-200-10 MLP, every optimiser searches a small vector `z` in a random subspace,

    theta = theta0 + A z        (Li et al., 2018, "Measuring the Intrinsic Dimension of Objective Landscapes")

where `theta0` is the network's own initialisation and `A` is a fixed Gaussian matrix with
unit-length columns. Adam (gradient-based) is compared with four population methods - PSO,
a genetic algorithm (GA), the Grey Wolf Optimizer (GWO) and the Marine Predators Algorithm
(MPA) - for subspace dimensions d = 25 ... 1000 on MNIST and Fashion-MNIST.

## Results

Test accuracy, mean of 3 seeds, every population method with the same budget of ~256k
fitness evaluations ([MNIST runs](out_final/summary.csv), [Fashion-MNIST runs](out_final_fashionmnist/summary.csv)).

| d | MNIST Adam | GA | PSO | GWO | MPA | Fashion Adam | GA | PSO | GWO | MPA |
|---|---|---|---|---|---|---|---|---|---|---|
| 25 | 33.8 | 33.8 | 32.6 | 28.9 | **37.0** | 40.4 | 40.5 | 41.0 | 33.5 | **41.9** |
| 100 | **65.9** | 64.5 | 63.7 | 45.3 | 46.0 | **67.5** | 67.1 | 65.0 | 53.3 | 48.0 |
| 250 | **82.5** | 79.7 | 74.3 | 58.6 | 49.9 | **77.5** | 74.6 | 71.4 | 59.3 | 54.4 |
| 500 | **89.2** | 84.9 | 77.8 | 64.9 | 52.0 | **81.4** | 78.2 | 74.4 | 64.9 | 49.3 |
| 1000 | **92.5** | 89.0 | 81.1 | 71.0 | 32.6 | **83.7** | 79.2 | 74.0 | 68.9 | 46.1 |
| full network | 97.7 | | | | | 89.2 | | | | |

- **Intrinsic dimension:** Adam reaches 90% of the full network at d_int90 = 500 on both
  datasets ([figure](figures/final/slide_intrinsic_dim.png)).
- **GA** is the strongest population method, at most 4.5 points behind Adam, but needs a
  larger d; on Fashion-MNIST it never reaches the 90% line.
- **The best population method depends on d:** MPA at d = 25, GA from d = 100 on, on both datasets.
- **The harder dataset widens the gap:** PSO levels off from d = 500; MPA is unstable between seeds.
- **Fair settings matter:** the starting spread is a fixed distance from theta0 (not per
  coordinate), the budget is fixed, and there is no early stopping (GWO and MPA explore first).

Figures: [`figures/final/`](figures/final) and [`figures/final_fashionmnist/`](figures/final_fashionmnist).

## Repository layout

| Path | Contents |
| --- | --- |
| `run.py` | Command-line runner: one folder per run with config, metrics, summary and final weights |
| `models/` | `mnist_mlp.py`, `lenet5.py`, `vector_mlp.py` (the subspace wrapper) |
| `optimizers/` | `pso.py`, `ga.py`, `gwo.py`, `mpa.py` |
| `utils/` | data loading, stratified validation split, training loop, batched fitness function |
| `scripts/` | data download, smoke test, final protocol (`final_runs.ps1` / `.sh`, `run_parallel.sh`), summary and plots |
| `tests/` | 48 unit and end-to-end tests |
| `out_final/`, `out_final_fashionmnist/` | every final run (MNIST, Fashion-MNIST) |
| `docs/` | [review of the original prototype](docs/REVIEW.md), [setup check](docs/SETUP_RESULTS.md), [status and next steps](docs/TODO.md) |
| `main.ipynb`, `data.ipynb` | the original exploration notebooks (historical, see below) |

## Setup (Windows, PowerShell, repository root)

Tested with Python 3.11.9 on Windows 11 and an RTX 3060 Laptop GPU (6 GB).

```powershell
git clone https://github.com/mihalyilevente/compint_nnopt_lowdim.git
cd compint_nnopt_lowdim
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe scripts/smoke_test.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`requirements.txt` pins the direct dependencies; `requirements-lock-win-py311.txt` records
the full Windows environment. For a CPU-only machine use the index
`https://download.pytorch.org/whl/cpu`. On Linux images that already ship PyTorch 2.x
(e.g. RunPod) only `pandas` and `matplotlib` need installing.

**Data.** `prepare_data.py` downloads the official MNIST and Fashion-MNIST archives, checks
their MD5 sums and writes label-first CSVs to `data/mnist/` and `data/fashionmnist/`
(`--dataset mnist|fashionmnist` for one only). Data, environments and pilot results are
ignored by git.

## Reproducing the results

The final protocol: population 256, starting distance ||z|| = 8.66 from theta0, ~256k
fitness evaluations per run (MPA evaluates twice per iteration, so it gets half the
iterations), no early stopping, 3 seeds, d = 25, 100, 250, 500, 1000, test set evaluated once.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\final_runs.ps1                         # MNIST -> out_final
powershell -ExecutionPolicy Bypass -File scripts\final_runs.ps1 -Dataset fashionmnist   # -> out_final_fashionmnist
```

On Linux, `scripts/final_runs.sh` runs the same protocol and `scripts/run_parallel.sh`
spreads the dimensions over all GPUs of a machine (`--dims` and `--skip-full` split it
across several machines). Interrupted runs resume: completed runs are skipped.

The intrinsic-dimension curve adds Adam runs at more values of d:

```powershell
.\.venv\Scripts\python.exe run.py --optimizer adam --lr 0.03 --epochs 30 --dims 1 2 5 10 50 200 2000 --seeds 0 1 2 --eval-test --skip-completed --dataset mnist --out out_final
```

Summaries and figures:

```powershell
.\.venv\Scripts\python.exe scripts/summarize_runs.py --out out_final          # table, out_final/summary.csv
.\.venv\Scripts\python.exe scripts/plot_runs.py --runs out_final --fig-dir figures/final --clean-only
.\.venv\Scripts\python.exe scripts/plot_slides.py [--dataset fashionmnist]   # presentation charts
.\.venv\Scripts\python.exe scripts/plot_dint.py                               # intrinsic-dimension chart
```

## Running single experiments

```powershell
.\.venv\Scripts\python.exe run.py --mode full --optimizer adam --eval-test
.\.venv\Scripts\python.exe run.py --optimizer pso --dims 100 --population 256 --max-iter 1000 --init-norm 8.66 --pop-patience 100000
.\.venv\Scripts\python.exe run.py --optimizer ga --dims 100 --population 256 --max-iter 1000 --init-norm 8.66 --ga-sigma-norm 5 --pop-patience 100000
```

Every run writes a new folder with `config.json` (all arguments, seeds, git commit,
package versions, data hashes), `metrics.csv` (per epoch or per fitness call),
`summary.json` (final metrics, time, evaluations, peak GPU memory, status) and the final
weights. `--seeds s` sets the model initialisation to `s`, the projection to `s + 10000`
and the optimiser to `s + 20000`; the validation split (10% of the training set,
stratified) is fixed. `--init-norm` and `--ga-sigma-norm` set lengths in weight space, so
they mean the same at every d. Run `python run.py -h` for all options.

## The original notebooks

`main.ipynb` and `data.ipynb` are the original prototype and are kept for reference. They
predate the fixes described in [docs/REVIEW.md](docs/REVIEW.md): the notebook validated on
the test set and used the earlier subspace construction (`legacy=True` in `VectorMLP`). Use
`run.py` for results.

## Credits

The original prototype - notebooks, the MLP and LeNet-5 models, the first subspace
wrapper, PSO, GA and the batched fitness function - was written by Márton Páll. It was
then reviewed and fixed, extended with GWO and MPA, the experiment runner, tests and the
final experiments.
