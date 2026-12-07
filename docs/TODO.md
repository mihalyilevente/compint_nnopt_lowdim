# Status and next steps

The original development plan (prepared after the [review](REVIEW.md) of the prototype) is
complete, apart from the items under "Not done".

## Done

| Item | Where |
| --- | --- |
| Best checkpoint copied, PSO global best and patience fixed, GA truncation selection and best-genome copy fixed | `utils/train_model.py`, `optimizers/pso.py`, `optimizers/ga.py`, `utils/ga_utils.py`, `tests/test_p0_fixes.py` |
| Subspace matches Li et al.: theta0 = the model's initialisation, unit-length columns, separate projection seed (`legacy=True` keeps the old version) | `models/vector_mlp.py`, `tests/test_subspace.py` |
| Seeded, stratified validation split; test set evaluated only at the end | `utils/data_split.py`, `run.py --eval-test` |
| Experiment runner with per-run config, metrics, summary, seeds, git commit, data hashes; resumable | `run.py`, `tests/test_runner.py` |
| GWO and MPA | `optimizers/gwo.py`, `optimizers/mpa.py`, `tests/test_gwo_mpa.py` |
| Fair protocol: fixed starting distance, fixed evaluation budget, no early stopping | `scripts/final_runs.ps1`, `scripts/final_runs.sh` |
| Final runs on MNIST and Fashion-MNIST (78 + 78), intrinsic-dimension sweep for Adam (d = 1 ... 2000) | `out_final/`, `out_final_fashionmnist/` |
| Summary table and figures | `scripts/summarize_runs.py`, `scripts/plot_runs.py`, `scripts/plot_slides.py`, `scripts/plot_dint.py` |

## Not done / next steps

- **LeNet-5** in the subspace: supported by `run.py --model lenet`, not run in the final
  protocol (batched convolutions are 10-15x slower than the MLP).
- **Gradient-estimating methods** (Evolution Strategies, CMA-ES) as a bridge between Adam
  and the population methods.
- **More tuning for GWO and MPA**: only the starting distance was tuned; MPA's random
  jumps were adapted to a search space without bounds.
- **GA with a shrinking mutation step.**
- **More seeds and confidence intervals** (3 seeds per setting so far).
- **Choosing d automatically** during the search (beyond the course scope).

Measured thresholds depend on the optimiser and its budget: a method failing at some d
does not prove that the subspace contains no good network.
