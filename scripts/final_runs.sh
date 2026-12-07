#!/usr/bin/env bash
# Linux version of final_runs.ps1 (same protocol): population 256, initial ||z|| = 8.66,
# ~256k fitness evaluations per run, no early stopping, 3 seeds, test set evaluated.
#
# Usage (from anywhere):
#   scripts/final_runs.sh [--dataset mnist|fashionmnist] [--dims "25,100"] [--skip-full] [--no-report] [--python python3]
# Interrupted? Run the same command again: completed runs are skipped (--skip-completed).
# Several GPUs: scripts/run_parallel.sh starts one copy of this script per GPU.
set -u

DATASET=mnist
DIMS="25,100,250,500,1000"
SKIP_FULL=0
REPORT=1
PY="${PYTHON:-python3}"
while [ $# -gt 0 ]; do
    case "$1" in
        --dataset) DATASET="$2"; shift 2 ;;
        --dims) DIMS="$2"; shift 2 ;;
        --skip-full) SKIP_FULL=1; shift ;;
        --no-report) REPORT=0; shift ;;
        --python) PY="$2"; shift 2 ;;
        -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$DATASET" in mnist|fashionmnist) ;; *) echo "--dataset must be mnist or fashionmnist" >&2; exit 2 ;; esac

cd "$(dirname "$0")/.." || exit 1
if [ "$DATASET" = mnist ]; then OUT=out_final; FIGS=figures/final; else OUT="out_final_$DATASET"; FIGS="figures/final_$DATASET"; fi

IFS=', ' read -r -a DIMLIST <<< "$DIMS"
for d in "${DIMLIST[@]}"; do
    [[ "$d" =~ ^[0-9]+$ ]] || { echo "bad dimension: '$d'" >&2; exit 2; }
done
echo "Dataset: $DATASET -> $OUT | dimensions: ${DIMLIST[*]} | GPU: ${CUDA_VISIBLE_DEVICES:-all}"

SEEDS=(--seeds 0 1 2 --skip-completed --dataset "$DATASET")
POP=(--population 256 --init-norm 8.66 --pop-patience 100000 --eval-test --out "$OUT" "${SEEDS[@]}")

if [ "$SKIP_FULL" -eq 0 ]; then
    "$PY" run.py --mode full --optimizer adam --epochs 30 --eval-test --out "$OUT" "${SEEDS[@]}"
fi
for d in "${DIMLIST[@]}"; do
    echo "===== d = $d ====="
    "$PY" run.py --optimizer adam --lr 0.03 --epochs 30 --dims "$d" --eval-test --out "$OUT" "${SEEDS[@]}"
    "$PY" run.py --optimizer pso --dims "$d" --max-iter 1000 "${POP[@]}"
    "$PY" run.py --optimizer ga --dims "$d" --max-iter 1000 --ga-sigma-norm 5 "${POP[@]}"
    "$PY" run.py --optimizer gwo --dims "$d" --max-iter 1000 "${POP[@]}"
    "$PY" run.py --optimizer mpa --dims "$d" --max-iter 500 "${POP[@]}"
done

if [ "$REPORT" -eq 1 ]; then
    "$PY" scripts/summarize_runs.py --out "$OUT"
    "$PY" scripts/plot_runs.py --runs "$OUT" --fig-dir "$FIGS" --clean-only
fi
