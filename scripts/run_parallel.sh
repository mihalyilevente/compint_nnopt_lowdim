#!/usr/bin/env bash
# Run the final protocol on all GPUs of this machine: the dimensions are dealt out
# round-robin, one scripts/final_runs.sh process per GPU (the full-network baseline
# runs once, on GPU 0). All processes write to the same results folder; each run has
# its own subfolder. Logs: logs/gpu<N>.log. Summary and figures are made at the end.
#
# Usage: scripts/run_parallel.sh [--dataset mnist|fashionmnist] [--dims "25,100,250,500,1000"] [--gpus N] [--skip-full]
# Several pods: give each pod its own --dims share and --skip-full on all but one pod.
# Start it inside tmux (or with nohup) so it survives a closed SSH session.
set -u

DATASET=mnist
DIMS="25,100,250,500,1000"
GPUS=""
SKIP_FULL=0
PY="${PYTHON:-python3}"
while [ $# -gt 0 ]; do
    case "$1" in
        --dataset) DATASET="$2"; shift 2 ;;
        --dims) DIMS="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --skip-full) SKIP_FULL=1; shift ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
cd "$(dirname "$0")/.." || exit 1
if [ -z "$GPUS" ]; then GPUS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU'); fi
[[ "$GPUS" =~ ^[0-9]+$ ]] && [ "$GPUS" -ge 1 ] || { echo "no GPUs found (pass --gpus N)" >&2; exit 1; }

IFS=', ' read -r -a DIMLIST <<< "$DIMS"
declare -a SHARE
for i in "${!DIMLIST[@]}"; do
    g=$(( i % GPUS ))
    SHARE[$g]="${SHARE[$g]:+${SHARE[$g]},}${DIMLIST[$i]}"
done

mkdir -p logs
pids=()
for (( g = 0; g < GPUS; g++ )); do
    [ -n "${SHARE[$g]:-}" ] || continue
    extra=(--no-report)
    [ "$g" -eq 0 ] && [ "$SKIP_FULL" -eq 0 ] || extra+=(--skip-full)
    echo "GPU $g: dimensions ${SHARE[$g]} -> logs/gpu$g.log"
    CUDA_VISIBLE_DEVICES=$g scripts/final_runs.sh --dataset "$DATASET" --dims "${SHARE[$g]}" "${extra[@]}" \
        > "logs/gpu$g.log" 2>&1 &
    pids+=($!)
done
wait "${pids[@]}"

if [ "$DATASET" = mnist ]; then OUT=out_final; FIGS=figures/final; else OUT="out_final_$DATASET"; FIGS="figures/final_$DATASET"; fi
"$PY" scripts/summarize_runs.py --out "$OUT"
"$PY" scripts/plot_runs.py --runs "$OUT" --fig-dir "$FIGS" --clean-only
echo "done: results in $OUT, figures in $FIGS"
