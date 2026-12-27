#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="/home/zbq/dcrec-rechorus/.venv/bin/python"
GPU="${1:-1}"

cd "$ROOT"

"$PYTHON" scripts/evaluate_dcrec_popularity.py \
    --audit-only

for dataset in Grocery_and_Gourmet_Food ML_1MTOPK; do
    for seed in 0 1 2; do

        out="$ROOT/runs/popularity/$dataset/DCRec/seed$seed"

        echo "========================================"
        echo "$dataset | DCRec | seed=$seed"
        echo "========================================"

        if [[ -s "$out/SUCCESS" ]] &&
           [[ -s "$out/group_metrics.csv" ]] &&
           [[ -s "$out/sample_ranks.csv" ]]; then
            echo "SKIP: already completed"
            continue
        fi

        mkdir -p "$out"

        OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        "$PYTHON" -u scripts/evaluate_dcrec_popularity.py \
            --dataset "$dataset" \
            --seed "$seed" \
            --gpu "$GPU" \
            2>&1 | tee "$out/console.log"

        test -s "$out/SUCCESS"

    done
done

echo "All 6 DCRec popularity evaluations completed."
