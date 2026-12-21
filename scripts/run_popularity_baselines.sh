#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON_BIN:-/home/zbq/dcrec-rechorus/.venv/bin/python}"
GPU="${1:-1}"

cd "$ROOT"

for dataset in Grocery_and_Gourmet_Food ML_1MTOPK; do
    for model in SASRec GRU4Rec; do
        for seed in 0 1 2; do

            out="$ROOT/runs/popularity/$dataset/$model/seed$seed"

            echo "========================================"
            echo "$dataset | $model | seed=$seed"
            echo "========================================"

            if [[ -s "$out/SUCCESS" ]] &&
               [[ -s "$out/group_metrics.csv" ]] &&
               [[ -s "$out/sample_ranks.csv" ]]; then
                echo "SKIP: already completed"
                continue
            fi

            mkdir -p "$out"

            OMP_NUM_THREADS=2 "$PYTHON" -u \
                scripts/evaluate_popularity.py \
                --gpu "$GPU" \
                --dataset "$dataset" \
                --model "$model" \
                --seed "$seed" \
                2>&1 | tee "$out/console.log"

            if [[ ! -s "$out/SUCCESS" ]]; then
                echo "ERROR: evaluation incomplete"
                exit 1
            fi

        done
    done
done

echo "All baseline popularity evaluations completed."
