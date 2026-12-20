#!/usr/bin/env bash
set -euo pipefail

PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON_BIN:-/home/zbq/dcrec-rechorus/.venv/bin/python}"

GPU="${1:?Usage: tune_baselines.sh GPU [MODEL] [DATASET] [CONFIG]}"
MODEL_FILTER="${2:-all}"
DATASET_FILTER="${3:-all}"
CONFIG_FILTER="${4:-all}"

cd "$PROJECT/src"

run_one() {
    local model="$1"
    local dataset="$2"
    local config="$3"
    local lr="$4"
    local dropout="$5"
    local l2="$6"

    [[ "$MODEL_FILTER" == all || "$MODEL_FILTER" == "$model" ]] || return 0
    [[ "$DATASET_FILTER" == all || "$DATASET_FILTER" == "$dataset" ]] || return 0
    [[ "$CONFIG_FILTER" == all || "$CONFIG_FILTER" == "$config" ]] || return 0

    local base="$PROJECT/runs/tuning_epoch100/$dataset/$model/$config"
    mkdir -p "$base"

    if [[ -f "$base/SUCCESS" ]]; then
        echo "SKIP completed: $dataset $model $config"
        return 0
    fi

    local run_dir
    run_dir="$(mktemp -d "$base/attempt.XXXXXX")"

    local extra=()
    if [[ "$model" == SASRec ]]; then
        extra=(--num_layers 1 --num_heads 1)
    else
        extra=(--hidden_size 100)
    fi

    local cmd=(
        "$PYTHON" -u main.py
        --model_name "$model"
        --path "$PROJECT/data"
        --dataset "$dataset"
        --gpu "$GPU"
        --random_seed 0
        --epoch 100
        --early_stop 10
        --history_max 20
        --emb_size 64
        --batch_size 512
        --eval_batch_size 512
        --optimizer Adam
        --num_workers 0
        --num_neg 1
        --test_all 0
        --topk 5,10
        --metric NDCG,HR
        --main_metric NDCG@5
        --test_epoch -1
        --dev_only 1
        --save_final_results 0
        --regenerate 1
        --lr "$lr"
        --dropout "$dropout"
        --l2 "$l2"
        --model_path "$run_dir/model.pt"
        --log_file "$run_dir/run.log"
        "${extra[@]}"
    )

    printf '%q ' "${cmd[@]}" > "$run_dir/command.sh"
    printf '\n' >> "$run_dir/command.sh"

    git rev-parse HEAD > "$run_dir/git_commit.txt"
    git diff HEAD > "$run_dir/git_diff.patch"

    sha256sum "$PROJECT/data/$dataset/"{train,dev,test}.csv \
        > "$run_dir/data_sha256.txt"

    echo "========================================"
    echo "$dataset | $model | $config"
    echo "LR=$lr dropout=$dropout L2=$l2"
    echo "Run directory: $run_dir"
    echo "========================================"

    OMP_NUM_THREADS=2 "${cmd[@]}" \
        2>&1 | tee "$run_dir/console.log"

    if [[ -s "$run_dir/model.pt" ]] &&
       grep -q 'Dev  After Training:' "$run_dir/run.log" &&
       grep -q ' END: ' "$run_dir/run.log" &&
       ! grep -q 'Loss is Nan' "$run_dir/run.log" &&
       ! grep -q 'Early stop manually' "$run_dir/run.log"; then
        printf '%s\n' "$run_dir" > "$base/SUCCESS"
        echo "SUCCESS: $dataset $model $config"
    else
        echo "ERROR: incomplete or invalid run"
        return 1
    fi
}

for dataset in Grocery_and_Gourmet_Food ML_1MTOPK; do

    run_one SASRec "$dataset" S1 1e-4 0   1e-6
    run_one SASRec "$dataset" S2 1e-4 0.2 1e-6
    run_one SASRec "$dataset" S3 5e-4 0   1e-6
    run_one SASRec "$dataset" S4 5e-4 0.2 1e-6
    run_one SASRec "$dataset" S5 1e-3 0   1e-6
    run_one SASRec "$dataset" S6 1e-3 0.2 1e-6

    run_one GRU4Rec "$dataset" G1 1e-4 0 1e-4
    run_one GRU4Rec "$dataset" G2 1e-4 0 1e-6
    run_one GRU4Rec "$dataset" G3 5e-4 0 1e-4
    run_one GRU4Rec "$dataset" G4 5e-4 0 1e-6
    run_one GRU4Rec "$dataset" G5 1e-3 0 1e-4
    run_one GRU4Rec "$dataset" G6 1e-3 0 1e-6

done

echo "All selected tuning runs completed."
