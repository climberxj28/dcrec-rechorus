#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-/home/zbq/dcrec-rechorus/.venv/bin/python}"
gpu="${1-1}"

run_experiment() {
    local dataset="$1"
    local model="$2"
    local config="$3"
    local lr="$4"
    local dropout="$5"
    local l2="$6"
    local seed="$7"

    local base_dir="$project_dir/runs/formal/$dataset/$model/seed$seed"

    mkdir -p "$base_dir"

    if [[ -s "$base_dir/SUCCESS" ]]; then
        echo "SKIP: $dataset $model seed=$seed (completed)"
        return
    fi

    local run_dir
    run_dir="$(mktemp -d "$base_dir/attempt.XXXXXX")"

    local -a model_args

    if [[ "$model" == "SASRec" ]]; then
        model_args=(--num_layers 1 --num_heads 1)
    else
        model_args=(--hidden_size 100)
    fi

    echo "========================================"
    echo "$dataset | $model | $config | seed=$seed"
    echo "LR=$lr dropout=$dropout L2=$l2"
    echo "Run directory: $run_dir"
    echo "========================================"

    sha256sum \
        "$project_dir/data/$dataset/"{train,dev,test}.csv \
        > "$run_dir/data_sha256.txt"

    git -C "$project_dir" rev-parse HEAD \
        > "$run_dir/git_commit.txt"

    git -C "$project_dir" diff HEAD \
        > "$run_dir/git_diff.patch"

    cp "$project_dir/scripts/run_formal_baselines.sh" \
        "$run_dir/experiment_script.sh"

    cd "$project_dir/src"

    OMP_NUM_THREADS=2 "$python_bin" -u main.py \
        --model_name "$model" \
        --dataset "$dataset" \
        --path "$project_dir/data" \
        --gpu "$gpu" \
        --epoch 100 \
        --early_stop 10 \
        --emb_size 64 \
        --history_max 20 \
        --batch_size 512 \
        --eval_batch_size 512 \
        --num_workers 0 \
        --optimizer Adam \
        --lr "$lr" \
        --dropout "$dropout" \
        --l2 "$l2" \
        --num_neg 1 \
        --random_seed "$seed" \
        --main_metric NDCG@5 \
        --topk 5,10 \
        --metric HR,NDCG \
        --test_all 0 \
        --test_epoch -1 \
        --dev_only 0 \
        --regenerate 1 \
        --save_final_results 0 \
        --model_path "$run_dir/model.pt" \
        --log_file "$run_dir/run.log" \
        "${model_args[@]}" \
        2>&1 | tee "$run_dir/console.log"

    if ! grep -Eq 'Test[[:space:]]+After Training:' \
        "$run_dir/run.log"; then
        echo "ERROR: Final test result missing"
        return 1
    fi

    if [[ ! -s "$run_dir/model.pt" ]]; then
        echo "ERROR: Checkpoint missing"
        return 1
    fi

    printf '%s\n' "$run_dir" > "$base_dir/SUCCESS"

    echo "SUCCESS: $dataset $model seed=$seed"
}

for seed in 0 1 2; do

    run_experiment Grocery_and_Gourmet_Food \
        SASRec S1 1e-4 0 1e-6 "$seed"

    run_experiment Grocery_and_Gourmet_Food \
        GRU4Rec G5 1e-3 0 1e-4 "$seed"

    run_experiment ML_1MTOPK \
        SASRec S6 1e-3 0.2 1e-6 "$seed"

    run_experiment ML_1MTOPK \
        GRU4Rec G4 5e-4 0 1e-6 "$seed"

done

echo "All 12 formal baseline experiments completed."
