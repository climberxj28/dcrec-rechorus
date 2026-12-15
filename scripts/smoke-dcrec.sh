#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
gpu="${1-0}"

mkdir -p "$project_dir/runs"
run_dir="$(mktemp -d "$project_dir/runs/dcrec-smoke.XXXXXX")"
printf 'DCRec smoke run at %s\n' "$run_dir"

cd "$project_dir/src"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" "$python_bin" -u main.py \
  --model_name DCRec --path "$project_dir/data" --dataset Grocery_and_Gourmet_Food \
  --gpu "$gpu" --epoch 1 --emb_size 32 --history_max 10 --dropout 0.2 \
  --batch_size 512 --eval_batch_size 512 --num_workers 0 \
  --topk 5,10 --metric HR,NDCG --save_final_results 0 \
  --model_path "$run_dir/model.pt" --log_file "$run_dir/run.log" \
  2>&1 | tee "$run_dir/console.log"
