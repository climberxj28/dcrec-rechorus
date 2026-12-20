#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

GPU="${1:-1}"

SCRIPT="scripts/tune_baselines_epoch100.sh"
GROCERY="Grocery_and_Gourmet_Food"
ML="ML_1MTOPK"

# Grocery - SASRec
bash "$SCRIPT" "$GPU" SASRec "$GROCERY" S1
bash "$SCRIPT" "$GPU" SASRec "$GROCERY" S2

# Grocery - GRU4Rec
bash "$SCRIPT" "$GPU" GRU4Rec "$GROCERY" G1
bash "$SCRIPT" "$GPU" GRU4Rec "$GROCERY" G2
bash "$SCRIPT" "$GPU" GRU4Rec "$GROCERY" G5

# MovieLens - GRU4Rec
bash "$SCRIPT" "$GPU" GRU4Rec "$ML" G1
bash "$SCRIPT" "$GPU" GRU4Rec "$ML" G3
bash "$SCRIPT" "$GPU" GRU4Rec "$ML" G4

echo "All 8 supplementary tuning runs completed."
