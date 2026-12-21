# Formal Baseline Experiments

## Protocol

- Datasets: Grocery_and_Gourmet_Food, ML_1MTOPK
- Models: SASRec, GRU4Rec
- Random seeds: 0, 1, 2
- Maximum epochs: 100
- Early stopping: 10
- Embedding size: 64
- Maximum history length: 20
- Training and evaluation batch size: 512
- Optimizer: Adam
- Training negatives: 1
- Evaluation: fixed sampled candidates
- Model selection: validation NDCG@5
- Metrics: HR@5, NDCG@5, HR@10, NDCG@10
- Aggregation: mean and sample standard deviation

## Selected Hyperparameters

| Dataset | Model | LR | Dropout | L2 |
|---|---|---|---|---|
| Grocery | SASRec | 1e-4 | 0 | 1e-6 |
| Grocery | GRU4Rec | 1e-3 | 0 | 1e-4 |
| MovieLens | SASRec | 1e-3 | 0.2 | 1e-6 |
| MovieLens | GRU4Rec | 5e-4 | 0 | 1e-6 |

SASRec uses one attention layer and one attention head.
GRU4Rec uses hidden size 100.

## Audit

- Completed formal runs: 12/12
- Dataset hashes: PASS
- Checked hyperparameters: PASS
- Unique recorded Git commits: 1
- Unique recorded code patches: 1
- Unique recorded experiment scripts: 1
- Training commit: 236fb7066d5cd9db9d248a1345806e8a3317cb6b

## Limitations

Seed-0 validation results differ slightly between tuning
and formal training, particularly on MovieLens.
The exact cause has not been established.

Training times were recorded under variable shared-GPU
workloads and should not be interpreted as controlled
computational efficiency measurements.

All formal results are retained without test-based
hyperparameter reselection.
