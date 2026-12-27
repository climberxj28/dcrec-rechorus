# Popularity-group Evaluation

## Objective

Evaluate recommendation performance across item popularity
groups using the checkpoints from formal baseline experiments.

## Protocol

- Popularity is calculated using training interactions only.
- Items are divided into approximately top 20%, next 30%,
  and bottom 50% by training interaction frequency.
- Items with identical frequencies belong to the same group.
- Unseen target items are evaluated separately as cold-start.
- Original test candidates and ranking rules are unchanged.
- ReChorus predict() and evaluate_method() are reused.
- No model is retrained.
- Seeds: 0, 1, 2.
- Metrics: HR@5, NDCG@5, HR@10, NDCG@10.
- Results are reported as mean and sample standard deviation.

## Group thresholds

Grocery:
- Head: >= 13
- Middle: 7-12
- Tail: 1-6
- Cold-start: 0

MovieLens:
- Head: >= 272
- Middle: 67-271
- Tail: 1-66
- Cold-start: 0

## Verification

All 12 baseline evaluations passed:
- Dataset hash verification
- Target alignment
- Formal test metric consistency
- Weighted group metric consistency
- Group sample count verification

## Results

- baselines_group_detail.csv: 42 group-level records.
- baselines_group_summary.csv: 14 aggregated records.
- group_statistics.csv: group sizes and sample distributions.
- group_protocol.json: thresholds and dataset hashes.

## Limitations

Popularity-related performance differences do not directly
establish conformity bias or causal debiasing effects.

MovieLens has only 262 tail test samples.
Grocery has 170 cold-start test samples.

Evaluation uses the original sampled candidate sets rather
than full-catalog ranking.

DCRec evaluation is pending.

## Final three-model evaluation

All 18 popularity evaluations have been completed:
- SASRec: 2 datasets x 3 seeds
- GRU4Rec: 2 datasets x 3 seeds
- DCRec: 2 datasets x 3 seeds

DCRec evaluation uses the frozen source snapshots,
training data copies, and checkpoints from the formal runs.

The same popularity thresholds, test samples, candidate
construction, and ranking metrics are used for all models.

Verification includes:
- Dataset hash consistency
- Common evaluation code consistency
- Test sample and group alignment
- Formal test metric consistency
- Weighted group metric consistency
- Group sample count verification

Final result files:
- all_models_group_detail.csv: 63 records
- all_models_group_summary.csv: 21 records

Main findings:
- DCRec improves overall recommendation performance.
- Improvements are particularly pronounced for middle
  and tail popularity groups.
- DCRec does not improve cold-start performance.
- Popularity-group results alone do not establish
  causal effects of the conformity debiasing mechanism.
