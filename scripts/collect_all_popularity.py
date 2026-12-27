from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/popularity"
OUT = ROOT / "results/popularity"

METRICS = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]

datasets = [
    "Grocery_and_Gourmet_Food",
    "ML_1MTOPK",
]

models = ["SASRec", "GRU4Rec", "DCRec"]

expected = pd.read_csv(
    OUT / "group_statistics.csv"
)

frames = []

for dataset in datasets:
    for model in models:
        for seed in [0, 1, 2]:

            run = RUNS / dataset / model / f"seed{seed}"

            assert (run / "SUCCESS").is_file(), run

            df = pd.read_csv(run / "group_metrics.csv")
            ranks = pd.read_csv(run / "sample_ranks.csv")

            assert (df["dataset"] == dataset).all()
            assert (df["model"] == model).all()
            assert (df["seed"] == seed).all()
            assert df["group"].is_unique
            assert ranks["sample_index"].is_unique

            exp = expected[
                (expected["dataset"] == dataset)
                & (expected["test_samples"] > 0)
            ]

            exp_counts = exp.set_index(
                "group"
            )["test_samples"].to_dict()

            actual_counts = df.set_index(
                "group"
            )["n_samples"].to_dict()

            rank_counts = ranks[
                "group"
            ].value_counts().to_dict()

            assert actual_counts == exp_counts, run
            assert rank_counts == exp_counts, run

            assert df[METRICS].notna().all().all()
            assert df[METRICS].ge(0).all().all()
            assert df[METRICS].le(1).all().all()

            frames.append(df)

            print(
                f"PASS: {dataset} {model} seed={seed}"
            )

assert len(frames) == 18

detail = pd.concat(frames, ignore_index=True)

assert len(detail) == 63

summary_rows = []

for keys, df in detail.groupby(
    ["dataset", "model", "group"]
):
    dataset, model, group = keys

    assert set(df["seed"]) == {0, 1, 2}
    assert len(df) == 3
    assert df["n_samples"].nunique() == 1

    row = {
        "dataset": dataset,
        "model": model,
        "group": group,
        "n_samples": int(df["n_samples"].iloc[0]),
        "n_seeds": len(df),
    }

    for metric in METRICS:
        row[f"{metric}_mean"] = df[metric].mean()
        row[f"{metric}_std"] = df[metric].std(ddof=1)

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

order = {
    "head": 0,
    "middle": 1,
    "tail": 2,
    "cold_start": 3,
}

summary["_order"] = summary["group"].map(order)

summary = summary.sort_values(
    ["dataset", "model", "_order"]
).drop(columns="_order")

detail.to_csv(
    OUT / "all_models_group_detail.csv",
    index=False
)

summary.to_csv(
    OUT / "all_models_group_summary.csv",
    index=False
)

print("\n===== FINAL POPULARITY RESULTS =====")

for dataset in datasets:
    print("\nDataset:", dataset)

    for model in models:
        print("\nModel:", model)

        subset = summary[
            (summary["dataset"] == dataset)
            & (summary["model"] == model)
        ]

        for _, r in subset.iterrows():
            metrics = " ".join(
                f"{m}={r[f'{m}_mean']:.4f}"
                f"+/-{r[f'{m}_std']:.4f}"
                for m in METRICS
            )

            print(
                f"{r['group']:12} "
                f"n={r['n_samples']:5} "
                f"{metrics}"
            )

print("\nAll 18 evaluations verified.")
print("Saved:", OUT / "all_models_group_detail.csv")
print("Saved:", OUT / "all_models_group_summary.csv")
