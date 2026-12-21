import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/popularity"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "Grocery_and_Gourmet_Food",
    "ML_1MTOPK",
]

for dataset in DATASETS:
    path = ROOT / "data" / dataset

    train = pd.read_csv(path / "train.csv", sep="\t")
    dev = pd.read_csv(path / "dev.csv", sep="\t")
    test = pd.read_csv(path / "test.csv", sep="\t")

    for df in (train, dev, test):
        assert "item_id" in df.columns, df.columns

    counts = train["item_id"].value_counts()

    popularity = (
        counts.rename("train_count")
        .rename_axis("item_id")
        .reset_index()
        .sort_values(
            ["train_count", "item_id"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    popularity["rank"] = popularity.index + 1

    popularity["interaction_share"] = (
        popularity["train_count"] / len(train)
    )

    popularity["cumulative_share"] = (
        popularity["interaction_share"].cumsum()
    )

    print("\n" + "=" * 65)
    print("Dataset:", dataset)
    print("=" * 65)

    print("Train interactions:", len(train))
    print("Train items:", len(counts))
    print("Dev interactions:", len(dev))
    print("Test interactions:", len(test))

    print("\n===== ITEM POPULARITY DISTRIBUTION =====")

    print(counts.describe(
        percentiles=[
            0.1, 0.25, 0.5, 0.75,
            0.8, 0.9, 0.95, 0.99
        ]
    ).to_string())

    print("\n===== POPULARITY CONCENTRATION =====")

    for fraction in [0.01, 0.05, 0.1, 0.2, 0.5]:
        n = max(1, int(len(counts) * fraction))
        share = popularity.iloc[:n][
            "interaction_share"
        ].sum()

        print(
            f"Top {fraction:.0%} items: "
            f"{n} items, "
            f"{share:.2%} of train interactions"
        )

    print("\n===== TARGET ITEM POPULARITY =====")

    for phase, df in [
        ("dev", dev), ("test", test)
    ]:
        target_counts = (
            df["item_id"]
            .map(counts)
            .fillna(0)
            .astype(int)
        )

        print(f"\n{phase.upper()}:")

        print(target_counts.describe(
            percentiles=[
                0.1, 0.25, 0.5, 0.75, 0.9
            ]
        ).to_string())

        print(
            "Unseen target items:",
            int((target_counts == 0).sum())
        )

        print("\nTarget frequency buckets:")

        groups = [
            ("unseen", target_counts == 0),
            ("1-5", target_counts.between(1, 5)),
            ("6-10", target_counts.between(6, 10)),
            ("11-20", target_counts.between(11, 20)),
            ("21-50", target_counts.between(21, 50)),
            ("51-100", target_counts.between(51, 100)),
            ("101+", target_counts > 100),
        ]

        for name, mask in groups:
            n = int(mask.sum())
            print(
                f"{name:8} "
                f"{n:6} "
                f"({n / len(df):.2%})"
            )

    output = OUT / f"{dataset}_item_popularity.csv"

    popularity.to_csv(output, index=False)

    print("\nSaved:", output)
