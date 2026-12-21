import json
import hashlib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/popularity"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "Grocery_and_Gourmet_Food",
    "ML_1MTOPK",
]

GROUPS = ["head", "middle", "tail", "cold_start"]
summary = []
protocol = {}

for dataset in DATASETS:
    path = ROOT / "data" / dataset

    train = pd.read_csv(path / "train.csv", sep="\t")
    dev = pd.read_csv(path / "dev.csv", sep="\t")
    test = pd.read_csv(path / "test.csv", sep="\t")

    counts = train["item_id"].value_counts()

    ranked = counts.sort_values(ascending=False)

    n = len(ranked)

    head_threshold = int(
        ranked.iloc[max(1, int(n * 0.2)) - 1]
    )

    middle_threshold = int(
        ranked.iloc[max(1, int(n * 0.5)) - 1]
    )

    assert head_threshold > middle_threshold

    def get_group(count):
        if count == 0:
            return "cold_start"
        if count >= head_threshold:
            return "head"
        if count >= middle_threshold:
            return "middle"
        return "tail"

    all_items = sorted(
        set(train["item_id"])
        | set(dev["item_id"])
        | set(test["item_id"])
    )

    mapping = pd.DataFrame({
        "item_id": all_items
    })

    mapping["train_count"] = (
        mapping["item_id"]
        .map(counts)
        .fillna(0)
        .astype(int)
    )

    mapping["group"] = (
        mapping["train_count"].map(get_group)
    )

    group_map = mapping.set_index(
        "item_id"
    )["group"]

    mapping.to_csv(
        OUT / f"{dataset}_groups.csv",
        index=False
    )

    protocol[dataset] = {
        "head_threshold": head_threshold,
        "middle_threshold": middle_threshold,
        "tie_policy": "same_frequency_same_group",
        "train_items": n,
        "data_sha256": {
            f"{phase}.csv": hashlib.sha256(
                (path / f"{phase}.csv").read_bytes()
            ).hexdigest()
            for phase in ["train", "dev", "test"]
        }
    }

    print("\n" + "=" * 75)
    print("Dataset:", dataset)
    print("Head threshold:", head_threshold)
    print("Middle threshold:", middle_threshold)

    print(
        "\nGroup         Items    Train       Dev"
        "      Test    Test share"
    )

    for group in GROUPS:
        item_mask = mapping["group"] == group

        item_n = int(item_mask.sum())

        train_n = int(
            (train["item_id"].map(group_map) == group).sum()
        )

        dev_n = int(
            (dev["item_id"].map(group_map) == group).sum()
        )

        test_n = int(
            (test["item_id"].map(group_map) == group).sum()
        )

        share = test_n / len(test)

        print(
            f"{group:12} "
            f"{item_n:6} "
            f"{train_n:8} "
            f"{dev_n:9} "
            f"{test_n:9} "
            f"{share:11.2%}"
        )

        summary.append({
            "dataset": dataset,
            "group": group,
            "items": item_n,
            "train_interactions": train_n,
            "dev_samples": dev_n,
            "test_samples": test_n,
            "test_share": share
        })

    for phase, df in [
        ("train", train),
        ("dev", dev),
        ("test", test)
    ]:
        groups = df["item_id"].map(group_map)

        assert groups.notna().all()
        assert groups.isin(GROUPS).all()

        assert sum(
            (groups == g).sum()
            for g in GROUPS
        ) == len(df)

    print("\nGroup coverage check: PASS")

pd.DataFrame(summary).to_csv(
    OUT / "group_statistics.csv",
    index=False
)

(OUT / "group_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

print("\nAll popularity groups prepared successfully.")
