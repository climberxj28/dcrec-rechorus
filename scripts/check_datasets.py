
from pathlib import Path
import ast
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    "Grocery_and_Gourmet_Food",
    "ML_1MTOPK"
]

for dataset in DATASETS:
    print("\n" + "=" * 60)
    print("Dataset:", dataset)

    path = ROOT / "data" / dataset

    train = pd.read_csv(path / "train.csv", sep="\t")
    dev = pd.read_csv(path / "dev.csv", sep="\t")
    test = pd.read_csv(path / "test.csv", sep="\t")

    all_df = pd.concat(
        [train, dev, test], ignore_index=True
    )

    users = set(all_df.user_id)
    items = set(all_df.item_id)

    train_users = set(train.user_id)
    train_items = set(train.item_id)

    print("Users:", len(users))
    print("Items:", len(items))
    print("Interactions:", len(all_df))

    # 1. 检查 ID 是否连续，从 1 开始
    print(
        "Continuous user IDs:",
        users == set(range(1, len(users) + 1))
    )

    print(
        "Continuous item IDs:",
        items == set(range(1, len(items) + 1))
    )

    # 2. 检查数据划分
    for name, df in [
        ("Train", train),
        ("Dev", dev),
        ("Test", test)
    ]:
        print(f"\n--- {name} ---")
        print("Interactions:", len(df))
        print("Users:", df.user_id.nunique())
        print("Items:", df.item_id.nunique())
        print("Time sorted:", df.time.is_monotonic_increasing)

        print(
            "Users absent from train:",
            len(set(df.user_id) - train_users)
        )

        print(
            "Items absent from train:",
            len(set(df.item_id) - train_items)
        )

    print("\n--- Global time order ---")
    print("Train max time:", train.time.max())
    print("Dev min time:", dev.time.min())
    print("Dev max time:", dev.time.max())
    print("Test min time:", test.time.min())

    print(
        "Global chronological split:",
        train.time.max() <= dev.time.min()
        and dev.time.max() <= test.time.min()
    )

    # 3. 统计用户所有保留的正反馈物品
    clicked = all_df.groupby("user_id")[
        "item_id"
    ].agg(set).to_dict()

    # 4. 检查评测负样本
    for name, df in [("Dev", dev), ("Test", test)]:
        duplicate_errors = 0
        positive_conflicts = 0
        invalid_id_errors = 0
        lengths = set()

        print(f"\n--- {name} negative samples ---")

        if "neg_items" not in df.columns:
            print("No neg_items column")
            continue

        for row in df.itertuples(index=False):
            negatives = ast.literal_eval(row.neg_items)
            neg_set = set(negatives)

            lengths.add(len(negatives))

            if len(neg_set) != len(negatives):
                duplicate_errors += 1

            if neg_set & clicked[row.user_id]:
                positive_conflicts += 1

            if not neg_set.issubset(items):
                invalid_id_errors += 1

        print("Negative sample lengths:", sorted(lengths))
        print("Rows with duplicate negatives:", duplicate_errors)
        print("Rows with positive conflicts:", positive_conflicts)
        print("Rows with invalid item IDs:", invalid_id_errors)

    # 5. 生成数据文件校验值
    print("\n--- SHA256 checksums ---")

    for filename in ["train.csv", "dev.csv", "test.csv"]:
        file = path / filename
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        print(filename, digest)

print("\nDataset inspection completed.")
