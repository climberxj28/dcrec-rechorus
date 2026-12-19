
from pathlib import Path
from zipfile import ZipFile
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = Path("/home/zbq/dcrec-data-b/ml-1m.zip")
OUT_DIR = ROOT / "data" / "ML_1MTOPK"

MIN_INTERACTIONS = 5
NEG_ITEMS = 99

if OUT_DIR.exists():
    raise FileExistsError(f"Output already exists: {OUT_DIR}")

# 1. 读取原始评分数据
with ZipFile(RAW_FILE) as z:
    with z.open("ml-1m/ratings.dat") as f:
        df = pd.read_csv(
            f,
            sep="::",
            engine="python",
            names=["user_id", "item_id", "rating", "time"],
            dtype={"user_id": str, "item_id": str}
        )

print("Raw interactions:", len(df))
print("Raw users:", df.user_id.nunique())
print("Raw items:", df.item_id.nunique())

# 2. 将评分 >= 4 视为正反馈
df["label"] = (df.rating >= 4).astype(int)

# 3. 迭代进行 5-core 筛选
iteration = 0

while True:
    iteration += 1
    pos = df[df.label == 1]

    user_counts = pos.user_id.value_counts()
    item_counts = pos.item_id.value_counts()

    valid_users = user_counts[
        user_counts >= MIN_INTERACTIONS
    ].index
    valid_items = item_counts[
        item_counts >= MIN_INTERACTIONS
    ].index

    filtered = df[
        df.user_id.isin(valid_users)
        & df.item_id.isin(valid_items)
    ].copy()

    print(f"5-core iteration {iteration}: "
          f"{len(filtered)} interactions")

    if filtered.empty:
        raise ValueError("5-core filtering removed all data")

    if len(filtered) == len(df):
        df = filtered
        break

    df = filtered

# 4. 计算相对日期，固定使用 UTC
dates = pd.to_datetime(
    df.time, unit="s", utc=True
).dt.floor("D")

df["day"] = (dates - dates.min()).dt.days

# 5. 只保留正反馈交互
pos = df[df.label == 1].copy()
print("Positive interactions after filtering:", len(pos))

# 6. 按全局时间进行数据划分
split1 = int(pos.day.max() * 0.8)
split2 = int(pos.day.max() * 0.9)

train = pos[pos.day <= split1].copy()

dev = pos[
    (pos.day > split1) & (pos.day <= split2)
].copy()

test = pos[pos.day > split2].copy()

# 7. 排除训练阶段未出现的用户和物品
train_users = set(train.user_id)
train_items = set(train.item_id)

dev = dev[
    dev.user_id.isin(train_users)
    & dev.item_id.isin(train_items)
].copy()

test = test[
    test.user_id.isin(train_users)
    & test.item_id.isin(train_items)
].copy()

# 8. 将用户和物品 ID 映射到连续整数
user_map = {
    u: i + 1
    for i, u in enumerate(sorted(train_users))
}

item_map = {
    item: i + 1
    for i, item in enumerate(sorted(train_items))
}

for split in (train, dev, test):
    split["user_id"] = split.user_id.map(user_map)
    split["item_id"] = split.item_id.map(item_map)
    split.sort_values(
        "time", kind="stable", inplace=True
    )
    split.reset_index(drop=True, inplace=True)

    assert not split.empty
    assert split.time.is_monotonic_increasing

# 9. 统计所有保留的正反馈物品
all_df = pd.concat(
    [train, dev, test], ignore_index=True
)

clicked = all_df.groupby("user_id")[
    "item_id"
].agg(set).to_dict()

all_items = np.arange(
    1, len(item_map) + 1, dtype=np.int64
)

# 10. 为验证集和测试集生成固定负样本
def generate_negatives(split, seed):
    rng = np.random.default_rng(seed)
    pools = {}
    negatives = []

    for uid in split.user_id:
        if uid not in pools:
            pools[uid] = np.setdiff1d(
                all_items,
                list(clicked[uid])
            )

        pool = pools[uid]

        if len(pool) < NEG_ITEMS:
            raise ValueError(
                f"User {uid}: insufficient negatives"
            )

        sampled = rng.choice(
            pool,
            size=NEG_ITEMS,
            replace=False
        )

        negatives.append(sampled.tolist())

    return negatives

dev["neg_items"] = generate_negatives(dev, seed=1)
test["neg_items"] = generate_negatives(test, seed=2)

# 11. 保存 ReChorus Top-k 格式的数据
OUT_DIR.mkdir(parents=True, exist_ok=False)

columns = ["user_id", "item_id", "time"]

train[columns].to_csv(
    OUT_DIR / "train.csv", sep="\t", index=False
)

dev[columns + ["neg_items"]].to_csv(
    OUT_DIR / "dev.csv", sep="\t", index=False
)

test[columns + ["neg_items"]].to_csv(
    OUT_DIR / "test.csv", sep="\t", index=False
)

with open(OUT_DIR / "user2newid.json", "w") as f:
    json.dump(user_map, f)

with open(OUT_DIR / "item2newid.json", "w") as f:
    json.dump(item_map, f)

# 12. 输出数据统计信息
print("\n===== Dataset statistics =====")

for name, split in [
    ("Train", train),
    ("Dev", dev),
    ("Test", test)
]:
    print(
        name,
        "interactions:", len(split),
        "users:", split.user_id.nunique(),
        "items:", split.item_id.nunique()
    )

print("Total users:", len(user_map))
print("Total items:", len(item_map))
print("Total interactions:", len(all_df))

density = len(all_df) / (
    len(user_map) * len(item_map)
)

print(f"Density: {density:.6f}")
print(f"Sparsity: {1-density:.6f}")
print("Negative items per evaluation sample:", NEG_ITEMS)
print("Output directory:", OUT_DIR)
print("Preprocessing completed successfully.")
