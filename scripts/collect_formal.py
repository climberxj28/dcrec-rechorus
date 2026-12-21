import csv
import re
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = root / "runs/formal"

metrics = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]

def extract_metrics(log, phase):
    matches = re.findall(
        rf"{phase}\s+After Training:\s*\(([^)]+)\)",
        log
    )

    if not matches:
        raise RuntimeError(f"Missing {phase} results")

    values = dict(re.findall(
        r"(HR@\d+|NDCG@\d+):\s*([\d.]+)",
        matches[-1]
    ))

    return {m: float(values[m]) for m in metrics}


rows = []
seen = set()

for marker in sorted(base.rglob("SUCCESS")):
    dataset, model, seed_name = marker.parent.relative_to(
        base
    ).parts

    if model not in ("SASRec", "GRU4Rec"):
        continue

    seed = int(seed_name.removeprefix("seed"))
    key = (dataset, model, seed)

    if key in seen:
        raise RuntimeError(f"Duplicate run: {key}")

    seen.add(key)

    run_dir = Path(marker.read_text().strip())
    log = (run_dir / "run.log").read_text()

    if not (run_dir / "model.pt").is_file():
        raise RuntimeError(f"Missing checkpoint: {run_dir}")

    if " END: " not in log:
        raise RuntimeError(f"Incomplete run: {run_dir}")

    if "Loss is Nan" in log or "Early stop manually" in log:
        raise RuntimeError(f"Invalid run: {run_dir}")

    best = re.findall(
        r"Best Iter\(dev\)=\s*(\d+).*?\[([\d.]+)\s*s\]",
        log
    )

    epochs = re.findall(
        r"Epoch\s+(\d+)\s+loss=", log
    )

    if not best or not epochs:
        raise RuntimeError(f"Missing training record: {run_dir}")

    dev = extract_metrics(log, "Dev")
    test = extract_metrics(log, "Test")

    row = {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "best_epoch": int(best[-1][0]),
        "total_epochs": int(epochs[-1]),
        "train_seconds": float(best[-1][1]),
    }

    for m in metrics:
        row[f"dev_{m}"] = dev[m]
        row[f"test_{m}"] = test[m]

    rows.append(row)


expected = {
    (dataset, model, seed)
    for dataset in (
        "Grocery_and_Gourmet_Food", "ML_1MTOPK"
    )
    for model in ("SASRec", "GRU4Rec")
    for seed in (0, 1, 2)
}

if seen != expected:
    raise RuntimeError(
        f"Missing: {expected - seen}; "
        f"Unexpected: {seen - expected}"
    )

rows.sort(key=lambda r: (
    r["dataset"], r["model"], r["seed"]
))

print(f"Verified completed runs: {len(rows)}/12")

print("\n===== INDIVIDUAL TEST RESULTS =====\n")

for r in rows:
    scores = " ".join(
        f"{m}={r[f'test_{m}']:.4f}"
        for m in metrics
    )

    print(
        f"{r['dataset']:28} "
        f"{r['model']:8} "
        f"seed={r['seed']} "
        f"{scores} "
        f"epoch={r['best_epoch']}/{r['total_epochs']} "
        f"time={r['train_seconds']:.1f}s"
    )


groups = {}

for r in rows:
    key = (r["dataset"], r["model"])
    groups.setdefault(key, []).append(r)

summary = []

print("\n===== FINAL TEST RESULTS (MEAN +/- STD) =====\n")

for (dataset, model), group in groups.items():
    assert len(group) == 3

    item = {
        "dataset": dataset,
        "model": model,
        "n_seeds": len(group)
    }

    display = []

    for m in metrics:
        values = [r[f"test_{m}"] for r in group]

        mean = statistics.mean(values)
        std = statistics.stdev(values)

        item[f"{m}_mean"] = mean
        item[f"{m}_std"] = std

        display.append(
            f"{m}={mean:.4f}+/-{std:.4f}"
        )

    item["mean_train_seconds"] = statistics.mean(
        r["train_seconds"] for r in group
    )

    summary.append(item)

    print(
        f"{dataset:28} {model:8} "
        + " ".join(display)
    )


def save_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

    print("Saved:", path)


save_csv(root / "runs/formal_baselines_detail.csv", rows)

save_csv(root / "runs/formal_baselines_summary.csv", summary)

print("\nAll baseline results collected successfully.")
