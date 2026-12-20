import re
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
rows = []

for marker in sorted((root / "runs/tuning").rglob("SUCCESS")):
    dataset, model, config = marker.parent.relative_to(
        root / "runs/tuning"
    ).parts

    run_dir = Path(marker.read_text().strip())
    log = (run_dir / "run.log").read_text()

    best = re.findall(r"Best Iter\(dev\)=\s*(\d+)", log)
    result = re.findall(
        r"Dev\s+After Training:\s*\(([^)]+)\)", log
    )
    epochs = re.findall(r"Epoch\s+(\d+)\s+loss=", log)

    if not best or not result or not epochs:
        raise RuntimeError(f"Incomplete log: {run_dir}")

    metrics = dict(re.findall(
        r"(HR@\d+|NDCG@\d+):\s*([\d.]+)",
        result[-1]
    ))

    lr = re.search(r"(?m)^\s*lr\s*\|\s*(\S+)", log)
    dropout = re.search(r"(?m)^\s*dropout\s*\|\s*(\S+)", log)
    l2 = re.search(r"(?m)^\s*l2\s*\|\s*(\S+)", log)

    row = {
        "dataset": dataset,
        "model": model,
        "config": config,
        "lr": lr.group(1) if lr else "",
        "dropout": dropout.group(1) if dropout else "",
        "l2": l2.group(1) if l2 else "",
        "best_epoch": int(best[-1]),
        "total_epochs": int(epochs[-1]),
        **{k: float(v) for k, v in metrics.items()},
        "run_dir": str(run_dir)
    }
    rows.append(row)

if len(rows) != 24:
    raise RuntimeError(f"Expected 24 runs, found {len(rows)}")

rows.sort(key=lambda r: (
    r["dataset"], r["model"], -r["NDCG@5"], r["config"]
))

fields = [
    "dataset", "model", "config",
    "lr", "dropout", "l2",
    "best_epoch", "total_epochs",
    "HR@5", "NDCG@5", "HR@10", "NDCG@10",
    "run_dir"
]

out = root / "runs/tuning_summary.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"Completed runs: {len(rows)}/24")
print()

header = (
    f"{'Dataset':28} {'Model':8} {'ID':3} "
    f"{'LR':8} {'Drop':5} {'L2':8} "
    f"{'Best/All':9} {'HR5':7} {'NDCG5':7} "
    f"{'HR10':7} {'NDCG10':7}"
)

print(header)
print("-" * len(header))

winners = {}

for r in rows:
    key = (r["dataset"], r["model"])
    winners.setdefault(key, r)

    print(
        f"{r['dataset']:28} {r['model']:8} "
        f"{r['config']:3} {r['lr']:8} "
        f"{r['dropout']:5} {r['l2']:8} "
        f"{r['best_epoch']:2}/{r['total_epochs']:<6} "
        f"{r['HR@5']:.4f}  {r['NDCG@5']:.4f}  "
        f"{r['HR@10']:.4f}  {r['NDCG@10']:.4f}"
    )

print("\n===== BEST CONFIGURATIONS =====")

for key, r in winners.items():
    print(
        f"{r['dataset']} | {r['model']} | "
        f"{r['config']} | lr={r['lr']} | "
        f"dropout={r['dropout']} | l2={r['l2']} | "
        f"NDCG@5={r['NDCG@5']:.4f} | "
        f"epoch={r['best_epoch']}/{r['total_epochs']}"
    )

print(f"\nSaved to: {out}")
