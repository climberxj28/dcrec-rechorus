import csv
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]

with (root / "runs/tuning_summary.csv").open() as f:
    original = list(csv.DictReader(f))

assert len(original) == 24

def key(r):
    return r["dataset"], r["model"], r["config"]

merged = {key(r): dict(r) for r in original}

for r in merged.values():
    r["epoch_limit"] = 50

base = root / "runs/tuning_epoch100"
markers = sorted(base.rglob("SUCCESS"))

assert len(markers) == 8, (
    f"Expected 8 supplementary runs, found {len(markers)}"
)

expected = {
    ("Grocery_and_Gourmet_Food", "SASRec", "S1"),
    ("Grocery_and_Gourmet_Food", "SASRec", "S2"),
    ("Grocery_and_Gourmet_Food", "GRU4Rec", "G1"),
    ("Grocery_and_Gourmet_Food", "GRU4Rec", "G2"),
    ("Grocery_and_Gourmet_Food", "GRU4Rec", "G5"),
    ("ML_1MTOPK", "GRU4Rec", "G1"),
    ("ML_1MTOPK", "GRU4Rec", "G3"),
    ("ML_1MTOPK", "GRU4Rec", "G4"),
}

seen = set()
comparison = []

for marker in markers:
    k = tuple(marker.parent.relative_to(base).parts)
    assert k in expected and k not in seen, k
    seen.add(k)

    run_dir = Path(marker.read_text().strip())
    log = (run_dir / "run.log").read_text()

    best = re.findall(r"Best Iter\(dev\)=\s*(\d+)", log)
    epochs = re.findall(r"Epoch\s+(\d+)\s+loss=", log)
    result = re.findall(
        r"Dev\s+After Training:\s*\(([^)]+)\)", log
    )

    assert best and epochs and result, run_dir

    metrics = dict(re.findall(
        r"(HR@\d+|NDCG@\d+):\s*([\d.]+)",
        result[-1]
    ))

    assert len(metrics) == 4

    old = merged[k]
    new = dict(old)

    for param in ("lr", "dropout", "l2"):
        match = re.search(
            rf"(?m)^\s*{param}\s*\|\s*(\S+)", log
        )
        assert match, (k, param)
        assert float(match.group(1)) == float(old[param]), (
            k, param, match.group(1), old[param]
        )

    new.update(metrics)
    new.update({
        "best_epoch": int(best[-1]),
        "total_epochs": int(epochs[-1]),
        "epoch_limit": 100,
        "run_dir": str(run_dir)
    })

    comparison.append({
        "dataset": k[0],
        "model": k[1],
        "config": k[2],
        "old_ndcg5": float(old["NDCG@5"]),
        "new_ndcg5": float(new["NDCG@5"]),
        "delta": round(
            float(new["NDCG@5"]) -
            float(old["NDCG@5"]), 6
        ),
        "best_epoch": new["best_epoch"],
        "total_epochs": new["total_epochs"]
    })

    merged[k] = new

assert seen == expected

rows = sorted(
    merged.values(),
    key=lambda r: (
        r["dataset"],
        r["model"],
        -float(r["NDCG@5"]),
        r["config"]
    )
)

out = root / "runs/tuning_summary_final.csv"

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

compare_out = root / "runs/supplementary_comparison.csv"

with compare_out.open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(comparison[0])
    )
    writer.writeheader()
    writer.writerows(comparison)

print("\n===== SUPPLEMENTARY COMPARISON =====\n")

for r in comparison:
    print(
        f"{r['dataset']:28} {r['model']:8} "
        f"{r['config']:3} "
        f"{r['old_ndcg5']:.4f} -> "
        f"{r['new_ndcg5']:.4f} "
        f"delta={r['delta']:+.4f} "
        f"epoch={r['best_epoch']}/{r['total_epochs']}"
    )

print("\n===== FINAL 24 CONFIGURATIONS =====\n")

winners = {}

for r in rows:
    winners.setdefault((r["dataset"], r["model"]), r)

    print(
        f"{r['dataset']:28} {r['model']:8} "
        f"{r['config']:3} "
        f"HR5={float(r['HR@5']):.4f} "
        f"NDCG5={float(r['NDCG@5']):.4f} "
        f"HR10={float(r['HR@10']):.4f} "
        f"NDCG10={float(r['NDCG@10']):.4f} "
        f"epoch={r['best_epoch']}/{r['total_epochs']}"
    )

print("\n===== FINAL BEST CONFIGURATIONS =====\n")

for r in winners.values():
    print(
        f"{r['dataset']} | {r['model']} | "
        f"{r['config']} | lr={r['lr']} | "
        f"dropout={r['dropout']} | l2={r['l2']} | "
        f"NDCG@5={float(r['NDCG@5']):.4f} | "
        f"epoch={r['best_epoch']}/{r['total_epochs']}"
    )

print("\nSaved:", out)
print("Saved:", compare_out)
