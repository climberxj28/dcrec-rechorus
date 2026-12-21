import argparse
import os
import sys
import csv
import hashlib
import json
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

cli = argparse.ArgumentParser()
cli.add_argument("--gpu", default="1")
cli.add_argument("--dataset", required=True)
cli.add_argument("--model", required=True)
cli.add_argument("--seed", type=int, required=True)
opt = cli.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu

sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT / "src")

import numpy as np
import pandas as pd
import torch

import main as entry
from utils import utils

logging.basicConfig(level=logging.INFO)

CONFIGS = {
    ("Grocery_and_Gourmet_Food", "SASRec"):
        (1e-4, 0, 1e-6),
    ("Grocery_and_Gourmet_Food", "GRU4Rec"):
        (1e-3, 0, 1e-4),
    ("ML_1MTOPK", "SASRec"):
        (1e-3, 0.2, 1e-6),
    ("ML_1MTOPK", "GRU4Rec"):
        (5e-4, 0, 1e-6),
}

GROUPS = ["head", "middle", "tail", "cold_start"]
METRICS = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]

dataset_name = opt.dataset
model_name = opt.model
seed = opt.seed

lr, dropout, l2 = CONFIGS[(dataset_name, model_name)]

marker = (
    ROOT / "runs/formal"
    / dataset_name / model_name
    / f"seed{seed}" / "SUCCESS"
)

run_dir = Path(marker.read_text().strip())
checkpoint = run_dir / "model.pt"

assert checkpoint.is_file(), checkpoint

output = (
    ROOT / "runs/popularity"
    / dataset_name / model_name / f"seed{seed}"
)
output.mkdir(parents=True, exist_ok=True)

# Verify dataset hashes against the formal run.
for line in (run_dir / "data_sha256.txt").read_text().splitlines():
    digest, filename = line.split(maxsplit=1)
    file = ROOT / "data" / dataset_name / Path(filename).name

    actual = hashlib.sha256(file.read_bytes()).hexdigest()
    assert actual == digest, f"Data hash mismatch: {file}"

# Verify grouping protocol.
group_root = ROOT / "results/popularity"

protocol = json.loads(
    (group_root / "group_protocol.json").read_text()
)[dataset_name]

for filename, digest in protocol["data_sha256"].items():
    file = ROOT / "data" / dataset_name / filename
    assert hashlib.sha256(file.read_bytes()).hexdigest() == digest

# Reuse the original argument parsers.
model_class = getattr(
    getattr(entry, model_name), model_name
)

reader_class = getattr(
    getattr(entry, model_class.reader),
    model_class.reader
)

runner_class = getattr(
    getattr(entry, model_class.runner),
    model_class.runner
)

parser = argparse.ArgumentParser()
parser = entry.parse_global_args(parser)
parser = reader_class.parse_data_args(parser)
parser = runner_class.parse_runner_args(parser)
parser = model_class.parse_model_args(parser)

argv = [
    "--dataset", dataset_name,
    "--path", str(ROOT / "data"),
    "--gpu", opt.gpu,
    "--random_seed", str(seed),
    "--epoch", "100",
    "--early_stop", "10",
    "--history_max", "20",
    "--emb_size", "64",
    "--batch_size", "512",
    "--eval_batch_size", "512",
    "--optimizer", "Adam",
    "--num_workers", "0",
    "--num_neg", "1",
    "--test_all", "0",
    "--topk", "5,10",
    "--metric", "HR,NDCG",
    "--main_metric", "NDCG@5",
    "--test_epoch", "-1",
    "--lr", str(lr),
    "--dropout", str(dropout),
    "--l2", str(l2),
    "--train", "0",
    "--load", "1",
    "--dev_only", "0",
    "--regenerate", "1",
    "--save_final_results", "0",
    "--model_path", str(checkpoint),
    "--log_file", str(output / "eval.log"),
]

if model_name == "SASRec":
    argv += ["--num_layers", "1", "--num_heads", "1"]
else:
    argv += ["--hidden_size", "100"]

args = parser.parse_args(argv)
args.data_appendix = ""

utils.init_seed(seed)

args.device = torch.device(
    "cuda" if opt.gpu and torch.cuda.is_available()
    else "cpu"
)

if opt.gpu and args.device.type != "cuda":
    raise RuntimeError("Requested GPU is unavailable")

print("Device:", args.device)
print("Checkpoint:", checkpoint)

# Build corpus directly without overwriting cached files.
corpus = reader_class(args)

model = model_class(args, corpus).to(args.device)
model.load_model()
model.eval()

test = model_class.Dataset(model, corpus, "test")
test.prepare()

runner = runner_class(args)

# Use the original prediction implementation.
with torch.no_grad():
    predictions = runner.predict(test)

targets = np.asarray(test.data["item_id"], dtype=int)
users = np.asarray(test.data["user_id"], dtype=int)

assert predictions.ndim == 2
assert len(predictions) == len(targets) == len(test)
assert np.isfinite(predictions).all()

# Verify target item and candidate alignment.
for i in range(len(test)):
    items = np.asarray(test[i]["item_id"])
    assert items[0] == targets[i]
    assert len(items) == predictions.shape[1]

print("Prediction shape:", predictions.shape)
print("Target alignment: PASS")

mapping = pd.read_csv(
    group_root / f"{dataset_name}_groups.csv"
)

assert mapping["item_id"].is_unique

group_map = mapping.set_index("item_id")["group"]

labels = pd.Series(targets).map(group_map)

assert labels.notna().all()
assert labels.isin(GROUPS).all()

labels = labels.to_numpy()

# Original ReChorus metric implementation.
def evaluate(scores):
    return runner.evaluate_method(
        scores, [5, 10], ["HR", "NDCG"]
    )

overall = evaluate(predictions)

print("\n===== OVERALL RESULTS =====")

for metric in METRICS:
    print(f"{metric}: {overall[metric]:.6f}")

# Compare against formal test results.
reference = pd.read_csv(
    ROOT / "results/formal/baselines_detail.csv"
)

ref = reference[
    (reference["dataset"] == dataset_name)
    & (reference["model"] == model_name)
    & (reference["seed"] == seed)
]

assert len(ref) == 1
ref = ref.iloc[0]

print("\n===== FORMAL RESULT CHECK =====")

for metric in METRICS:
    expected = float(ref[f"test_{metric}"])
    actual = float(overall[metric])
    diff = abs(actual - expected)

    print(
        f"{metric}: formal={expected:.4f} "
        f"current={actual:.6f} diff={diff:.6f}"
    )

    # Formal logs retain four decimal places.
    assert diff <= 0.000051, (
        f"Formal result mismatch: {metric}"
    )

print("Formal result check: PASS")

rows = []

print("\n===== POPULARITY GROUP RESULTS =====")

for group in GROUPS:
    mask = labels == group
    n = int(mask.sum())

    if n == 0:
        print(f"{group}: no samples")
        continue

    scores = evaluate(predictions[mask])

    row = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        "group": group,
        "n_samples": n,
    }

    for metric in METRICS:
        row[metric] = float(scores[metric])

    rows.append(row)

    print(
        f"{group:12} n={n:5} "
        + " ".join(
            f"{m}={scores[m]:.6f}"
            for m in METRICS
        )
    )

# Verify weighted group metrics.
assert sum(r["n_samples"] for r in rows) == len(test)

print("\n===== WEIGHTED CONSISTENCY CHECK =====")

for metric in METRICS:
    weighted = sum(
        r["n_samples"] * r[metric]
        for r in rows
    ) / len(test)

    diff = abs(weighted - overall[metric])

    print(
        f"{metric}: weighted={weighted:.8f} "
        f"overall={overall[metric]:.8f} "
        f"diff={diff:.10f}"
    )

    assert diff < 1e-8

print("Weighted consistency: PASS")

# Save group metrics.
pd.DataFrame(rows).to_csv(
    output / "group_metrics.csv", index=False
)

# Save per-sample ranks for subsequent analysis.
ranks = (
    predictions >= predictions[:, 0:1]
).sum(axis=1)

pd.DataFrame({
    "sample_index": np.arange(len(test)),
    "user_id": users,
    "item_id": targets,
    "group": labels,
    "rank": ranks,
}).to_csv(
    output / "sample_ranks.csv", index=False
)

(output / "SUCCESS").write_text(str(checkpoint) + "\n")

print("\nSaved:", output)
print("POPULARITY EVALUATION SUCCESS")
