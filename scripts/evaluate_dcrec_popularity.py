import argparse
import os
import sys
import re
import json
import hashlib
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORMAL = Path(
    "/home/zbq/dcrec-rechorus/runs/dcrec-formal.6pRsqp"
)

GROUP_ROOT = ROOT / "results/popularity"

DATASETS = [
    "Grocery_and_Gourmet_Food",
    "ML_1MTOPK",
]

GROUPS = ["head", "middle", "tail", "cold_start"]
METRICS = ["HR@5", "NDCG@5", "HR@10", "NDCG@10"]

cli = argparse.ArgumentParser()
cli.add_argument("--dataset", choices=DATASETS,
                 default=DATASETS[0])
cli.add_argument("--seed", type=int, choices=[0, 1, 2],
                 default=0)
cli.add_argument("--gpu", default="1")
cli.add_argument("--audit-only", action="store_true")
opt = cli.parse_args()

protocol = json.loads(
    (GROUP_ROOT / "group_protocol.json").read_text()
)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(dataset, seed):
    run = FORMAL / f"{dataset}-seed-{seed}"

    recorded = {
        Path(filename).name: digest
        for digest, filename in (
            line.split(maxsplit=1)
            for line in (
                run / "input-sha256.txt"
            ).read_text().splitlines()
        )
    }

    # Verify actual training data, recorded hashes,
    # B's dataset, and the fixed grouping protocol.
    for split in ["train", "dev", "test"]:
        filename = f"{split}.csv"

        a = run / "data" / dataset / filename
        b = ROOT / "data" / dataset / filename
        expected = protocol[dataset]["data_sha256"][filename]

        assert sha256(a) == expected, a
        assert sha256(b) == expected, b
        assert recorded[filename] == expected, filename

    # Verify the common reader and evaluation implementations.
    src = run / "src-tree/src"

    for filename in [
        "helpers/BaseReader.py",
        "helpers/SeqReader.py",
        "helpers/BaseRunner.py",
        "models/BaseModel.py",
        "utils/utils.py",
    ]:
        assert sha256(src / filename) == sha256(
            ROOT / "src" / filename
        ), filename

    # Verify the actual formal training configuration.
    log = (run / "run.log").read_text()

    expected_args = {
        "random_seed": seed,
        "epoch": 100,
        "early_stop": 10,
        "emb_size": 64,
        "history_max": 20,
        "batch_size": 512,
        "eval_batch_size": 512,
        "num_workers": 0,
        "num_layers": 2,
        "num_heads": 2,
        "lr": 0.001,
        "dropout": 0.2,
        "l2": 1e-6,
        "optimizer": "Adam",
        "main_metric": "NDCG@5",
        "num_neg": 1,
        "test_all": 0,
        "topk": "5,10",
        "graph_topk": 4,
        "cl_temp": 1.0,
        "cl_weight": 0.005,
        "kl_weight": 0.01,
        "conformity_mean": 0.5,
    }

    for key, expected in expected_args.items():
        match = re.search(
            rf"\b{re.escape(key)}\s*\|\s*([^\s|]+)",
            log
        )

        assert match, f"Missing argument: {key}"

        actual = match.group(1)

        if isinstance(expected, (float, int)):
            assert float(actual) == float(expected), (
                key, actual, expected
            )
        else:
            assert actual == expected, (
                key, actual, expected
            )

    final = re.findall(
        r"Test\s+After Training:\s*\(([^)]+)\)",
        log
    )

    assert final, "Missing final test results"
    assert " END: " in log
    assert (run / "model.pt").is_file()

    reference = {
        key: float(value)
        for key, value in re.findall(
            r"(HR@\d+|NDCG@\d+):\s*([\d.]+)",
            final[-1]
        )
    }

    assert set(reference) == set(METRICS)

    print(f"AUDIT PASS: {dataset} seed={seed}")

    return run, reference


if opt.audit_only:
    for dataset in DATASETS:
        for seed in [0, 1, 2]:
            audit(dataset, seed)

    print("All 6 DCRec formal runs passed audit.")
    sys.exit(0)


dataset = opt.dataset
seed = opt.seed

run, reference = audit(dataset, seed)
src = run / "src-tree/src"

output = (
    ROOT / "runs/popularity"
    / dataset / "DCRec" / f"seed{seed}"
)
output.mkdir(parents=True, exist_ok=True)

# Import the frozen training source instead of B's code.
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu

sys.dont_write_bytecode = True
sys.path.insert(0, str(src))
os.chdir(src)

import numpy as np
import pandas as pd
import torch
import main as entry
from utils import utils

logging.basicConfig(level=logging.INFO)

model_class = getattr(entry.DCRec, "DCRec")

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

args = parser.parse_args([
    "--dataset", dataset,
    "--path", str(run / "data"),
    "--gpu", opt.gpu,
    "--random_seed", str(seed),
    "--epoch", "100",
    "--early_stop", "10",
    "--history_max", "20",
    "--emb_size", "64",
    "--num_layers", "2",
    "--num_heads", "2",
    "--batch_size", "512",
    "--eval_batch_size", "512",
    "--num_workers", "0",
    "--optimizer", "Adam",
    "--lr", "1e-3",
    "--dropout", "0.2",
    "--l2", "1e-6",
    "--num_neg", "1",
    "--graph_topk", "4",
    "--cl_temp", "1.0",
    "--cl_weight", "0.005",
    "--kl_weight", "0.01",
    "--conformity_mean", "0.5",
    "--main_metric", "NDCG@5",
    "--topk", "5,10",
    "--metric", "HR,NDCG",
    "--test_all", "0",
    "--test_epoch", "-1",
    "--train", "0",
    "--load", "1",
    "--regenerate", "1",
    "--save_final_results", "0",
    "--model_path", str(run / "model.pt"),
    "--log_file", str(output / "eval.log"),
])

args.data_appendix = ""

utils.init_seed(seed)

assert torch.cuda.is_available(), "CUDA unavailable"

args.device = torch.device("cuda")

print("Dataset:", dataset)
print("Seed:", seed)
print("Checkpoint:", run / "model.pt")

# Rebuild training-only graphs and load checkpoint.
corpus = reader_class(args)

model = model_class(args, corpus).to(args.device)
model.load_model()
model.eval()

test = model_class.Dataset(model, corpus, "test")
test.prepare()

runner = runner_class(args)

with torch.no_grad():
    predictions = runner.predict(test)

targets = np.asarray(test.data["item_id"], dtype=int)
users = np.asarray(test.data["user_id"], dtype=int)

assert predictions.shape == (len(test), 100)
assert len(targets) == len(users) == len(test)
assert np.isfinite(predictions).all()

for i in range(len(test)):
    items = np.asarray(test[i]["item_id"])
    assert items[0] == targets[i]
    assert len(items) == 100

print("Prediction shape:", predictions.shape)
print("Target alignment: PASS")

mapping = pd.read_csv(
    GROUP_ROOT / f"{dataset}_groups.csv"
)

assert mapping["item_id"].is_unique

labels = pd.Series(targets).map(
    mapping.set_index("item_id")["group"]
)

assert labels.notna().all()
assert labels.isin(GROUPS).all()

labels = labels.to_numpy()

# Check that sample order and groups match the baseline.
baseline = pd.read_csv(
    ROOT / "runs/popularity"
    / dataset / "SASRec/seed0/sample_ranks.csv"
)

assert np.array_equal(baseline["user_id"], users)
assert np.array_equal(baseline["item_id"], targets)
assert np.array_equal(baseline["group"], labels)

print("Baseline sample alignment: PASS")

def evaluate(scores):
    return runner.evaluate_method(
        scores, [5, 10], ["HR", "NDCG"]
    )

overall = evaluate(predictions)

print("\n===== FORMAL RESULT CHECK =====")

for metric in METRICS:
    actual = float(overall[metric])
    expected = reference[metric]

    diff = abs(actual - expected)

    print(
        f"{metric}: formal={expected:.4f} "
        f"current={actual:.6f} diff={diff:.6f}"
    )

    assert diff <= 0.000051, (
        f"Formal result mismatch: {metric}"
    )

print("Formal result check: PASS")

rows = []

print("\n===== DCRec POPULARITY RESULTS =====")

for group in GROUPS:
    mask = labels == group
    n = int(mask.sum())

    if n == 0:
        print(f"{group}: no samples")
        continue

    scores = evaluate(predictions[mask])

    row = {
        "dataset": dataset,
        "model": "DCRec",
        "seed": seed,
        "group": group,
        "n_samples": n
    }

    for metric in METRICS:
        row[metric] = float(scores[metric])

    rows.append(row)

    print(
        f"{group:12} n={n:5} "
        + " ".join(
            f"{m}={row[m]:.6f}"
            for m in METRICS
        )
    )

assert sum(r["n_samples"] for r in rows) == len(test)

for metric in METRICS:
    weighted = sum(
        r["n_samples"] * r[metric] for r in rows
    ) / len(test)

    assert abs(weighted - overall[metric]) < 1e-8

print("Weighted consistency: PASS")

pd.DataFrame(rows).to_csv(
    output / "group_metrics.csv",
    index=False
)

ranks = (
    predictions >= predictions[:, 0:1]
).sum(axis=1)

pd.DataFrame({
    "sample_index": np.arange(len(test)),
    "user_id": users,
    "item_id": targets,
    "group": labels,
    "rank": ranks
}).to_csv(output / "sample_ranks.csv", index=False)

(output / "SUCCESS").write_text(
    str(run / "model.pt") + "\n"
)

print("\nSaved:", output)
print("DCRec POPULARITY EVALUATION SUCCESS")
