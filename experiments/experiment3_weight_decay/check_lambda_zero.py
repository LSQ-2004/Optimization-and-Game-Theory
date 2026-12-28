"""Compare Adam+L2 and AdamW when the weight-decay coefficient is zero."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))


def read_metrics(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=EXPERIMENT_DIR / "results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    l2_path = args.results_root / "lam_0" / f"seed_{args.seed}" / "adam_l2" / "metrics.csv"
    w_path = args.results_root / "lam_0" / f"seed_{args.seed}" / "adamw" / "metrics.csv"
    if not l2_path.exists() or not w_path.exists():
        raise FileNotFoundError(f"Missing lambda=0 runs: {l2_path} or {w_path}")

    l2_rows = read_metrics(l2_path)
    w_rows = read_metrics(w_path)
    if len(l2_rows) != len(w_rows):
        raise ValueError(f"Different number of epochs: {len(l2_rows)} vs {len(w_rows)}")

    fields = ["train_loss", "train_acc", "test_loss", "test_acc", "generalization_gap"]
    diffs = {field: 0.0 for field in fields}
    for l2_row, w_row in zip(l2_rows, w_rows):
        for field in fields:
            diffs[field] = max(diffs[field], abs(float(l2_row[field]) - float(w_row[field])))

    print(diffs)
    if max(diffs.values()) > 1e-9:
        raise SystemExit("lambda=0 runs are not identical; check the implementations.")


if __name__ == "__main__":
    main()
