"""Run the three-seed CIFAR-10 comparison and optionally regenerate figures."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from config import DATA_ROOT, DEFAULTS, METHODS, RESULTS_ROOT, SEEDS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_script = EXPERIMENT_DIR / "train.py"
    log_path = args.output_root / "run_all.log"
    args.output_root.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("a", encoding="utf-8")

    def log(message: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    failures = []
    for seed in args.seeds:
        for method in args.methods:
            run_dir = args.output_root / f"seed_{seed}" / method
            if args.resume and (run_dir / "metrics.json").exists():
                log(f"skip existing run: {run_dir}")
                continue

            command = [
                sys.executable,
                str(train_script),
                "--method",
                method,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--weight-decay",
                str(args.weight_decay),
                "--num-workers",
                str(args.num_workers),
                "--data-root",
                str(args.data_root),
                "--output-root",
                str(args.output_root),
                "--device",
                args.device,
                "--max-train-samples",
                str(args.max_train_samples),
                "--max-test-samples",
                str(args.max_test_samples),
            ]
            if args.no_amp:
                command.append("--no-amp")
            if args.deterministic:
                command.append("--deterministic")
            if args.download:
                command.append("--download")
            if args.overwrite:
                command.append("--overwrite")

            log("running: " + " ".join(command))
            started = time.perf_counter()
            completed = subprocess.run(command, check=False)
            elapsed = time.perf_counter() - started
            if completed.returncode != 0:
                message = f"FAILED ({completed.returncode}) after {elapsed:.1f}s: {run_dir}"
                log(message)
                failures.append(message)
            else:
                log(f"finished in {elapsed:.1f}s: {run_dir}")

    log_handle.close()
    if failures:
        print("Failures:")
        for failure in failures:
            print("  " + failure)
        raise SystemExit(1)

    if args.plots:
        plot_script = EXPERIMENT_DIR / "plots.py"
        subprocess.run(
            [sys.executable, str(plot_script), "--results-root", str(args.output_root)],
            check=True,
        )


if __name__ == "__main__":
    main()
