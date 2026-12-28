"""Plot the already-saved experiment-1 CSV files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None

import pandas as pd

from main import make_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    frame = pd.read_csv(args.results_dir / "trajectories.csv")
    make_figures(frame.to_dict("records"), argparse.Namespace(weight_decay=0.1), args.results_dir)


if __name__ == "__main__":
    main()
