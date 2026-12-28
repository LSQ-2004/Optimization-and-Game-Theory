"""Copy generated experiment figures and table snippets into the paper project."""
from __future__ import annotations

import shutil
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parent
PAPER_FIGURES = EXPERIMENTS.parent / "AdamW_Paper" / "figures"

SOURCES = [
    EXPERIMENTS / "experiment1_quadratic" / "results" / "fig5_1_trajectories.pdf",
    EXPERIMENTS / "experiment1_quadratic" / "results" / "fig5_2_objectives.pdf",
    EXPERIMENTS / "experiment1_quadratic" / "results" / "fig5_3_param_norm.pdf",
    EXPERIMENTS / "experiment2_cifar10" / "results" / "fig5_4_train_loss.pdf",
    EXPERIMENTS / "experiment2_cifar10" / "results" / "fig5_5_test_acc.pdf",
    EXPERIMENTS / "experiment2_cifar10" / "results" / "fig5_6_test_loss.pdf",
    EXPERIMENTS / "experiment2_cifar10" / "results" / "fig5_7_train_test_acc.pdf",
    EXPERIMENTS / "experiment2_cifar10" / "results" / "table5_1.tex",
    EXPERIMENTS / "experiment3_weight_decay" / "results" / "fig5_8_wd_test_acc.pdf",
    EXPERIMENTS / "experiment3_weight_decay" / "results" / "fig5_9_wd_gap.pdf",
    EXPERIMENTS / "experiment3_weight_decay" / "results" / "table5_2.tex",
]


def main() -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    missing = [str(source) for source in SOURCES if not source.exists()]
    if missing:
        raise FileNotFoundError("Missing generated files:\n" + "\n".join(missing))
    for source in SOURCES:
        destination = PAPER_FIGURES / source.name
        shutil.copy2(source, destination)
        print(f"copied {source} -> {destination}")


if __name__ == "__main__":
    main()
