"""Aggregate the weight-decay sensitivity runs and draw figures 5-8 and 5-9."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None

import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = EXPERIMENT_DIR.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from common.plotting import save_figure, setup_matplotlib  # noqa: E402
from common.utils import ensure_dir, save_json  # noqa: E402
from experiment2_cifar10.config import METHOD_LABELS  # noqa: E402

COLORS = {"adam_l2": "#d62728", "adamw": "#2ca02c"}
MARKERS = {"adam_l2": "s", "adamw": "^"}


def load_results(results_root: Path) -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(results_root.glob("lam_*/seed_*/**/metrics.json")):
        if "seed_" not in str(metrics_path):
            continue
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        method = metrics_path.parent.name
        if method not in {"adam_l2", "adamw"}:
            continue
        config = payload.get("config", {})
        arguments = config.get("arguments", {})
        weight_decay = float(arguments.get("weight_decay", 0.0))
        final = payload["final"]
        rows.append(
            {
                "weight_decay": weight_decay,
                "method": method,
                "method_label": METHOD_LABELS[method],
                "seed": int(arguments.get("seed", 0)),
                "test_loss": final["test_loss"],
                "test_acc": final["test_acc"],
                "train_acc": final["train_acc"],
                "train_loss": final["train_loss"],
                "generalization_gap": final["generalization_gap"],
                "metrics_path": str(metrics_path),
            }
        )
    if not rows:
        raise FileNotFoundError(f"No sensitivity runs found under {results_root}")
    return pd.DataFrame(rows)


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = ["test_loss", "test_acc", "train_acc", "train_loss", "generalization_gap"]
    summary = (
        frame.groupby(["weight_decay", "method", "method_label"])[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join([str(part) for part in column if part]) for column in summary.columns
    ]
    summary["n_seeds"] = summary["test_acc_count"]
    return summary


def write_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{不同权重衰减系数下 Adam+L2 与 AdamW 的最终结果（10 个 Epoch，单次随机种子）}",
        r"  \label{tab:wd-sensitivity}",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{clccc}",
        r"    \toprule",
        r"    $\lambda$ & 算法 & 测试损失 & 测试准确率(\%) & 泛化间隙(\%) \\",
        r"    \midrule",
    ]
    lambdas = sorted(summary["weight_decay"].unique())
    for weight_decay in lambdas:
        label = "0" if weight_decay == 0 else f"$10^{{{int(np.log10(weight_decay))}}}$"
        sub = summary[summary["weight_decay"] == weight_decay]
        for index, method in enumerate(["adam_l2", "adamw"]):
            row = sub[sub["method"] == method]
            if row.empty:
                continue
            row = row.iloc[0]
            prefix = label if index == 0 else ""
            lines.append(
                "    {} & {} & {:.4f} & {:.2f} & {:.2f} \\\\".format(
                    prefix,
                    METHOD_LABELS[method],
                    row["test_loss_mean"],
                    row["test_acc_mean"],
                    row["generalization_gap_mean"],
                )
            )
        if weight_decay != lambdas[-1]:
            lines.append(r"    \midrule")
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_metric(summary: pd.DataFrame, metric: str, ylabel: str, name: str, out_dir: Path) -> None:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    lambdas = sorted(summary["weight_decay"].unique())
    positions = np.arange(len(lambdas))
    for method in ["adam_l2", "adamw"]:
        values = []
        errors = []
        for weight_decay in lambdas:
            row = summary[(summary["weight_decay"] == weight_decay) & (summary["method"] == method)]
            if row.empty:
                values.append(np.nan)
                errors.append(np.nan)
            else:
                values.append(row.iloc[0][f"{metric}_mean"])
                errors.append(row.iloc[0][f"{metric}_std"] if not pd.isna(row.iloc[0][f"{metric}_std"]) else 0.0)
        ax.errorbar(
            positions,
            values,
            yerr=errors,
            color=COLORS[method],
            marker=MARKERS[method],
            linewidth=1.8,
            capsize=3,
            label=METHOD_LABELS[method],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(["0", r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
    ax.set_xlabel(r"权重衰减系数 $\lambda$")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, out_dir / name)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=EXPERIMENT_DIR / "results")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    output_dir = ensure_dir(args.output_dir or results_root)
    frame = load_results(results_root)
    summary = aggregate(frame)
    frame.to_csv(output_dir / "final_metrics_per_seed.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    save_json(
        {
            "results_root": str(results_root),
            "summary": summary.to_dict(orient="records"),
        },
        output_dir / "summary.json",
    )
    write_table(summary, output_dir / "table5_2.tex")
    plot_metric(summary, "test_acc", "测试准确率（%）", "fig5_8_wd_test_acc", output_dir)
    plot_metric(summary, "generalization_gap", "泛化间隙（%）", "fig5_9_wd_gap", output_dir)
    print(summary.to_string(index=False))
    print(f"Figures and tables saved to {output_dir}")


if __name__ == "__main__":
    main()
