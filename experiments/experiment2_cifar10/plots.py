"""Aggregate the CIFAR-10 runs and draw figures 5-4 to 5-7."""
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
from config import METHOD_LABELS, METHODS, RESULTS_ROOT  # noqa: E402

COLORS = {"adam": "#1f77b4", "adam_l2": "#d62728", "adamw": "#2ca02c"}
MARKERS = {"adam": "o", "adam_l2": "s", "adamw": "^"}


def load_runs(results_root: Path) -> pd.DataFrame:
    frames = []
    for metrics_path in sorted(results_root.glob("seed_*/**/metrics.csv")):
        method = metrics_path.parent.name
        if method not in METHODS:
            continue
        seed = metrics_path.parent.parent.name.replace("seed_", "")
        try:
            seed_int = int(seed)
        except ValueError:
            continue
        frame = pd.read_csv(metrics_path)
        frame["method"] = method
        frame["seed"] = seed_int
        frame["metrics_path"] = str(metrics_path)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No metrics.csv files found under {results_root}")
    return pd.concat(frames, ignore_index=True)


def aggregate_curves(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "train_loss",
        "train_acc",
        "test_loss",
        "test_acc",
        "generalization_gap",
    ]
    grouped = frame.groupby(["method", "epoch"])[metrics].agg(["mean", "std"]).reset_index()
    grouped.columns = [
        "_".join([str(part) for part in column if part]) for column in grouped.columns
    ]
    return grouped


def final_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    final = frame.sort_values("epoch").groupby(["seed", "method"]).tail(1).copy()
    metrics = [
        "train_loss",
        "train_acc",
        "test_loss",
        "test_acc",
        "generalization_gap",
        "train_objective",
    ]
    summary = (
        final.groupby("method")[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join([str(part) for part in column if part]) for column in summary.columns
    ]
    summary["method_label"] = summary["method"].map(METHOD_LABELS)
    summary["n_seeds"] = summary["train_loss_count"]
    ordered = ["method", "method_label", "n_seeds"] + [
        column
        for column in summary.columns
        if column not in {"method", "method_label", "n_seeds"}
    ]
    return final, summary[ordered]


def write_latex_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        r"  \caption{不同优化算法在 CIFAR-10 上的最终实验结果（30 个 Epoch，均值 $\pm$ 标准差，三次随机种子；训练损失为交叉熵，准确率与泛化间隙单位为\%）}",
        r"  \label{tab:cifar-final}",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{@{}lccccc@{}}",
        r"    \toprule",
        r"    算法 & 训练损失 & 训练准确率 & 测试损失 & 测试准确率 & 泛化间隙 \\",
        r"    \midrule",
    ]
    for method in METHODS:
        row = summary[summary["method"] == method].iloc[0]
        label = METHOD_LABELS[method]
        lines.append(
            "    {} & ${:.5f}\\pm{:.5f}$ & ${:.2f}\\pm{:.2f}$ & ${:.4f}\\pm{:.4f}$ & ${:.2f}\\pm{:.2f}$ & ${:.2f}\\pm{:.2f}$ \\\\".format(
                label,
                row["train_loss_mean"],
                row["train_loss_std"],
                row["train_acc_mean"],
                row["train_acc_std"],
                row["test_loss_mean"],
                row["test_loss_std"],
                row["test_acc_mean"],
                row["test_acc_std"],
                row["generalization_gap_mean"],
                row["generalization_gap_std"],
            )
        )
    lines.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_curves(curves: pd.DataFrame, out_dir: Path) -> None:
    plt = setup_matplotlib()

    specifications = [
        ("train_loss", r"训练损失（交叉熵）", "fig5_4_train_loss"),
        ("test_acc", "测试准确率（%）", "fig5_5_test_acc"),
        ("test_loss", r"测试损失（交叉熵）", "fig5_6_test_loss"),
    ]
    for metric, ylabel, name in specifications:
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        for method in METHODS:
            sub = curves[curves["method"] == method].sort_values("epoch")
            ax.plot(
                sub["epoch"],
                sub[f"{metric}_mean"],
                color=COLORS[method],
                linewidth=1.8,
                label=METHOD_LABELS[method],
            )
            lower = sub[f"{metric}_mean"] - sub[f"{metric}_std"].fillna(0.0)
            upper = sub[f"{metric}_mean"] + sub[f"{metric}_std"].fillna(0.0)
            ax.fill_between(
                sub["epoch"],
                lower,
                upper,
                color=COLORS[method],
                alpha=0.16,
                linewidth=0,
            )
        ax.set_xlabel("训练轮次")
        ax.set_ylabel(ylabel)
        ax.set_xlim(1, int(curves["epoch"].max()))
        ax.legend()
        fig.tight_layout()
        save_figure(fig, out_dir / name)
        plt.close(fig)


def plot_accuracy_bars(final: pd.DataFrame, out_dir: Path) -> None:
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(METHODS))
    width = 0.34
    train_means = [
        final[final["method"] == method]["train_acc"].mean() for method in METHODS
    ]
    train_stds = [
        final[final["method"] == method]["train_acc"].std(ddof=1) for method in METHODS
    ]
    test_means = [
        final[final["method"] == method]["test_acc"].mean() for method in METHODS
    ]
    test_stds = [
        final[final["method"] == method]["test_acc"].std(ddof=1) for method in METHODS
    ]

    ax.bar(
        x - width / 2,
        train_means,
        width,
        yerr=train_stds,
        capsize=3,
        color="#8c8c8c",
        label="训练准确率",
    )
    ax.bar(
        x + width / 2,
        test_means,
        width,
        yerr=test_stds,
        capsize=3,
        color="#4c72b0",
        label="测试准确率",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[method] for method in METHODS])
    ax.set_ylabel("准确率（%）")
    ax.set_ylim(0, 100)
    ax.legend()
    for index, method in enumerate(METHODS):
        gap = train_means[index] - test_means[index]
        ax.text(index, 3, f"间隙 {gap:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig5_7_train_test_acc")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    output_dir = ensure_dir(args.output_dir or results_root)
    frame = load_runs(results_root)
    curves = aggregate_curves(frame)
    final, summary = final_summary(frame)

    curves.to_csv(output_dir / "curves_mean_std.csv", index=False)
    final.to_csv(output_dir / "final_metrics_per_seed.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)

    paired = final.pivot(index="seed", columns="method", values=["test_acc", "generalization_gap"])
    paired_rows = []
    for seed in sorted(final["seed"].unique()):
        row = {"seed": seed}
        for metric in ["test_acc", "generalization_gap"]:
            row[f"adamw_minus_adam_{metric}"] = (
                paired.loc[seed, (metric, "adamw")] - paired.loc[seed, (metric, "adam")]
            )
            row[f"adamw_minus_adam_l2_{metric}"] = (
                paired.loc[seed, (metric, "adamw")] - paired.loc[seed, (metric, "adam_l2")]
            )
            row[f"adam_l2_minus_adam_{metric}"] = (
                paired.loc[seed, (metric, "adam_l2")] - paired.loc[seed, (metric, "adam")]
            )
        paired_rows.append(row)
    paired_frame = pd.DataFrame(paired_rows)
    paired_frame.to_csv(output_dir / "paired_differences.csv", index=False)

    save_json(
        {
            "results_root": str(results_root),
            "methods": list(METHODS),
            "n_runs": int(frame.groupby(["seed", "method"]).ngroups),
            "summary": summary.to_dict(orient="records"),
            "paired_differences": paired_frame.to_dict(orient="records"),
        },
        output_dir / "summary.json",
    )
    write_latex_table(summary, output_dir / "table5_1.tex")
    plot_curves(curves, output_dir)
    plot_accuracy_bars(final, output_dir)
    print(summary.to_string(index=False))
    print(f"Figures and tables saved to {output_dir}")


if __name__ == "__main__":
    main()
