"""Experiment 1: Adam vs. Adam+L2 vs. AdamW on an anisotropic quadratic.

The task is deliberately low-dimensional so that the parameter trajectories
and the difference between coupled L2 and decoupled weight decay can be
inspected directly.  The script saves every iteration, the final summary and
three figures.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.plotting import setup_matplotlib, save_figure  # noqa: E402
from common.utils import ensure_dir, save_json  # noqa: E402
from optimizer import AdamFamily  # noqa: E402


def objective(theta: torch.Tensor) -> torch.Tensor:
    x, y = theta[0], theta[1]
    return 0.5 * (x * x + 100.0 * y * y)


def gradient(theta: torch.Tensor) -> torch.Tensor:
    x, y = theta[0], theta[1]
    return torch.stack([x, 100.0 * y])


def run_one(
    name: str,
    l2_strength: float,
    decoupled_wd: float,
    config: argparse.Namespace,
) -> list[dict]:
    theta = torch.tensor([config.initial_x, config.initial_y], dtype=torch.float64)
    optimizer = AdamFamily(
        theta,
        lr=config.lr,
        beta1=config.beta1,
        beta2=config.beta2,
        eps=config.eps,
        l2_strength=l2_strength,
        decoupled_wd=decoupled_wd,
    )

    rows: list[dict] = []

    def record(step: int) -> None:
        theta_now = optimizer.theta.detach()
        f_value = float(objective(theta_now))
        norm_sq = float(torch.dot(theta_now, theta_now))
        rows.append(
            {
                "algorithm": name,
                "step": step,
                "x": float(theta_now[0]),
                "y": float(theta_now[1]),
                "f_original": f_value,
                "f_l2_objective": f_value + 0.5 * config.weight_decay * norm_sq,
                "param_norm": norm_sq**0.5,
                "distance_to_opt": norm_sq**0.5,
                "grad_norm_original": float(torch.linalg.norm(gradient(theta_now))),
            }
        )

    record(0)
    for step in range(1, config.steps + 1):
        grad = gradient(optimizer.theta.detach())
        optimizer.step(grad)
        record(step)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(all_rows: list[dict], config: argparse.Namespace, result_dir: Path) -> None:
    plt = setup_matplotlib()
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(all_rows)
    colors = {"Adam": "#1f77b4", "Adam+L2": "#d62728", "AdamW": "#2ca02c"}
    linestyles = {"Adam": "-", "Adam+L2": "--", "AdamW": "-."}
    labels = {"Adam": "Adam", "Adam+L2": r"Adam+L2", "AdamW": "AdamW"}

    # Figure 5-1: trajectories on the contour map.
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    grid_x = np.linspace(-6.0, 6.0, 400)
    grid_y = np.linspace(-6.0, 6.0, 400)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = 0.5 * (xx**2 + 100.0 * yy**2)
    levels = np.geomspace(0.05, 2500.0, 18)
    contour = ax.contour(xx, yy, zz, levels=levels, cmap="Greys", linewidths=0.7, alpha=0.8)
    ax.clabel(contour, inline=True, fontsize=7, fmt="%.1g")
    for name in ["Adam", "Adam+L2", "AdamW"]:
        sub = frame[frame["algorithm"] == name]
        ax.plot(
            sub["x"],
            sub["y"],
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.9,
            label=labels[name],
        )
        ax.scatter(sub["x"].iloc[0], sub["y"].iloc[0], color=colors[name], marker="o", s=32, zorder=5)
        ax.scatter(sub["x"].iloc[-1], sub["y"].iloc[-1], color=colors[name], marker="x", s=48, zorder=6)
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-6.0, 6.0)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title("不同算法在二维各向异性二次函数上的参数轨迹")
    ax.legend(loc="upper right")
    save_figure(fig, result_dir / "fig5_1_trajectories")
    plt.close(fig)

    # Figure 5-2: original objective and the common L2-augmented diagnostic.
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))
    for name in ["Adam", "Adam+L2", "AdamW"]:
        sub = frame[frame["algorithm"] == name]
        axes[0].plot(
            sub["step"],
            sub["f_original"],
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.7,
            label=labels[name],
        )
        axes[1].plot(
            sub["step"],
            sub["f_l2_objective"],
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.7,
            label=labels[name],
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("迭代步数")
    axes[0].set_ylabel(r"原始目标 $f(\theta)$")
    axes[0].set_title("(a) 原始目标函数")
    axes[0].legend()
    axes[1].set_yscale("log")
    axes[1].set_xlabel("迭代步数")
    axes[1].set_ylabel(r"$f(\theta)+\frac{\lambda}{2}\|\theta\|_2^2$")
    axes[1].set_title("(b) 增广目标（Adam+L2 的实际目标，其余为诊断）")
    axes[1].legend()
    fig.tight_layout()
    save_figure(fig, result_dir / "fig5_2_objectives")
    plt.close(fig)

    # Figure 5-3: parameter norm.
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for name in ["Adam", "Adam+L2", "AdamW"]:
        sub = frame[frame["algorithm"] == name]
        ax.plot(
            sub["step"],
            sub["param_norm"],
            color=colors[name],
            linestyle=linestyles[name],
            linewidth=1.8,
            label=labels[name],
        )
    ax.set_yscale("log")
    ax.set_xlabel("迭代步数")
    ax.set_ylabel(r"参数范数 $\|\theta\|_2$")
    ax.set_title("不同算法的参数范数变化")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, result_dir / "fig5_3_param_norm")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--initial-x", type=float, default=5.0)
    parser.add_argument("--initial-y", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    result_dir = ensure_dir(args.results_dir)

    all_rows: list[dict] = []
    summary: list[dict] = []
    for name, l2_strength, decoupled_wd in [
        ("Adam", 0.0, 0.0),
        ("Adam+L2", args.weight_decay, 0.0),
        ("AdamW", 0.0, args.weight_decay),
    ]:
        rows = run_one(name, l2_strength, decoupled_wd, args)
        all_rows.extend(rows)
        last = rows[-1]
        summary.append(
            {
                "algorithm": name,
                "final_x": last["x"],
                "final_y": last["y"],
                "final_f_original": last["f_original"],
                "final_f_l2_objective": last["f_l2_objective"],
                "final_param_norm": last["param_norm"],
                "final_distance_to_opt": last["distance_to_opt"],
                "final_grad_norm_original": last["grad_norm_original"],
                "min_f_original": min(row["f_original"] for row in rows),
                "min_f_step": min(rows, key=lambda row: row["f_original"])["step"],
            }
        )
        write_csv(result_dir / f"{name.lower().replace('+', '_')}.csv", rows)
        print(f"[{name}] final f={last['f_original']:.6e}, ||theta||={last['param_norm']:.6e}")

    write_csv(result_dir / "trajectories.csv", all_rows)
    write_csv(result_dir / "summary.csv", summary)
    save_json(
        {
            "config": vars(args),
            "summary": summary,
            "objective": "f(x,y)=0.5*(x^2+100*y^2)",
            "notes": (
                "Adam+L2 adds 0.5*lambda*||theta||^2 to the objective and feeds its "
                "gradient to Adam. AdamW uses the plain gradient for moments and "
                "applies decoupled weight decay. f_l2_objective is a common diagnostic; "
                "it is the actual objective only for Adam+L2."
            ),
        },
        result_dir / "summary.json",
    )
    if not args.no_plots:
        make_figures(all_rows, args, result_dir)
    print(f"Results saved to {result_dir}")


if __name__ == "__main__":
    main()
