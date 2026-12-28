"""Check the manual 2-D optimizer against PyTorch's Adam and AdamW."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.utils import save_json  # noqa: E402
from optimizer import AdamFamily  # noqa: E402


def run_torch(kind: str, steps: int, lr: float, wd: float, beta1: float, beta2: float, eps: float) -> torch.Tensor:
    theta = torch.tensor([5.0, 5.0], dtype=torch.float64, requires_grad=True)
    if kind == "adam":
        optimizer = torch.optim.Adam([theta], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)
    elif kind == "adamw":
        optimizer = torch.optim.AdamW([theta], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)
    else:
        raise ValueError(kind)
    for _ in range(steps):
        x, y = theta[0], theta[1]
        loss = 0.5 * (x * x + 100.0 * y * y)
        if kind == "adam" and wd:
            loss = loss + 0.5 * wd * (x * x + y * y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return theta.detach().clone()


def run_manual(kind: str, steps: int, lr: float, wd: float, beta1: float, beta2: float, eps: float) -> torch.Tensor:
    theta = torch.tensor([5.0, 5.0], dtype=torch.float64)
    if kind == "adam":
        optimizer = AdamFamily(theta, lr=lr, beta1=beta1, beta2=beta2, eps=eps, l2_strength=wd)
    elif kind == "adamw":
        optimizer = AdamFamily(theta, lr=lr, beta1=beta1, beta2=beta2, eps=eps, decoupled_wd=wd)
    else:
        raise ValueError(kind)
    for _ in range(steps):
        x, y = optimizer.theta[0], optimizer.theta[1]
        grad = torch.stack([x, 100.0 * y])
        optimizer.step(grad)
    return optimizer.theta.detach().clone()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    args = parser.parse_args()

    results = {}
    for kind in ["adam", "adamw"]:
        torch_value = run_torch(kind, args.steps, args.lr, args.weight_decay, 0.9, 0.999, 1e-8)
        manual_value = run_manual(kind, args.steps, args.lr, args.weight_decay, 0.9, 0.999, 1e-8)
        diff = (torch_value - manual_value).abs().max().item()
        results[kind] = {
            "torch": torch_value.tolist(),
            "manual": manual_value.tolist(),
            "max_abs_diff": diff,
        }
        print(f"{kind}: max_abs_diff={diff:.3e}")

    out = Path(__file__).resolve().parent / "results" / "optimizer_validation.json"
    save_json(results, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
