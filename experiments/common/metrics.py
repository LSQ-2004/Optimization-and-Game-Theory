"""Accuracy and loss accumulation used by the CIFAR-10 experiments."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float, int]:
    """Evaluate in fixed eval mode and return (mean loss, accuracy %, count)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        batch = targets.size(0)
        total_loss += float(loss.item()) * batch
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total += batch

    if total == 0:
        raise RuntimeError("Evaluation loader produced no samples")
    return total_loss / total, 100.0 * correct / total, total


@torch.no_grad()
def evaluate_with_penalty(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    decay_parameters,
    weight_decay: float,
) -> Dict[str, float]:
    """Return CE loss, accuracy and the diagnostic L2 penalty 0.5*lambda*||W||^2."""
    loss, acc, count = evaluate(model, loader, criterion, device)
    penalty = 0.0
    if weight_decay:
        penalty = 0.5 * float(weight_decay) * sum(
            float(parameter.detach().pow(2).sum().item()) for parameter in decay_parameters
        )
    return {
        "loss": loss,
        "accuracy": acc,
        "count": float(count),
        "l2_penalty": penalty,
    }
