"""Standalone evaluation of a saved CIFAR-10 checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from common.metrics import evaluate  # noqa: E402
from common.seed import set_seed  # noqa: E402
from common.utils import get_device, save_json  # noqa: E402
from config import DATA_ROOT  # noqa: E402
from dataset import build_loaders  # noqa: E402
from model import build_resnet18_cifar10  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(None if args.device == "auto" else args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model = build_resnet18_cifar10().to(device)
    model.load_state_dict(state_dict)

    _, train_eval_loader, test_loader = build_loaders(
        args.data_root,
        batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )
    criterion = nn.CrossEntropyLoss()
    use_amp = bool(torch.cuda.is_available() and device.type == "cuda")
    train_loss, train_acc, train_n = evaluate(
        model, train_eval_loader, criterion, device, use_amp=use_amp
    )
    test_loss, test_acc, test_n = evaluate(
        model, test_loader, criterion, device, use_amp=use_amp
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "train_loss": train_loss,
        "train_acc": train_acc,
        "train_samples": train_n,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_samples": test_n,
        "gap": train_acc - test_acc,
    }
    print(result)
    if args.output:
        save_json(result, args.output)


if __name__ == "__main__":
    main()
