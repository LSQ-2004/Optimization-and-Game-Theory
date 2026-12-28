"""Train one CIFAR-10 run for Adam, Adam+L2 or AdamW."""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from common.metrics import evaluate  # noqa: E402
from common.seed import set_seed  # noqa: E402
from common.utils import (  # noqa: E402
    count_parameters,
    ensure_dir,
    environment_info,
    get_device,
    save_json,
)
from config import DATA_ROOT, DEFAULTS, METHOD_LABELS, METHODS, RESULTS_ROOT  # noqa: E402
from dataset import build_loaders  # noqa: E402
from fast_data import (  # noqa: E402
    evaluate_tensors,
    iterate_train_batches,
    load_cifar_tensors,
    make_generator,
)
from model import build_resnet18_cifar10  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULTS["eval_batch_size"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument("--beta1", type=float, default=DEFAULTS["beta1"])
    parser.add_argument("--beta2", type=float, default=DEFAULTS["beta2"])
    parser.add_argument("--eps", type=float, default=DEFAULTS["eps"])
    parser.add_argument("--num-workers", type=int, default=DEFAULTS["num_workers"])
    parser.add_argument(
        "--loader",
        choices=["memory", "torchvision"],
        default="memory",
        help="memory uses vectorized tensor augmentation; torchvision uses DataLoader",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def configure_logging(run_dir: Path, level: str) -> logging.Logger:
    logger = logging.getLogger("cifar10_train")
    logger.setLevel(level)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(run_dir / "train.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def prepare_initialization(
    seed: int,
    output_root: Path,
    init_checkpoint: Path | None,
    logger: logging.Logger,
) -> Path:
    if init_checkpoint is not None:
        if not init_checkpoint.exists():
            raise FileNotFoundError(f"Initialization checkpoint not found: {init_checkpoint}")
        return init_checkpoint

    init_dir = ensure_dir(output_root / "_initializations")
    init_path = init_dir / f"resnet18_seed{seed}.pt"
    if init_path.exists():
        return init_path

    set_seed(seed)
    model = build_resnet18_cifar10()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "note": "Identical initialization shared by all optimizers for this seed.",
        },
        init_path,
    )
    logger.info("Created shared initialization: %s", init_path)
    return init_path


def build_optimizer(
    method: str,
    model: nn.Module,
    weight_decay: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
):
    decay_params = [parameter for parameter in model.parameters() if parameter.ndim > 1]
    no_decay_params = [parameter for parameter in model.parameters() if parameter.ndim == 1]
    if method == "adamw":
        groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=eps)
    else:
        groups = [
            {"params": decay_params, "weight_decay": 0.0},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.Adam(groups, lr=lr, betas=(beta1, beta2), eps=eps)
    return optimizer, decay_params, no_decay_params


def main() -> None:
    args = parse_args()
    run_dir = ensure_dir(args.output_root / f"seed_{args.seed}" / args.method)
    if (run_dir / "metrics.json").exists() and not args.overwrite:
        raise FileExistsError(
            f"Run already exists: {run_dir}. Pass --overwrite to replace it or use run_all.py --resume."
        )

    logger = configure_logging(run_dir, args.log_level)
    logger.info("Starting run: method=%s seed=%s epochs=%s", args.method, args.seed, args.epochs)
    logger.info("Arguments: %s", vars(args))

    device = get_device(None if args.device == "auto" else args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    logger.info("Device: %s | AMP: %s", device, use_amp)

    try:
        init_path = prepare_initialization(args.seed, args.output_root, args.init_checkpoint, logger)
        set_seed(args.seed, deterministic=args.deterministic)
        if not args.deterministic:
            torch.backends.cudnn.benchmark = True
        model = build_resnet18_cifar10().to(device)
        initialization = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(initialization["model_state_dict"])
        # Reset the RNG after model construction so that data order and
        # augmentation are identical for every optimizer at this seed.
        set_seed(args.seed, deterministic=args.deterministic)
        if not args.deterministic:
            torch.backends.cudnn.benchmark = True

        train_data = None
        train_aug_loader = None
        train_eval_loader = None
        test_loader = None
        train_generator = None
        if args.loader == "memory":
            train_data = load_cifar_tensors(
                args.data_root,
                device=device,
                download=args.download,
                max_train_samples=args.max_train_samples,
                max_test_samples=args.max_test_samples,
            )
            train_generator = make_generator(args.seed + 100, device)
        else:
            train_aug_loader, train_eval_loader, test_loader = build_loaders(
                args.data_root,
                batch_size=args.batch_size,
                eval_batch_size=args.eval_batch_size,
                num_workers=args.num_workers,
                seed=args.seed,
                download=args.download,
                max_train_samples=args.max_train_samples,
                max_test_samples=args.max_test_samples,
            )

        optimizer, decay_params, no_decay_params = build_optimizer(
            args.method,
            model,
            args.weight_decay,
            args.lr,
            args.beta1,
            args.beta2,
            args.eps,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=0.0
        )
        criterion = nn.CrossEntropyLoss()
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        config = {
            "arguments": vars(args),
            "method_label": METHOD_LABELS[args.method],
            "model": "ResNet-18 (3x3 stem, stride 1, no maxpool, 10 classes)",
            "dataset": "CIFAR-10",
            "decay_parameter_count": sum(parameter.numel() for parameter in decay_params),
            "no_decay_parameter_count": sum(parameter.numel() for parameter in no_decay_params),
            "total_parameter_count": count_parameters(model),
            "decay_policy": "weight decay/L2 applied only to parameters with ndim > 1 (bias and BatchNorm excluded)",
            "initialization_checkpoint": str(init_path),
            "run_dir": str(run_dir),
            "device": str(device),
            "amp_enabled": use_amp,
            "scheduler": "CosineAnnealingLR(T_max=epochs, eta_min=0)",
            "data_pipeline": args.loader,
            "deterministic": bool(args.deterministic),
            "environment": environment_info(),
        }
        save_json(config, run_dir / "config.json")
        logger.info(
            "Parameters: total=%d decay=%d no_decay=%d",
            config["total_parameter_count"],
            config["decay_parameter_count"],
            config["no_decay_parameter_count"],
        )

        history: List[Dict] = []
        best_test_acc = -1.0
        best_epoch = 0
        best_metrics: Dict = {}
        best_path = run_dir / "best.pt"
        last_path = run_dir / "last.pt"
        total_start = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            batch_loss_sum = torch.zeros((), device=device)
            batch_correct = torch.zeros((), device=device, dtype=torch.long)
            batch_total = 0

            if args.loader == "memory":
                batches = iterate_train_batches(
                    train_data["train_images"],
                    train_data["train_labels"],
                    args.batch_size,
                    train_data["mean"],
                    train_data["std"],
                    train_generator,
                    augment=True,
                )
            else:
                batches = train_aug_loader

            for images, targets in batches:
                if args.loader == "torchvision":
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    ce_loss = criterion(logits, targets)
                    loss = ce_loss
                    if args.method == "adam_l2" and args.weight_decay:
                        l2_penalty = 0.5 * args.weight_decay * sum(
                            parameter.pow(2).sum() for parameter in decay_params
                        )
                        loss = ce_loss + l2_penalty

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                batch_size = targets.size(0)
                batch_loss_sum += ce_loss.detach() * batch_size
                batch_correct += (logits.argmax(dim=1) == targets).sum()
                batch_total += batch_size

            train_batch_loss = float((batch_loss_sum / batch_total).item())
            train_batch_acc = 100.0 * int(batch_correct.item()) / batch_total

            # The reported training metrics are computed in eval mode on the
            # clean (non-augmented) training set, so they are comparable with
            # the test metrics.
            if args.loader == "memory":
                train_loss, train_acc, train_count = evaluate_tensors(
                    model,
                    train_data["train_images"],
                    train_data["train_labels"],
                    args.eval_batch_size,
                    criterion,
                    train_data["mean"],
                    train_data["std"],
                    use_amp=use_amp,
                )
                test_loss, test_acc, test_count = evaluate_tensors(
                    model,
                    train_data["test_images"],
                    train_data["test_labels"],
                    args.eval_batch_size,
                    criterion,
                    train_data["mean"],
                    train_data["std"],
                    use_amp=use_amp,
                )
            else:
                train_loss, train_acc, train_count = evaluate(
                    model, train_eval_loader, criterion, device, use_amp=use_amp
                )
                test_loss, test_acc, test_count = evaluate(
                    model, test_loader, criterion, device, use_amp=use_amp
                )

            l2_penalty = 0.0
            if args.weight_decay:
                l2_penalty = 0.5 * args.weight_decay * sum(
                    float(parameter.detach().pow(2).sum().item()) for parameter in decay_params
                )
            train_objective = train_loss + l2_penalty if args.method == "adam_l2" else train_loss
            lr_used = optimizer.param_groups[0]["lr"]
            scheduler.step()
            elapsed = time.perf_counter() - total_start
            epoch_time = time.perf_counter() - epoch_start

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "generalization_gap": train_acc - test_acc,
                "train_batch_loss": train_batch_loss,
                "train_batch_acc": train_batch_acc,
                "train_l2_penalty": l2_penalty,
                "train_objective": train_objective,
                "lr": lr_used,
                "epoch_time_sec": epoch_time,
                "elapsed_sec": elapsed,
                "train_eval_samples": train_count,
                "test_eval_samples": test_count,
            }
            history.append(row)
            write_csv(run_dir / "metrics.csv", history)
            save_json(
                {
                    "history": history,
                    "best_test_acc": best_test_acc,
                    "best_epoch": best_epoch,
                    "config": config,
                },
                run_dir / "metrics.json",
            )

            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_epoch = epoch
                best_metrics = dict(row)
                save_json(best_metrics, run_dir / "best_metrics.json")
                if not args.no_checkpoint:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "epoch": epoch,
                            "metrics": row,
                            "config": config,
                        },
                        best_path,
                    )

            logger.info(
                "epoch %03d/%03d | train loss %.4f acc %.2f | test loss %.4f acc %.2f | gap %.2f | lr %.3e | %.1fs",
                epoch,
                args.epochs,
                train_loss,
                train_acc,
                test_loss,
                test_acc,
                train_acc - test_acc,
                lr_used,
                epoch_time,
            )

        if not args.no_checkpoint:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": args.epochs,
                    "metrics": history[-1],
                    "config": config,
                },
                last_path,
            )

        total_time = time.perf_counter() - total_start
        final_metrics = dict(history[-1])
        summary = {
            "final": final_metrics,
            "best": {"epoch": best_epoch, "test_acc": best_test_acc, **best_metrics},
            "total_time_sec": total_time,
            "config": config,
            "history": history,
            "environment": environment_info(),
        }
        save_json(summary, run_dir / "metrics.json")
        save_json(final_metrics, run_dir / "final_metrics.json")
        logger.info("Finished run in %.1fs. Best test acc %.2f at epoch %d.", total_time, best_test_acc, best_epoch)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        logger.exception("Run failed")
        raise


if __name__ == "__main__":
    main()
