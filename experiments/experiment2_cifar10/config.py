"""Shared configuration for the CIFAR-10 experiments."""
from __future__ import annotations

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = EXPERIMENT_DIR.parent
DATA_ROOT = EXPERIMENTS_DIR / "data"
RESULTS_ROOT = EXPERIMENT_DIR / "results"

METHODS = ("adam", "adam_l2", "adamw")
METHOD_LABELS = {"adam": "Adam", "adam_l2": "Adam+L2", "adamw": "AdamW"}
SEEDS = (42, 123, 2026)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

DEFAULTS = {
    "epochs": 50,
    "batch_size": 128,
    "eval_batch_size": 512,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "beta1": 0.9,
    "beta2": 0.999,
    "eps": 1e-8,
    "num_workers": 0,
    "amp": True,
}
