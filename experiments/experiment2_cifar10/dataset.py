"""CIFAR-10 data loading and augmentation."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from common.seed import worker_init_fn  # noqa: E402
from config import CIFAR10_MEAN, CIFAR10_STD  # noqa: E402


def _transforms(augment: bool) -> transforms.Compose:
    operations = []
    if augment:
        operations.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return transforms.Compose(operations)


def build_datasets(
    data_root: str | Path,
    download: bool = False,
    max_train_samples: int = 0,
    max_test_samples: int = 0,
) -> Tuple[datasets.CIFAR10, datasets.CIFAR10, datasets.CIFAR10]:
    """Return augmented training, clean training and test datasets.

    ``download`` is False by default because the official archive was fetched
    separately on the machine used for the reported experiments.  Setting it
    to True lets torchvision handle the download when the environment permits.
    """
    root = str(data_root)
    try:
        train_aug = datasets.CIFAR10(root=root, train=True, download=download, transform=_transforms(True))
        train_eval = datasets.CIFAR10(root=root, train=True, download=download, transform=_transforms(False))
        test = datasets.CIFAR10(root=root, train=False, download=download, transform=_transforms(False))
    except Exception as exc:  # noqa: BLE001 - provide a clear path for the user
        raise RuntimeError(
            f"Could not load CIFAR-10 from {root}. The expected directory is "
            f"{Path(root) / 'cifar-10-batches-py'}. Run the dataset download step first."
        ) from exc

    if max_train_samples and max_train_samples < len(train_aug):
        indices = list(range(max_train_samples))
        train_aug = Subset(train_aug, indices)
        train_eval = Subset(train_eval, indices)
    if max_test_samples and max_test_samples < len(test):
        test = Subset(test, list(range(max_test_samples)))
    return train_aug, train_eval, test


def build_loaders(
    data_root: str | Path,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    seed: int = 42,
    download: bool = False,
    max_train_samples: int = 0,
    max_test_samples: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_aug, train_eval, test = build_datasets(
        data_root,
        download=download,
        max_train_samples=max_train_samples,
        max_test_samples=max_test_samples,
    )
    pin_memory = torch.cuda.is_available()
    common = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": worker_init_fn,
    }
    if num_workers > 0:
        common["prefetch_factor"] = 2

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(seed)
    eval_generator = torch.Generator()
    eval_generator.manual_seed(seed + 1)
    test_generator = torch.Generator()
    test_generator.manual_seed(seed + 2)

    train_aug_loader = DataLoader(
        train_aug,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_generator,
        drop_last=False,
        **common,
    )
    train_eval_loader = DataLoader(
        train_eval,
        batch_size=eval_batch_size,
        shuffle=False,
        generator=eval_generator,
        drop_last=False,
        **common,
    )
    test_loader = DataLoader(
        test,
        batch_size=eval_batch_size,
        shuffle=False,
        generator=test_generator,
        drop_last=False,
        **common,
    )
    return train_aug_loader, train_eval_loader, test_loader
