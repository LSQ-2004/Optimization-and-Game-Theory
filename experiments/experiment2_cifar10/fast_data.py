"""In-memory CIFAR-10 pipeline used for the reported runs.

The original experiments used the standard torchvision pipeline.  On the
available 4 GB laptop GPU, decoding and augmenting CIFAR-10 images in the main
process made every epoch substantially slower than the network itself.  This
module keeps the same data, the same normalization and the same
RandomCrop(32, padding=4) + RandomHorizontalFlip augmentation, but performs
the batch construction and augmentation with vectorized tensor operations.
It still uses ``torchvision.datasets.CIFAR10`` to read the official archive.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import datasets

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from config import CIFAR10_MEAN, CIFAR10_STD  # noqa: E402


def load_cifar_tensors(
    data_root: str | Path,
    device: torch.device,
    download: bool = False,
    max_train_samples: int = 0,
    max_test_samples: int = 0,
) -> dict:
    root = str(data_root)
    try:
        train = datasets.CIFAR10(root=root, train=True, download=download, transform=None)
        test = datasets.CIFAR10(root=root, train=False, download=download, transform=None)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not load CIFAR-10 from {root}. Expected {Path(root) / 'cifar-10-batches-py'}."
        ) from exc

    train_images = torch.from_numpy(train.data).permute(0, 3, 1, 2).contiguous()
    train_labels = torch.tensor(train.targets, dtype=torch.long)
    test_images = torch.from_numpy(test.data).permute(0, 3, 1, 2).contiguous()
    test_labels = torch.tensor(test.targets, dtype=torch.long)

    if max_train_samples and max_train_samples < train_images.shape[0]:
        train_images = train_images[:max_train_samples]
        train_labels = train_labels[:max_train_samples]
    if max_test_samples and max_test_samples < test_images.shape[0]:
        test_images = test_images[:max_test_samples]
        test_labels = test_labels[:max_test_samples]

    return {
        "train_images": train_images.to(device),
        "train_labels": train_labels.to(device),
        "test_images": test_images.to(device),
        "test_labels": test_labels.to(device),
        "mean": torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1),
        "std": torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1),
    }


def normalize_batch(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (images - mean) / std


def augment_batch(
    images: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """Apply per-image random crop and horizontal flip to a float batch in [0, 1]."""
    batch_size = images.shape[0]
    device = images.device
    padded = F.pad(images, (4, 4, 4, 4), mode="constant", value=0.0)

    offsets_y = torch.randint(0, 9, (batch_size, 1, 1), device=device, generator=generator)
    offsets_x = torch.randint(0, 9, (batch_size, 1, 1), device=device, generator=generator)

    height_base = torch.arange(32, device=device).view(1, 1, 32)
    height_index = (height_base + offsets_y).unsqueeze(-1).expand(batch_size, 3, 32, 40)
    cropped = padded.gather(2, height_index)

    width_base = torch.arange(32, device=device).view(1, 1, 32)
    width_index = (width_base + offsets_x).unsqueeze(1).expand(batch_size, 3, 32, 32)
    cropped = cropped.gather(3, width_index)

    flip_mask = torch.rand(batch_size, device=device, generator=generator) < 0.5
    if bool(flip_mask.any()):
        cropped[flip_mask] = torch.flip(cropped[flip_mask], dims=[3])
    return cropped


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def iterate_train_batches(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    generator: torch.Generator,
    augment: bool = True,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    permutation = torch.randperm(images.shape[0], device=images.device, generator=generator)
    for start in range(0, images.shape[0], batch_size):
        indices = permutation[start : start + batch_size]
        batch_images = images[indices].float().div_(255.0)
        if augment:
            batch_images = augment_batch(batch_images, generator)
        batch_images = normalize_batch(batch_images, mean, std)
        yield batch_images, labels[indices]


@torch.inference_mode()
def evaluate_tensors(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    criterion: nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
    use_amp: bool = False,
) -> Tuple[float, float, int]:
    model.eval()
    total_loss = torch.zeros((), device=images.device)
    correct = torch.zeros((), device=images.device, dtype=torch.long)
    total = 0
    for start in range(0, images.shape[0], batch_size):
        end = min(start + batch_size, images.shape[0])
        batch_images = images[start:end].float().div_(255.0)
        batch_images = normalize_batch(batch_images, mean, std)
        batch_labels = labels[start:end]
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(batch_images)
            loss = criterion(logits, batch_labels)
        size = batch_labels.shape[0]
        total_loss += loss.detach() * size
        correct += (logits.argmax(dim=1) == batch_labels).sum()
        total += size
    return float((total_loss / total).item()), 100.0 * int(correct.item()) / total, total
