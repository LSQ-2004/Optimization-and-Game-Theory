"""ResNet-18 adapted for 32x32 CIFAR-10 inputs."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    """Build the standard CIFAR-10 ResNet-18 variant.

    The ImageNet stem (7x7 convolution, stride 2, max pooling) is replaced by
    a 3x3 convolution with stride 1 and no max pooling.  The rest of the
    network, including the residual blocks and the final linear layer, follows
    the usual ResNet-18 definition.
    """
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
