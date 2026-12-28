"""A small, explicit Adam / Adam+L2 / AdamW implementation for the 2-D study.

The implementation intentionally keeps the three mechanisms separate:

* ``adam``: no weight decay;
* ``adam_l2``: the gradient receives ``l2_strength * theta`` before the moment
  estimates, i.e. the optimizer sees the gradient of the augmented objective;
* ``adamw``: the moment estimates see the plain gradient and the parameter is
  shrunk separately by ``1 - lr * decoupled_wd``.
"""
from __future__ import annotations

import torch


class AdamFamily:
    def __init__(
        self,
        theta: torch.Tensor,
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        l2_strength: float = 0.0,
        decoupled_wd: float = 0.0,
    ) -> None:
        self.theta = theta.detach().clone()
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.l2_strength = float(l2_strength)
        self.decoupled_wd = float(decoupled_wd)
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.t = 0

    def step(self, grad: torch.Tensor) -> torch.Tensor:
        if grad.shape != self.theta.shape:
            raise ValueError(f"gradient shape {tuple(grad.shape)} != parameter shape {tuple(self.theta.shape)}")

        self.t += 1
        theta = self.theta

        if self.decoupled_wd:
            theta = theta * (1.0 - self.lr * self.decoupled_wd)
        g = grad
        if self.l2_strength:
            g = g + self.l2_strength * theta

        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * g * g
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)

        theta = theta - self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)
        self.theta = theta
        return self.theta
