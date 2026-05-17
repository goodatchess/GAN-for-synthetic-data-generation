"""
models.py — Generator and Critic for Conditional WGAN-GP on tabular data.

Key differences from vanilla GAN:
  - Critic (not Discriminator): no Sigmoid output, outputs raw score
  - No BatchNorm in Critic: breaks the Lipschitz constraint WGAN-GP needs
  - Generator keeps BatchNorm + ReLU, Tanh output
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Conditional Generator: [noise | class_onehot] → synthetic tabular row.

    Output is Tanh-activated to match numerical features scaled to [-1, 1].
    Categorical features are decoded via argmax post-generation.
    """

    def __init__(
        self,
        noise_dim: int,
        condition_dim: int,
        output_dim: int,
        hidden_dims: tuple = (256, 256),
    ):
        super().__init__()
        input_dim = noise_dim + condition_dim
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
            ]
            prev = h
        layers += [nn.Linear(prev, output_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, cond], dim=1))


class Critic(nn.Module):
    """
    Conditional Critic: [x | class_onehot] → raw scalar score (no Sigmoid).

    Rules:
      - No BatchNorm (violates Lipschitz constraint required by WGAN-GP)
      - LeakyReLU + Dropout for stable gradient flow
      - Raw linear output — higher = more real
    """

    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        hidden_dims: tuple = (256, 256),
    ):
        super().__init__()
        total_input = input_dim + condition_dim
        layers = []
        prev = total_input
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))  # raw score, no activation
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, cond], dim=1))
