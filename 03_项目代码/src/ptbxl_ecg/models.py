"""One-dimensional ECG neural networks."""

from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=5,
                stride=stride,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size=5,
                padding=2,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )
        self.activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(inputs) + self.shortcut(inputs))


class ECGResNet1D(nn.Module):
    """Compact residual CNN for 12-lead, 10-second ECG signals."""

    def __init__(
        self,
        num_classes: int = 5,
        in_channels: int = 12,
        width: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        block_channels = (width, width * 2, width * 4, width * 4)
        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                block_channels[0],
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm1d(block_channels[0]),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.encoder = nn.Sequential(
            ResidualBlock(block_channels[0], block_channels[0]),
            ResidualBlock(block_channels[0], block_channels[1], stride=2),
            ResidualBlock(block_channels[1], block_channels[2], stride=2),
            ResidualBlock(block_channels[2], block_channels[3], stride=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(block_channels[3], 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.encoder(self.stem(inputs))
        return self.head(self.pool(features))


def build_model(
    name: str = "resnet1d",
    num_classes: int = 5,
    width: int = 32,
    dropout: float = 0.25,
) -> nn.Module:
    if name != "resnet1d":
        raise ValueError(f"Unsupported model: {name}")
    return ECGResNet1D(
        num_classes=num_classes,
        width=width,
        dropout=dropout,
    )

