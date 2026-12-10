"""Compact CNN trained from scratch (Track B, no pre-training).

Three VGG-style blocks with batch norm, global average pooling instead of a
large flatten, and dropout. ~0.29M parameters, which reaches 98-99.5% on GTSRB
at 32x32 in a few minutes on a T4. Global pooling also makes Grad-CAM clean:
the last conv block's activations map directly onto the logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin: int, cout: int, drop: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(drop),
    )


class CompactCNN(nn.Module):
    def __init__(self, num_classes: int = 43, widths: tuple[int, ...] = (32, 64, 128),
                 drop: float = 0.2, head_drop: float = 0.3):
        super().__init__()
        blocks = []
        cin = 3
        for i, w in enumerate(widths):
            blocks.append(_block(cin, w, drop * (i + 1) / len(widths)))
            cin = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(head_drop), nn.Linear(cin, num_classes))
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)))

    @property
    def gradcam_layer(self) -> nn.Module:
        """Last conv block, for Grad-CAM hooks."""
        return self.features[-1]
