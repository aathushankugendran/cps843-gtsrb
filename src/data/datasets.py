"""Torch datasets over the shared preprocessing cache.

The cache holds uint8 RGB already cropped, resized and CLAHE-normalised, so the
only things left here are augmentation and standardisation -- and the
standardisation statistics come from the TRAINING SPLIT ONLY.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..common import LOG

try:  # torchvision >= 0.16
    from torchvision.transforms import v2 as T

    _V2 = True
except ImportError:  # pragma: no cover
    from torchvision import transforms as T

    _V2 = False


def channel_stats(X: np.ndarray, idx: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Per-channel mean/std in [0,1], computed on the training split only."""
    # float64 accumulation in chunks. A single float32 .mean() over ~100M pixels
    # silently stalls once the running sum reaches 2**24 and returns a wrong mean
    # (it reported 0.1307 for every channel at 64px), so never sum in float32 here.
    idx = np.asarray(idx)
    n = 0
    s = np.zeros(3, dtype=np.float64)
    s2 = np.zeros(3, dtype=np.float64)
    for i in range(0, len(idx), 2048):
        b = X[idx[i:i + 2048]].astype(np.float64) / 255.0
        s += b.sum(axis=(0, 1, 2))
        s2 += (b * b).sum(axis=(0, 1, 2))
        n += b.shape[0] * b.shape[1] * b.shape[2]
    m = s / n
    sd = np.sqrt(np.maximum(s2 / n - m * m, 1e-12))
    mean = tuple(float(v) for v in m)
    std = tuple(float(max(v, 1e-6)) for v in sd)
    LOG.info("train-split channel mean=%s std=%s", [round(m, 4) for m in mean], [round(s, 4) for s in std])
    return mean, std


def build_augmentation(
    degrees: float = 10.0,
    translate: float = 0.1,
    scale: float = 0.1,
    brightness: float = 0.3,
    contrast: float = 0.3,
):
    """Geometric + photometric jitter. NO horizontal flips: mirroring changes
    sign semantics (turn-left becomes turn-right), so a flip would relabel the
    image."""
    ops = [
        T.RandomAffine(
            degrees=degrees,
            translate=(translate, translate),
            scale=(1.0 - scale, 1.0 + scale),
            interpolation=T.InterpolationMode.BILINEAR,
        ),
        T.ColorJitter(brightness=brightness, contrast=contrast, saturation=0.2, hue=0.02),
    ]
    return T.Compose(ops)


class GTSRBTensorDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        indices: np.ndarray,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        augment=None,
        out_size: int | None = None,
    ):
        self.X = X
        self.y = y
        self.indices = np.asarray(indices)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.augment = augment
        self.out_size = out_size

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = self.indices[i]
        img = torch.from_numpy(np.ascontiguousarray(self.X[j])).permute(2, 0, 1)  # uint8 CHW
        if self.augment is not None:
            img = self.augment(img)
        img = img.float().div_(255.0)
        if self.out_size is not None and img.shape[-1] != self.out_size:
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0), size=(self.out_size, self.out_size),
                mode="bilinear", align_corners=False,
            ).squeeze(0)
        img = (img - self.mean) / self.std
        return img, int(self.y[j])


def seed_worker(worker_id: int) -> None:
    """Keep DataLoader workers deterministic across runs."""
    import random

    base = torch.initial_seed() % 2**32
    np.random.seed(base)
    random.seed(base)
