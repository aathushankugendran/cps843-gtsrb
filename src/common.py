"""Shared utilities: seeding, paths, logging, config loading, device selection.

Everything in the project imports from here so that determinism and path
conventions cannot drift between the classical and deep tracks.
"""
from __future__ import annotations

import json
import logging
import os
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ---------------------------------------------------------------- paths

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
CACHE = ROOT / "cache"
SPLITS = ROOT / "splits"
# Output folders can be redirected (GTSRB_RESULTS / GTSRB_FIGURES) so a fresh training run
# gets its own results, predictions and test ledger without touching the submitted ones.
RESULTS = ROOT / os.environ.get("GTSRB_RESULTS", "results")
FIGURES = ROOT / os.environ.get("GTSRB_FIGURES", "figures")
CKPT = ROOT / "checkpoints"

for _p in (DATA_RAW, CACHE, SPLITS, RESULTS, FIGURES, CKPT):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- logging

def get_logger(name: str = "gtsrb") -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


LOG = get_logger()

# ---------------------------------------------------------------- determinism

def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed every RNG the project touches and record the choice."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            # cuDNN autotuning picks different kernels per run; disable it.
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:  # pragma: no cover - older torch
                pass
    except ImportError:
        pass


def get_device(prefer: str = "auto") -> str:
    import torch

    if prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    # Apple-silicon GPU (MacBook M-series).
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

# ---------------------------------------------------------------- config

@dataclass
class Config:
    """A flat-ish experiment config. Unknown keys are preserved in `extra`."""

    name: str = "unnamed"
    track: str = "deep"  # "classical" | "deep"
    seed: int = 1337

    # preprocessing
    image_size: int = 32
    clahe: bool = True
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    color_space: str = "rgb"  # cache is always RGB uint8; models convert

    # split
    val_fraction: float = 0.2
    split_mode: str = "track"  # "track" | "random"  (random == leakage ablation)

    # classical
    classifier: str = "linear_svm"  # linear_svm | rbf_svm | random_forest
    hog_orientations: int = 9
    hog_pixels_per_cell: int = 8
    hog_cells_per_block: int = 2
    hog_block_norm: str = "L2-Hys"
    color_hist: bool = False
    svm_c: float = 1.0
    rbf_c: float = 10.0
    rbf_gamma: str = "scale"
    rbf_subsample: int = 10000
    rf_trees: int = 300

    # deep
    arch: str = "compact_cnn"  # compact_cnn | resnet18
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    class_weighted_loss: bool = True
    augment: bool = True
    aug_degrees: float = 10.0
    aug_translate: float = 0.1
    aug_scale: float = 0.1
    aug_brightness: float = 0.3
    aug_contrast: float = 0.3
    pretrained: bool = False
    amp: bool = True
    num_workers: int = 2

    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs = {k: v for k, v in raw.items() if k in known}
        extra = {k: v for k, v in raw.items() if k not in known}
        cfg = cls(**kwargs)
        cfg.extra = extra
        return cfg

    def to_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "extra"}
        d.update(self.extra)
        return d

# ---------------------------------------------------------------- provenance

def environment_stamp() -> dict[str, Any]:
    """Record exactly what produced a result, so numbers are traceable."""
    stamp: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }
    for mod in ("numpy", "sklearn", "skimage", "cv2", "torch", "torchvision"):
        try:
            m = __import__(mod)
            stamp[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            stamp[mod] = None
    try:
        import torch

        stamp["cuda"] = torch.version.cuda
        stamp["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    try:
        stamp["git_commit"] = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        stamp["git_commit"] = None
    return stamp


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))
    LOG.info("wrote %s", path.relative_to(ROOT) if ROOT in path.parents else path)
    return path


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
