"""Shared preprocessing: ROI crop -> resize -> CLAHE -> uint8 RGB cache.

BOTH tracks import this module. Neither track is allowed its own copy, because
the central claim of the project -- that any accuracy difference is attributable
to the representation rather than the pipeline -- is only true if the pixels
entering HOG and the pixels entering the CNN are bit-identical.

The cache stores uint8 RGB. Per-channel standardisation happens downstream using
TRAINING-SPLIT statistics only, so it is never baked into the cache.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ..common import CACHE, DATA_RAW, LOG, save_json
from .index import build_index

cv2.setNumThreads(0)  # keep preprocessing single-threaded and deterministic


def cache_path(image_size: int, clahe: bool, clip: float = 2.0, grid: int = 8) -> Path:
    tag = f"clahe{clip:g}x{grid}" if clahe else "noclahe"
    return CACHE / f"gtsrb_{image_size}_{tag}.npz"


def apply_clahe(rgb: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """CLAHE on the luminance channel only, so hue is preserved.

    Sign colour is genuinely discriminative in GTSRB, so equalising the RGB
    channels independently (a common shortcut) would destroy information.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)


def load_and_prepare(
    path: str,
    roi: tuple[int, int, int, int] | None,
    image_size: int,
    clahe: bool,
    clip: float = 2.0,
    grid: int = 8,
) -> np.ndarray:
    """One image, start to finish. Used by preprocessing AND by latency.py, so
    the benchmarked classical pipeline is the real one."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if roi is not None and roi[2] > roi[0] and roi[3] > roi[1]:
        x1, y1, x2, y2 = roi
        h, w = rgb.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            rgb = rgb[y1:y2, x1:x2]

    # INTER_AREA for downscaling, INTER_CUBIC for upscaling: much of GTSRB is
    # below 32x32, so the upsampling branch is exercised constantly.
    interp = cv2.INTER_AREA if max(rgb.shape[:2]) > image_size else cv2.INTER_CUBIC
    rgb = cv2.resize(rgb, (image_size, image_size), interpolation=interp)

    if clahe:
        rgb = apply_clahe(rgb, clip, grid)
    return rgb


def build_cache(
    root: Path,
    image_size: int,
    clahe: bool,
    clip: float = 2.0,
    grid: int = 8,
    force: bool = False,
) -> Path:
    out = cache_path(image_size, clahe, clip, grid)
    if out.exists() and not force:
        LOG.info("cache already present: %s (use --force to rebuild)", out.name)
        return out

    df = build_index(root)
    n = len(df)
    X = np.zeros((n, image_size, image_size, 3), dtype=np.uint8)
    y = df.class_id.to_numpy(dtype=np.int16)
    split = df.split.to_numpy(dtype=object)
    group = df.group.to_numpy(dtype=object)
    orig_side = np.zeros(n, dtype=np.int16)
    paths = df.path.to_numpy(dtype=object)
    roi_arr = df[["roi_x1", "roi_y1", "roi_x2", "roi_y2"]].to_numpy(dtype=np.int32)

    failures: list[str] = []
    for i, r in enumerate(tqdm(df.itertuples(index=False), total=n, desc=f"preprocess@{image_size}")):
        roi = (r.roi_x1, r.roi_y1, r.roi_x2, r.roi_y2) if r.roi_x2 > 0 else None
        try:
            img = cv2.imread(r.path, cv2.IMREAD_COLOR)
            orig_side[i] = 0 if img is None else max(img.shape[:2])
            X[i] = load_and_prepare(r.path, roi, image_size, clahe, clip, grid)
        except Exception as e:
            failures.append(f"{r.path}: {e}")

    if failures:
        LOG.warning("%d images failed to preprocess; first: %s", len(failures), failures[0])

    np.savez_compressed(
        out,
        X=X, y=y,
        split=split.astype("U8"),
        group=group.astype("U32"),
        orig_side=orig_side,
        path=paths.astype("U260"),
        roi=roi_arr,
        image_size=image_size, clahe=clahe, clahe_clip=clip, clahe_grid=grid,
    )
    LOG.info("wrote %s  (%.1f MB, %d images)", out.name, out.stat().st_size / 1e6, n)

    # Resolution statistics feed the "much of GTSRB is sub-32x32" argument.
    tr = orig_side[(split == "train") & (orig_side > 0)]
    if len(tr):
        save_json(
            {
                "image_size": image_size,
                "clahe": clahe,
                "original_side_percentiles": {
                    p: int(np.percentile(tr, p)) for p in (1, 5, 25, 50, 75, 95, 99)
                },
                "fraction_below_32": round(float((tr < 32).mean()), 4),
                "fraction_below_48": round(float((tr < 48).mean()), 4),
                "min": int(tr.min()), "max": int(tr.max()),
            },
            CACHE / f"resolution_stats_{image_size}.json",
        )
    return out


class Cache:
    """Loaded cache with convenient split views."""

    def __init__(self, path: Path):
        z = np.load(path, allow_pickle=False)
        self.X = z["X"]
        self.y = z["y"].astype(np.int64)
        self.split = z["split"].astype(str)
        self.group = z["group"].astype(str)
        self.orig_side = z["orig_side"]
        self.image_paths = z["path"].astype(str) if "path" in z else None
        self.roi = z["roi"] if "roi" in z else None
        self.image_size = int(z["image_size"])
        self.clahe = bool(z["clahe"])
        self.path = path

    @property
    def train_mask(self) -> np.ndarray:
        return self.split == "train"

    @property
    def test_mask(self) -> np.ndarray:
        return self.split == "test"

    def train_indices(self) -> np.ndarray:
        return np.flatnonzero(self.train_mask)

    def test_indices(self) -> np.ndarray:
        return np.flatnonzero(self.test_mask)

    def __repr__(self) -> str:
        return (f"Cache({self.path.name}: {self.train_mask.sum()} train, "
                f"{self.test_mask.sum()} test, {self.image_size}px, clahe={self.clahe})")


def load_cache(image_size: int, clahe: bool, clip: float = 2.0, grid: int = 8) -> Cache:
    p = cache_path(image_size, clahe, clip, grid)
    if not p.exists():
        raise FileNotFoundError(
            f"cache {p.name} not built. Run:\n"
            f"  python -m src.data.preprocess --image-size {image_size}"
            f"{'' if clahe else ' --no-clahe'}"
        )
    return Cache(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DATA_RAW))
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--clahe-clip", type=float, default=2.0)
    ap.add_argument("--clahe-grid", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    build_cache(Path(a.root), a.image_size, not a.no_clahe, a.clahe_clip, a.clahe_grid, a.force)
    print(load_cache(a.image_size, not a.no_clahe, a.clahe_clip, a.clahe_grid))
    return 0


if __name__ == "__main__":
    sys.exit(main())
