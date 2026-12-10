"""HOG descriptors (Track A), plus an optional colour histogram.

At 32x32 with 8x8 cells, 2x2 blocks and 9 orientations the descriptor is
    3 blocks x 3 blocks x 2 x 2 cells x 9 orientations = 324 dimensions.

`hog_grid_shape` returns that un-flattened shape, which explain.py uses to map
linear-SVM weights back onto the spatial cell grid -- Track A's answer to
Grad-CAM.
"""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog
from tqdm import tqdm


def hog_grid_shape(
    image_size: int, pixels_per_cell: int, cells_per_block: int, orientations: int
) -> tuple[int, int, int, int, int]:
    cells = image_size // pixels_per_cell
    blocks = cells - cells_per_block + 1
    return (blocks, blocks, cells_per_block, cells_per_block, orientations)


def hog_dim(image_size: int, pixels_per_cell: int, cells_per_block: int, orientations: int) -> int:
    return int(np.prod(hog_grid_shape(image_size, pixels_per_cell, cells_per_block, orientations)))


def hog_one(
    rgb: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: int = 8,
    cells_per_block: int = 2,
    block_norm: str = "L2-Hys",
) -> np.ndarray:
    gray = rgb2gray(rgb)
    return hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        cells_per_block=(cells_per_block, cells_per_block),
        block_norm=block_norm,
        feature_vector=True,
    ).astype(np.float32)


def color_hist_one(rgb: np.ndarray, hue_bins: int = 32, sat_bins: int = 16) -> np.ndarray:
    """Normalised hue + saturation histogram.

    HOG discards colour entirely, yet GTSRB signs are colour-coded (red
    prohibitory, blue mandatory, yellow/white derestriction). Appending this is
    the fairest version of the hand-crafted track.
    """
    import cv2

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0], None, [hue_bins], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [sat_bins], [0, 256]).ravel()
    v = np.concatenate([h, s])
    n = v.sum()
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


def extract(
    X: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: int = 8,
    cells_per_block: int = 2,
    block_norm: str = "L2-Hys",
    color_hist: bool = False,
    desc: str = "hog",
    progress: bool = True,
) -> np.ndarray:
    """Extract features for a stack of uint8 RGB images -> (N, D) float32."""
    it = tqdm(X, desc=desc, unit="img") if progress else X
    feats = []
    for img in it:
        f = hog_one(img, orientations, pixels_per_cell, cells_per_block, block_norm)
        if color_hist:
            f = np.concatenate([f, color_hist_one(img)])
        feats.append(f)
    return np.stack(feats).astype(np.float32)


def feature_pipeline_one(
    rgb: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: int = 8,
    cells_per_block: int = 2,
    block_norm: str = "L2-Hys",
    color_hist: bool = False,
) -> np.ndarray:
    """Single-image path used by the latency benchmark."""
    f = hog_one(rgb, orientations, pixels_per_cell, cells_per_block, block_norm)
    if color_hist:
        f = np.concatenate([f, color_hist_one(rgb)])
    return f.reshape(1, -1)
