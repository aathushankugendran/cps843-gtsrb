"""Generate a synthetic, GTSRB-SHAPED dataset to validate the pipeline offline.

This is not GTSRB and makes no claim to be. Its only job is to exercise every
structural assumption the real run depends on, so that structural bugs surface
here instead of at hour 7 of a one-day build:

  * five-digit class folders holding .ppm images
  * <track>_<frame>.ppm filenames, so the track-aware splitter has real groups
  * SEMICOLON-delimited GT-*.csv annotation files with ROI boxes
  * a separate test directory plus a GT-final_test.csv carrying ClassId
  * wildly varying image sizes, including many below the 32px model input

Classes are made genuinely learnable (distinct shape, colour and glyph count)
so the training loop can be checked for "does the loss actually go down".
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

NUM_CLASSES = 43
# Shape and base colour vary by sub-family, as real sign families do.
FAMILY_OF = {}
for ids, fam in [
    (range(0, 9), 0), ([6, 32, 41, 42], 1), ([9, 10, 15, 16, 17], 2),
    ([11, 12, 13, 14], 3), (range(18, 32), 4), (range(33, 41), 5),
]:
    for c in ids:
        FAMILY_OF.setdefault(c, fam)
for c in range(NUM_CLASSES):
    FAMILY_OF.setdefault(c, 4)

BASE_COLORS = [
    (220, 40, 40), (240, 240, 240), (210, 60, 60),
    (250, 210, 60), (240, 240, 240), (40, 70, 200),
]


def draw_sign(cls: int, size: int, rng: np.random.Generator) -> np.ndarray:
    fam = FAMILY_OF[cls]
    img = np.full((size, size, 3), 30 + rng.integers(0, 40), dtype=np.uint8)
    col = tuple(int(c) for c in BASE_COLORS[fam])
    c = size // 2
    r = int(size * 0.42)

    if fam in (0, 2):                       # circular
        cv2.circle(img, (c, c), r, col, -1)
        cv2.circle(img, (c, c), int(r * 0.78), (250, 250, 250), -1)
    elif fam == 4:                          # triangular
        pts = np.array([[c, c - r], [c - r, c + r], [c + r, c + r]], np.int32)
        cv2.fillPoly(img, [pts], col)
        cv2.fillPoly(img, [(pts * 0.8 + np.array([c, c]) * 0.2).astype(np.int32)], (250, 250, 250))
    elif fam == 3:                          # diamond
        pts = np.array([[c, c - r], [c + r, c], [c, c + r], [c - r, c]], np.int32)
        cv2.fillPoly(img, [pts], col)
    elif fam == 5:                          # blue circular
        cv2.circle(img, (c, c), r, col, -1)
    else:                                   # derestriction: white + slash
        cv2.circle(img, (c, c), r, (245, 245, 245), -1)
        cv2.line(img, (c - r // 2, c + r // 2), (c + r // 2, c - r // 2), (40, 40, 40),
                 max(1, size // 24))

    # Encode the class id as a glyph pattern so classes are separable.
    n = cls % 7 + 1
    for k in range(n):
        ang = 2 * np.pi * k / n
        px = int(c + 0.22 * size * np.cos(ang))
        py = int(c + 0.22 * size * np.sin(ang))
        cv2.circle(img, (px, py), max(1, size // 16), (20, 20, 20), -1)
    if cls >= 21:
        cv2.rectangle(img, (c - r // 3, c - r // 3), (c + r // 3, c + r // 3), (20, 20, 20),
                      max(1, size // 28))
    return img


def jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    ang = rng.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(0.92, 1.08))
    M[:, 2] += rng.uniform(-w * 0.04, w * 0.04)
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = np.clip(out.astype(np.int16) + rng.integers(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def build(root: Path, tracks_per_class: int, frames_per_track: int,
          test_per_class: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    if root.exists():
        shutil.rmtree(root)
    train_dir = root / "Final_Training" / "Images"
    test_dir = root / "Final_Test" / "Images"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    for cls in range(NUM_CLASSES):
        cdir = train_dir / f"{cls:05d}"
        cdir.mkdir()
        rows = []
        for t in range(tracks_per_class):
            # One physical sign per track: identical canonical rendering, then
            # per-frame jitter. This is exactly the near-duplicate structure the
            # track-aware splitter exists to respect.
            size = int(rng.integers(15, 251))
            canonical = draw_sign(cls, size, rng)
            for f in range(frames_per_track):
                img = jitter(canonical, rng)
                fn = f"{t:05d}_{f:05d}.ppm"
                cv2.imwrite(str(cdir / fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                m = max(1, size // 12)
                rows.append([fn, size, size, m, m, size - m, size - m, cls])
        with (cdir / f"GT-{cls:05d}.csv").open("w", newline="") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["Filename", "Width", "Height", "Roi.X1", "Roi.Y1",
                        "Roi.X2", "Roi.Y2", "ClassId"])
            w.writerows(rows)

    test_rows = []
    i = 0
    for cls in range(NUM_CLASSES):
        for _ in range(test_per_class):
            size = int(rng.integers(15, 251))
            img = jitter(draw_sign(cls, size, rng), rng)
            fn = f"{i:05d}.ppm"
            cv2.imwrite(str(test_dir / fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            m = max(1, size // 12)
            test_rows.append([fn, size, size, m, m, size - m, size - m, cls])
            i += 1
    with (root / "Final_Test" / "GT-final_test.csv").open("w", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["Filename", "Width", "Height", "Roi.X1", "Roi.Y1",
                    "Roi.X2", "Roi.Y2", "ClassId"])
        w.writerows(test_rows)

    n_train = NUM_CLASSES * tracks_per_class * frames_per_track
    print(f"fixture written to {root}")
    print(f"  train: {n_train} images, {NUM_CLASSES * tracks_per_class} tracks")
    print(f"  test : {len(test_rows)} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="tests/fixture")
    ap.add_argument("--tracks-per-class", type=int, default=6)
    ap.add_argument("--frames-per-track", type=int, default=5)
    ap.add_argument("--test-per-class", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    build(Path(a.root), a.tracks_per_class, a.frames_per_track, a.test_per_class, a.seed)
