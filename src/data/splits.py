"""Train/validation split -- computed ONCE, written to disk, read by everything.

GTSRB training images come in tracks of ~30 frames of the same physical sign
(filenames <track>_<frame>.ppm). Splitting on images puts near-duplicate frames
on both sides of the boundary; validation accuracy then reads ~1-2 points high
and the test gap looks like overfitting when it is actually leakage.

`split_mode="random"` deliberately reproduces that mistake so the report can
quantify it -- one of the more interesting numbers in the study.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from ..common import LOG, SPLITS, save_json
from .preprocess import load_cache


def split_file(mode: str, val_fraction: float, seed: int) -> Path:
    return SPLITS / f"{mode}_val{val_fraction:g}_seed{seed}.json"


def make_split(
    image_size: int = 32,
    clahe: bool = True,
    mode: str = "track",
    val_fraction: float = 0.2,
    seed: int = 1337,
    force: bool = False,
) -> dict:
    out = split_file(mode, val_fraction, seed)
    if out.exists() and not force:
        LOG.info("split already present: %s", out.name)
        import json

        return json.loads(out.read_text())

    cache = load_cache(image_size, clahe)
    idx = cache.train_indices()
    y = cache.y[idx]
    groups = cache.group[idx]

    if mode == "track":
        # Stratification and grouping cannot both be exact; GroupShuffleSplit
        # keeps tracks intact, and per-class counts stay close because every
        # class has many tracks.
        gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_rel, va_rel = next(gss.split(idx, y, groups))
    elif mode == "random":
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_rel, va_rel = next(sss.split(idx, y))
    else:
        raise ValueError(f"unknown split mode: {mode}")

    train_idx = idx[tr_rel]
    val_idx = idx[va_rel]

    tg, vg = set(cache.group[train_idx]), set(cache.group[val_idx])
    shared = tg & vg
    if mode == "track":
        assert not shared, f"track-aware split leaked {len(shared)} tracks"

    rec = {
        "mode": mode,
        "val_fraction": val_fraction,
        "seed": seed,
        "image_size": image_size,
        "clahe": clahe,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_train_groups": int(len(tg)),
        "n_val_groups": int(len(vg)),
        "n_shared_groups": int(len(shared)),
        "classes_in_val": int(len(np.unique(cache.y[val_idx]))),
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
    }
    save_json(rec, out)
    LOG.info(
        "%s split: %d train / %d val images, %d/%d groups, %d shared groups",
        mode, rec["n_train"], rec["n_val"], rec["n_train_groups"], rec["n_val_groups"],
        rec["n_shared_groups"],
    )
    return rec


def load_split(mode: str, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    p = split_file(mode, val_fraction, seed)
    if not p.exists():
        raise FileNotFoundError(f"split {p.name} not built. Run: python -m src.data.splits")
    import json

    rec = json.loads(p.read_text())
    return np.asarray(rec["train_idx"]), np.asarray(rec["val_idx"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--no-clahe", action="store_true")
    ap.add_argument("--mode", default="track", choices=["track", "random"])
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    make_split(a.image_size, not a.no_clahe, a.mode, a.val_fraction, a.seed, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
