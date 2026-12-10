"""Integrity checks that must pass before anything is trained.

A silent data bug corrupts every downstream number, so these are assertions,
not warnings. Run as:  python -m src.data.verify
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


from ..classes import NUM_CLASSES
from ..common import DATA_RAW, RESULTS, save_json
from .index import build_index

OFFICIAL_TRAIN = 39209
OFFICIAL_TEST = 12630


def verify(root: Path, strict_counts: bool = True) -> dict:
    df = build_index(root)
    tr = df[df.split == "train"]
    te = df[df.split == "test"]

    report: dict = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_classes_train": int(tr.class_id.nunique()),
        "n_classes_test": int(te.class_id.nunique()) if len(te) else 0,
        "n_train_tracks": int(tr.group.nunique()),
        "official_train": OFFICIAL_TRAIN,
        "official_test": OFFICIAL_TEST,
        "strict_counts": strict_counts,
        "problems": [],
    }

    def fail(msg: str) -> None:
        report["problems"].append(msg)

    # --- class space -------------------------------------------------------
    if report["n_classes_train"] != NUM_CLASSES:
        fail(f"expected {NUM_CLASSES} training classes, found {report['n_classes_train']}")
    missing = sorted(set(range(NUM_CLASSES)) - set(tr.class_id.unique()))
    if missing:
        fail(f"training classes absent from the index: {missing}")
    if len(te):
        bad = sorted(set(te.class_id.unique()) - set(range(NUM_CLASSES)))
        if bad:
            fail(f"test labels outside [0,42]: {bad}")
        # Label-space agreement is the bug that silently caps accuracy.
        if set(te.class_id.unique()) - set(tr.class_id.unique()):
            fail("test set contains class ids never seen in training")

    # --- counts ------------------------------------------------------------
    if strict_counts:
        if report["n_train"] != OFFICIAL_TRAIN:
            fail(f"train count {report['n_train']} != official {OFFICIAL_TRAIN}")
        if report["n_test"] != OFFICIAL_TEST:
            fail(f"test count {report['n_test']} != official {OFFICIAL_TEST}")

    # --- duplicates / leakage ---------------------------------------------
    if tr.path.duplicated().any():
        fail("duplicate training paths in the index")
    if len(te):
        overlap = set(tr.path) & set(te.path)
        if overlap:
            fail(f"{len(overlap)} files appear in BOTH train and test")

    # --- imbalance ---------------------------------------------------------
    counts = tr.class_id.value_counts()
    report["class_count_min"] = int(counts.min())
    report["class_count_max"] = int(counts.max())
    report["imbalance_ratio"] = round(float(counts.max() / max(counts.min(), 1)), 2)
    report["per_class_counts"] = {int(k): int(v) for k, v in sorted(counts.items())}

    # --- ROI availability --------------------------------------------------
    report["train_roi_coverage"] = round(float((tr.roi_x2 > 0).mean()), 4)
    report["test_roi_coverage"] = round(float((te.roi_x2 > 0).mean()), 4) if len(te) else 0.0
    if report["train_roi_coverage"] < 0.5:
        fail("fewer than half the training images have ROI annotations; "
             "the per-class GT-*.csv files are probably missing from this mirror")

    report["ok"] = not report["problems"]
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DATA_RAW))
    ap.add_argument("--allow-count-mismatch", action="store_true",
                    help="skip the official 39209/12630 assertions (use for fixtures)")
    a = ap.parse_args(argv)

    rep = verify(Path(a.root), strict_counts=not a.allow_count_mismatch)
    save_json(rep, RESULTS / "data_verification.json")

    print("\n=== GTSRB integrity report ===")
    for k in ("n_train", "n_test", "n_classes_train", "n_train_tracks",
              "imbalance_ratio", "train_roi_coverage", "test_roi_coverage"):
        print(f"  {k:22s} {rep[k]}")
    if rep["problems"]:
        print("\nPROBLEMS:")
        for p in rep["problems"]:
            print(f"  - {p}")
        print("\nFAILED")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
