"""Dataset layout discovery and manifest construction.

The official GTSRB archives have been repackaged by several mirrors, so instead
of hardcoding one directory tree we *discover* it: find any folder whose name is
five digits and which contains .ppm/.png images, treat that as a training class
folder, and find the test ground-truth CSV by looking for a semicolon-delimited
file that has a ClassId column.

Two details here cause most GTSRB bugs and are handled explicitly:
  1. The annotation CSVs are semicolon-delimited, not comma-delimited.
  2. Training filenames are <track>_<frame>.ppm. All 30 frames of one track show
     the SAME physical sign, so splitting on images instead of tracks leaks
     near-duplicates into validation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..common import LOG

IMAGE_EXTS = (".ppm", ".png", ".jpg", ".jpeg", ".bmp")
CLASS_DIR_RE = re.compile(r"^\d{5}$")
ANNOT_COLS = ["Filename", "Width", "Height", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2", "ClassId"]


@dataclass
class Layout:
    train_class_dirs: dict[int, Path]
    test_image_dir: Path | None
    test_gt_csv: Path | None

    def describe(self) -> str:
        return (
            f"train class dirs: {len(self.train_class_dirs)}\n"
            f"test image dir  : {self.test_image_dir}\n"
            f"test gt csv     : {self.test_gt_csv}"
        )


def _images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def read_annotations(csv_path: Path) -> pd.DataFrame:
    """Read a GTSRB annotation CSV. Semicolon-delimited -- the classic gotcha."""
    df = pd.read_csv(csv_path, sep=";")
    if df.shape[1] == 1:
        # Fell back to a single mangled column => wrong delimiter for this mirror.
        df = pd.read_csv(csv_path, sep=",")
    df.columns = [c.strip() for c in df.columns]
    return df


def discover_layout(root: Path) -> Layout:
    """Walk `root` and locate training class folders plus the test set."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"dataset root does not exist: {root}")

    class_dirs: dict[int, Path] = {}
    candidate_test_dirs: list[tuple[int, Path]] = []
    csvs: list[Path] = []

    for d in sorted(p for p in root.rglob("*") if p.is_dir()):
        name = d.name
        imgs = None
        if CLASS_DIR_RE.match(name):
            imgs = _images_in(d)
            if imgs:
                cid = int(name)
                # Prefer the folder with more images if a mirror duplicates the tree.
                if cid not in class_dirs or len(imgs) > len(_images_in(class_dirs[cid])):
                    class_dirs[cid] = d
                continue
        if imgs is None:
            imgs = _images_in(d)
        if len(imgs) >= 50:  # plausible flat test-image directory
            candidate_test_dirs.append((len(imgs), d))

    csvs = sorted(root.rglob("*.csv"))

    # The test ground truth is the CSV with a ClassId column that is NOT inside a
    # training class folder (those are per-class annotation files).
    test_gt = None
    best_rows = -1
    for c in csvs:
        if CLASS_DIR_RE.match(c.parent.name):
            continue
        try:
            df = read_annotations(c)
        except Exception:
            continue
        if "ClassId" in df.columns and "Filename" in df.columns and len(df) > best_rows:
            test_gt, best_rows = c, len(df)

    test_dir = None
    if candidate_test_dirs:
        candidate_test_dirs.sort(key=lambda t: t[0], reverse=True)
        # Exclude dirs that are training class folders.
        for _, d in candidate_test_dirs:
            if not CLASS_DIR_RE.match(d.name):
                test_dir = d
                break
    if test_dir is None and test_gt is not None:
        # Images may sit beside the CSV.
        for cand in (test_gt.parent, test_gt.parent / "Images"):
            if cand.is_dir() and _images_in(cand):
                test_dir = cand
                break

    layout = Layout(train_class_dirs=class_dirs, test_image_dir=test_dir, test_gt_csv=test_gt)
    LOG.info("discovered layout under %s\n%s", root, layout.describe())
    return layout


def build_index(root: Path) -> pd.DataFrame:
    """Return one row per image: path, class_id, track_id, group, ROI, split.

    `group` is the unit the train/val split must respect.
    """
    layout = discover_layout(root)
    if not layout.train_class_dirs:
        raise RuntimeError(
            f"no GTSRB training class folders (five-digit names) found under {root}.\n"
            "Expected something like .../Final_Training/Images/00000/*.ppm\n"
            "Run `python -m src.data.download --help` for acquisition options."
        )

    rows: list[dict] = []

    for cid, cdir in sorted(layout.train_class_dirs.items()):
        annot = None
        for c in cdir.glob("*.csv"):
            try:
                annot = read_annotations(c).set_index("Filename")
                break
            except Exception:
                continue
        for img in _images_in(cdir):
            stem = img.stem
            track = stem.split("_")[0] if "_" in stem else stem
            r = {
                "path": str(img),
                "class_id": cid,
                "track_id": track,
                "group": f"{cid:05d}_{track}",
                "split": "train",
                "roi_x1": -1, "roi_y1": -1, "roi_x2": -1, "roi_y2": -1,
            }
            if annot is not None and img.name in annot.index:
                a = annot.loc[img.name]
                if hasattr(a, "iloc") and getattr(a, "ndim", 1) > 1:
                    a = a.iloc[0]
                try:
                    r.update(
                        roi_x1=int(a["Roi.X1"]), roi_y1=int(a["Roi.Y1"]),
                        roi_x2=int(a["Roi.X2"]), roi_y2=int(a["Roi.Y2"]),
                    )
                except Exception:
                    pass
            rows.append(r)

    if layout.test_gt_csv is not None and layout.test_image_dir is not None:
        gt = read_annotations(layout.test_gt_csv)
        by_name = {p.name: p for p in _images_in(layout.test_image_dir)}
        missing = 0
        for _, a in gt.iterrows():
            fn = str(a["Filename"]).strip()
            p = by_name.get(fn)
            if p is None:
                missing += 1
                continue
            r = {
                "path": str(p),
                "class_id": int(a["ClassId"]),
                "track_id": Path(fn).stem,
                "group": f"test_{Path(fn).stem}",
                "split": "test",
                "roi_x1": -1, "roi_y1": -1, "roi_x2": -1, "roi_y2": -1,
            }
            try:
                r.update(
                    roi_x1=int(a["Roi.X1"]), roi_y1=int(a["Roi.Y1"]),
                    roi_x2=int(a["Roi.X2"]), roi_y2=int(a["Roi.Y2"]),
                )
            except Exception:
                pass
            rows.append(r)
        if missing:
            LOG.warning("%d test rows in the ground-truth CSV had no matching image file", missing)
    else:
        LOG.warning("no test set discovered -- test evaluation will be unavailable")

    df = pd.DataFrame(rows)
    LOG.info(
        "index built: %d train / %d test images, %d classes, %d train tracks",
        (df.split == "train").sum(), (df.split == "test").sum(),
        df.class_id.nunique(), df[df.split == "train"].group.nunique(),
    )
    return df
