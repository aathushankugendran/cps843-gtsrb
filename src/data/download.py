"""Acquire GTSRB.

Three paths, tried in this order by `--source auto`:

  local        A directory you already have (``--root``). Fastest, zero risk.
  torchvision  ``torchvision.datasets.GTSRB(download=True)`` -- maintained URLs,
               and the archive it fetches includes the per-class annotation CSVs
               that carry the ROI boxes.
  kaggle       ``kaggle datasets download -d meowmeowmeowmeowmeow/gtsrb-german-
               traffic-sign`` (needs ~/.kaggle/kaggle.json).

Whatever the source, the result is handed to `index.build_index`, which
discovers the layout rather than assuming it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from ..common import DATA_RAW, LOG


def _has_gtsrb(root: Path) -> bool:
    if not root.exists():
        return False
    import re

    pat = re.compile(r"^\d{5}$")
    for d in root.rglob("*"):
        if d.is_dir() and pat.match(d.name):
            if any(p.suffix.lower() in (".ppm", ".png") for p in d.iterdir() if p.is_file()):
                return True
    return False


def via_torchvision(root: Path) -> Path:
    LOG.info("downloading GTSRB via torchvision into %s", root)
    try:
        from torchvision.datasets import GTSRB
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("torchvision is not installed; pip install -r requirements.txt") from e
    root.mkdir(parents=True, exist_ok=True)
    GTSRB(root=str(root), split="train", download=True)
    GTSRB(root=str(root), split="test", download=True)
    LOG.info("torchvision download complete")
    return root


def via_kaggle(root: Path) -> Path:
    LOG.info("downloading GTSRB via the Kaggle CLI into %s", root)
    root.mkdir(parents=True, exist_ok=True)
    slug = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", str(root), "--force"]
    subprocess.run(cmd, check=True)
    for z in root.glob("*.zip"):
        LOG.info("extracting %s", z.name)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
    return root


def acquire(root: Path | None = None, source: str = "auto") -> Path:
    root = Path(root) if root else DATA_RAW
    if source in ("auto", "local") and _has_gtsrb(root):
        LOG.info("found an existing GTSRB tree under %s -- skipping download", root)
        return root
    if source == "local":
        raise FileNotFoundError(
            f"--source local was requested but no GTSRB tree was found under {root}"
        )

    errors: list[str] = []
    order = ["torchvision", "kaggle"] if source == "auto" else [source]
    for s in order:
        try:
            if s == "torchvision":
                via_torchvision(root)
            elif s == "kaggle":
                via_kaggle(root)
            else:
                raise ValueError(f"unknown source: {s}")
            if _has_gtsrb(root):
                return root
            errors.append(f"{s}: completed but produced no five-digit class folders")
        except Exception as e:
            LOG.warning("source %s failed: %s", s, e)
            errors.append(f"{s}: {e}")

    raise RuntimeError(
        "could not acquire GTSRB automatically.\n  "
        + "\n  ".join(errors)
        + "\n\nManual fallback:\n"
          "  1. Download GTSRB_Final_Training_Images.zip, GTSRB_Final_Test_Images.zip\n"
          "     and GTSRB_Final_Test_GT.zip (or the Kaggle mirror above).\n"
          f"  2. Extract everything anywhere under {root}\n"
          "  3. Re-run with --source local\n"
          "The layout does not matter: discover_layout() walks the tree."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DATA_RAW), help="where the dataset lives / should go")
    ap.add_argument("--source", default="auto", choices=["auto", "local", "torchvision", "kaggle"])
    a = ap.parse_args(argv)
    root = acquire(Path(a.root), a.source)
    print(f"GTSRB available at: {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
