"""Ablations, each tied to a research question. One factor changes per row.

  resolution        24 / 32 / 48 px -- tests the observation that much of GTSRB
                    is natively sub-32px, so a 32px input upsamples most of it
  clahe             is the shared preprocessing doing work, or only adding latency?
  augmentation      how much of the Track A/B gap is representation vs regularisation
  split_mode        track-aware vs random splitting -- quantifies the near-duplicate
                    leakage the protocol avoids, which is usually the single most
                    memorable number in the report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import DATA_RAW, LOG, RESULTS, Config, save_json
from .data.preprocess import build_cache, cache_path
from .data.splits import make_split, split_file
from .train_deep import run as train_deep


def ensure_inputs(cfg: Config, root: Path) -> None:
    if not cache_path(cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid).exists():
        build_cache(root, cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
    if not split_file(cfg.split_mode, cfg.val_fraction, cfg.seed).exists():
        make_split(cfg.image_size, cfg.clahe, cfg.split_mode, cfg.val_fraction, cfg.seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="reference deep config")
    ap.add_argument("--root", default=str(DATA_RAW))
    ap.add_argument("--resolutions", type=int, nargs="*", default=[24, 32, 48])
    ap.add_argument("--epochs", type=int, default=None, help="override epochs for every ablation")
    ap.add_argument("--only", nargs="*", default=None,
                    choices=["resolution", "clahe", "augment", "split"],
                    help="restrict to a subset (useful when time-boxed)")
    a = ap.parse_args(argv)

    base = Config.load(a.config)
    if a.epochs:
        base.epochs = a.epochs
    root = Path(a.root)
    wanted = set(a.only) if a.only else {"resolution", "clahe", "augment", "split"}
    out: dict = {"reference_config": base.to_dict(), "resolution": []}

    if "resolution" in wanted:
        for size in a.resolutions:
            cfg = Config(**base.to_dict())
            cfg.image_size = size
            cfg.name = f"{base.name}_res{size}"
            ensure_inputs(cfg, root)
            r = train_deep(cfg, final=False)
            out["resolution"].append({
                "image_size": size, "run": cfg.name,
                "val_accuracy": r["val_accuracy"], "val_macro_f1": r["val_macro_f1"],
            })
            LOG.info("ablation resolution %dpx -> val acc %.4f", size, r["val_accuracy"])

    singles = {}
    if "clahe" in wanted:
        singles["no_clahe"] = {"clahe": False}
    if "augment" in wanted:
        singles["no_augmentation"] = {"augment": False}
        singles["no_class_weighting"] = {"class_weighted_loss": False}
    if "split" in wanted:
        singles["random_split_LEAKY"] = {"split_mode": "random"}

    for label, overrides in singles.items():
        cfg = Config(**{**base.to_dict(), **overrides})
        cfg.name = f"{base.name}_{label}"
        ensure_inputs(cfg, root)
        r = train_deep(cfg, final=False)
        out[label] = {
            "run": cfg.name, "overrides": overrides,
            "val_accuracy": r["val_accuracy"], "val_macro_f1": r["val_macro_f1"],
        }
        LOG.info("ablation %s -> val acc %.4f", label, r["val_accuracy"])

    if "random_split_LEAKY" in out and out["resolution"]:
        ref = next((r for r in out["resolution"] if r["image_size"] == base.image_size), None)
        if ref:
            delta = out["random_split_LEAKY"]["val_accuracy"] - ref["val_accuracy"]
            out["leakage_inflation"] = {
                "track_aware_val_accuracy": ref["val_accuracy"],
                "random_split_val_accuracy": out["random_split_LEAKY"]["val_accuracy"],
                "inflation": round(delta, 6),
                "note": "Validation accuracy a random split would have reported, minus the "
                        "honest track-aware number. Positive values are leakage, not learning.",
            }
            LOG.info("random splitting inflates validation accuracy by %+.4f", delta)

    save_json(out, RESULTS / "ablations.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
