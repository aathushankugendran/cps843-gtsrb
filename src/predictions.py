"""One convention for storing model outputs, shared by both tracks.

Every model writes predictions to results/predictions/<run>__<split>.npz.
evaluate.py reads only these files, so no model can score itself with its own
metric code -- which is what makes the shared evaluation protocol real rather
than aspirational.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import LOG, RESULTS

PRED_DIR = RESULTS / "predictions"
PRED_DIR.mkdir(parents=True, exist_ok=True)


def pred_path(run: str, split: str) -> Path:
    return PRED_DIR / f"{run}__{split}.npz"


def save_predictions(
    run: str,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    meta: dict | None = None,
) -> Path:
    p = pred_path(run, split)
    payload = {
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_pred": np.asarray(y_pred, dtype=np.int64),
    }
    if y_prob is not None:
        payload["y_prob"] = np.asarray(y_prob, dtype=np.float32)
    if meta:
        import json

        payload["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(p, **payload)
    if split == "test":
        # Do not echo test accuracy at training time; score it with src.evaluate,
        # which records the evaluation in the test ledger.
        LOG.info("saved predictions %s (%s): n=%d", run, split, len(y_true))
    else:
        acc = float((payload["y_true"] == payload["y_pred"]).mean())
        LOG.info("saved predictions %s (%s): n=%d acc=%.4f", run, split, len(y_true), acc)
    return p


def load_predictions(run: str, split: str) -> dict:
    p = pred_path(run, split)
    if not p.exists():
        raise FileNotFoundError(f"no predictions for run={run} split={split} ({p})")
    z = np.load(p, allow_pickle=False)
    out = {"y_true": z["y_true"], "y_pred": z["y_pred"]}
    if "y_prob" in z:
        out["y_prob"] = z["y_prob"]
    if "meta_json" in z:
        import json

        out["meta"] = json.loads(str(z["meta_json"]))
    return out


def available_runs(split: str = "test") -> list[str]:
    suffix = f"__{split}.npz"
    return sorted(p.name[: -len(suffix)] for p in PRED_DIR.glob(f"*{suffix}"))
