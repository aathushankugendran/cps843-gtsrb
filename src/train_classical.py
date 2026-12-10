"""Track A: HOG (+ optional colour histogram) -> linear SVM / RBF SVM / RF.

A weak baseline would make the whole comparison worthless, so this track gets
real effort: standardised features (easy to forget, costs several points),
balanced class weights, and an optional hyperparameter sweep.

RBF SVC is fitted on a stratified subsample by default. A full 31k x 324 RBF fit
is O(n^2)-ish and can take 30+ minutes -- a nasty surprise at hour 7 of a
one-day build. The subsample size is recorded in the results so the table can
state it honestly.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from .common import CACHE, CKPT, LOG, RESULTS, Config, environment_stamp, save_json, set_seed
from .data.preprocess import load_cache
from .data.splits import load_split
from .features import hog_features as HF
from .predictions import save_predictions


def feature_cache_path(cfg: Config) -> Path:
    tag = (f"hog_s{cfg.image_size}_o{cfg.hog_orientations}_p{cfg.hog_pixels_per_cell}"
           f"_b{cfg.hog_cells_per_block}_{cfg.hog_block_norm}"
           f"{'_ch' if cfg.color_hist else ''}{'' if cfg.clahe else '_noclahe'}")
    return CACHE / f"{tag}.npz"


def get_features(cfg: Config, cache, force: bool = False) -> np.ndarray:
    """Extract (and memoise) features for every image in the cache."""
    fp = feature_cache_path(cfg)
    if fp.exists() and not force:
        z = np.load(fp, allow_pickle=False)
        if len(z["F"]) == len(cache.y):
            LOG.info("reusing feature cache %s %s", fp.name, z["F"].shape)
            return z["F"]
        LOG.warning("feature cache size mismatch; re-extracting")
    t0 = time.perf_counter()
    F = HF.extract(
        cache.X,
        orientations=cfg.hog_orientations,
        pixels_per_cell=cfg.hog_pixels_per_cell,
        cells_per_block=cfg.hog_cells_per_block,
        block_norm=cfg.hog_block_norm,
        color_hist=cfg.color_hist,
        desc=f"HOG@{cfg.image_size}",
    )
    LOG.info("extracted %s features in %.1fs", F.shape, time.perf_counter() - t0)
    np.savez_compressed(fp, F=F)
    return F


def build_estimator(cfg: Config, n_train: int):
    """Return (estimator, notes). Scaling is inside the pipeline so it is fitted
    on training data only and applied identically at inference."""
    notes: dict = {}
    if cfg.classifier == "linear_svm":
        clf = LinearSVC(C=cfg.svm_c, class_weight="balanced", max_iter=5000, dual="auto")
        est = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    elif cfg.classifier == "rbf_svm":
        clf = SVC(C=cfg.rbf_c, gamma=cfg.rbf_gamma, kernel="rbf",
                  class_weight="balanced", cache_size=1000)
        est = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        notes["rbf_subsample"] = min(cfg.rbf_subsample, n_train)
    elif cfg.classifier == "random_forest":
        # Trees are scale-invariant, so no scaler; left untuned on purpose and
        # reported as a reference point against the published 96.14%.
        est = RandomForestClassifier(
            n_estimators=cfg.rf_trees, class_weight="balanced_subsample",
            n_jobs=-1, random_state=cfg.seed,
        )
    else:
        raise ValueError(f"unknown classifier: {cfg.classifier}")
    return est, notes


def subsample(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    if n >= len(y):
        return np.arange(len(y))
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    keep, _ = next(sss.split(np.zeros(len(y)), y))
    return keep


def run(cfg: Config, final: bool = False, force_features: bool = False) -> dict:
    set_seed(cfg.seed)
    cache = load_cache(cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
    train_idx, val_idx = load_split(cfg.split_mode, cfg.val_fraction, cfg.seed)
    F = get_features(cfg, cache, force_features)

    Xtr, ytr = F[train_idx], cache.y[train_idx]
    Xva, yva = F[val_idx], cache.y[val_idx]

    est, notes = build_estimator(cfg, len(ytr))

    fit_idx = (subsample(ytr, cfg.rbf_subsample, cfg.seed)
               if cfg.classifier == "rbf_svm" else np.arange(len(ytr)))
    if len(fit_idx) < len(ytr):
        LOG.info("fitting %s on a stratified subsample of %d/%d", cfg.classifier,
                 len(fit_idx), len(ytr))

    t0 = time.perf_counter()
    est.fit(Xtr[fit_idx], ytr[fit_idx])
    fit_s = time.perf_counter() - t0
    LOG.info("fitted %s in %.1fs", cfg.classifier, fit_s)

    yva_pred = est.predict(Xva)
    val_acc = float((yva_pred == yva).mean())
    LOG.info("%s validation accuracy: %.4f", cfg.name, val_acc)

    save_predictions(cfg.name, "val", yva, yva_pred,
                     meta={"track": "classical", "fit_seconds": fit_s, **notes})

    result = {
        "run": cfg.name,
        "track": "classical",
        "config": cfg.to_dict(),
        "feature_dim": int(F.shape[1]),
        "n_fit": int(len(fit_idx)),
        "n_train_available": int(len(ytr)),
        "fit_seconds": round(fit_s, 2),
        "val_accuracy": round(val_acc, 6),
        "environment": environment_stamp(),
        **notes,
    }

    if final:
        test_idx = cache.test_indices()
        if len(test_idx) == 0:
            LOG.warning("no test split in cache; skipping final evaluation")
        else:
            yte = cache.y[test_idx]
            t0 = time.perf_counter()
            yte_pred = est.predict(F[test_idx])
            result["test_predict_seconds"] = round(time.perf_counter() - t0, 2)
            save_predictions(cfg.name, "test", yte, yte_pred,
                             meta={"track": "classical", **notes})
            result["test_predictions_written"] = True
            LOG.info("%s: test predictions written; score them with src.evaluate (ledgered)", cfg.name)

    joblib.dump({"estimator": est, "config": cfg.to_dict()}, CKPT / f"{cfg.name}.joblib")
    save_json(result, RESULTS / f"train_{cfg.name}.json")
    return result


def sweep(cfg: Config, force_features: bool = False) -> dict:
    """Small HOG/C sweep on validation. Evidence of search for the report."""
    set_seed(cfg.seed)
    cache_by_key: dict = {}
    rows = []
    grid = [
        {"hog_pixels_per_cell": p, "hog_orientations": o, "svm_c": c}
        for p in (4, 8)
        for o in (9, 12)
        for c in (0.1, 1.0, 10.0)
    ]
    for g in grid:
        trial = Config(**{**cfg.to_dict(), **g})
        trial.name = f"{cfg.name}_sweep_p{g['hog_pixels_per_cell']}o{g['hog_orientations']}c{g['svm_c']:g}"
        trial.classifier = "linear_svm"
        key = (trial.hog_pixels_per_cell, trial.hog_orientations)
        cache = load_cache(cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
        if key not in cache_by_key:
            cache_by_key[key] = get_features(trial, cache, force_features)
        F = cache_by_key[key]
        train_idx, val_idx = load_split(cfg.split_mode, cfg.val_fraction, cfg.seed)
        est, _ = build_estimator(trial, len(train_idx))
        est.fit(F[train_idx], cache.y[train_idx])
        acc = float((est.predict(F[val_idx]) == cache.y[val_idx]).mean())
        LOG.info("sweep %s -> val acc %.4f", g, acc)
        rows.append({**g, "feature_dim": int(F.shape[1]), "val_accuracy": round(acc, 6)})
    rows.sort(key=lambda r: -r["val_accuracy"])
    out = {"base_config": cfg.to_dict(), "results": rows, "best": rows[0]}
    save_json(out, RESULTS / f"sweep_{cfg.name}.json")
    LOG.info("best sweep configuration: %s", rows[0])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--final", action="store_true", help="also evaluate on the official test set")
    ap.add_argument("--sweep", action="store_true", help="run the HOG/C sweep instead of a single fit")
    ap.add_argument("--force-features", action="store_true")
    ap.add_argument("--name", default=None, help="override the run name")
    a = ap.parse_args(argv)

    cfg = Config.load(a.config)
    if a.name:
        cfg.name = a.name
    if a.sweep:
        sweep(cfg, a.force_features)
    else:
        run(cfg, final=a.final, force_features=a.force_features)
    return 0


if __name__ == "__main__":
    sys.exit(main())
