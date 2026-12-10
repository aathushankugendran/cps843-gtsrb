"""Interpretability with symmetry across the two tracks.

Grad-CAM for the CNN is expected. The piece that makes the comparison elegant is
giving Track A an equivalent: the linear SVM's weight vector reshaped back onto
the HOG cell grid, which shows which spatial cells and edge orientations the
classical model actually relies on. Both tracks then answer "what are you
looking at?" on the SAME images, which is a direct visual explanation of why one
representation wins -- not just that it does.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .classes import CLASS_NAMES
from .common import CKPT, FIGURES, LOG, RESULTS, Config, save_json, set_seed
from .data.preprocess import load_cache
from .features import hog_features as HF
from .predictions import load_predictions


# ------------------------------------------------------------------ Grad-CAM

def gradcam(model, x, target_classes=None):
    """Grad-CAM over the model's `gradcam_layer`.

    x: (B,3,H,W) normalised tensor. Returns (B,H,W) maps in [0,1].
    """
    import torch
    import torch.nn.functional as F

    layer = getattr(model, "gradcam_layer", None)
    if layer is None:
        raise AttributeError("model exposes no gradcam_layer")

    acts: list = []
    grads: list = []
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        x = x.clone().requires_grad_(True)
        logits = model(x)
        if target_classes is None:
            target_classes = logits.argmax(1)
        target_classes = torch.as_tensor(target_classes, device=logits.device)
        selected = logits.gather(1, target_classes.view(-1, 1)).sum()
        selected.backward()

        A = acts[-1]            # (B,C,h,w)
        G = grads[-1]           # (B,C,h,w)
        w = G.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu().numpy(), logits.detach().cpu().numpy()
    finally:
        h1.remove()
        h2.remove()


# ------------------------------------------------- linear SVM weight -> cells

def svm_cell_weights(coef: np.ndarray, cfg: Config) -> np.ndarray:
    """Project a class's HOG coefficients onto the (cells x cells) spatial grid.

    skimage's HOG vector is laid out as
        (blocks_row, blocks_col, cells_per_block, cells_per_block, orientations)
    and blocks overlap, so each cell receives contributions from several blocks;
    we average them.
    """
    shape = HF.hog_grid_shape(cfg.image_size, cfg.hog_pixels_per_cell,
                              cfg.hog_cells_per_block, cfg.hog_orientations)
    n_hog = int(np.prod(shape))
    w = np.asarray(coef).ravel()[:n_hog].reshape(shape)

    cells = cfg.image_size // cfg.hog_pixels_per_cell
    grid = np.zeros((cells, cells), dtype=np.float64)
    counts = np.zeros((cells, cells), dtype=np.float64)

    mag = np.abs(w).sum(axis=-1)  # sum over orientations -> (br,bc,cpb,cpb)
    for bi in range(shape[0]):
        for bj in range(shape[1]):
            for ci in range(shape[2]):
                for cj in range(shape[3]):
                    grid[bi + ci, bj + cj] += mag[bi, bj, ci, cj]
                    counts[bi + ci, bj + cj] += 1
    grid /= np.maximum(counts, 1)
    if grid.max() > 0:
        grid /= grid.max()
    return grid


def upsample_grid(grid: np.ndarray, size: int) -> np.ndarray:
    import cv2

    return cv2.resize(grid.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------ figures

def pick_examples(run: str, split: str, n: int, seed: int,
                  only_errors: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = load_predictions(run, split)
    yt, yp = d["y_true"], d["y_pred"]
    pool = np.flatnonzero(yt != yp) if only_errors else np.arange(len(yt))
    if len(pool) == 0:
        pool = np.arange(len(yt))
    rng = np.random.default_rng(seed)
    sel = rng.choice(pool, size=min(n, len(pool)), replace=False)
    return sel, yt[sel], yp[sel]


def figure_gradcam(deep_cfg: Config, n: int = 8, seed: int = 1337,
                   only_errors: bool = False) -> Path | None:
    import torch

    from .train_deep import build_model

    ck = CKPT / f"{deep_cfg.name}.pt"
    if not ck.exists():
        LOG.warning("no checkpoint for %s; skipping Grad-CAM", deep_cfg.name)
        return None

    cache = load_cache(deep_cfg.image_size, deep_cfg.clahe, deep_cfg.clahe_clip, deep_cfg.clahe_grid)
    split = "test" if len(cache.test_indices()) else "val"
    try:
        sel, yt, yp = pick_examples(deep_cfg.name, split, n, seed, only_errors)
    except FileNotFoundError:
        LOG.warning("no predictions for %s; skipping Grad-CAM", deep_cfg.name)
        return None

    pool = cache.test_indices() if split == "test" else None
    if pool is None:
        from .data.splits import load_split

        _, pool = load_split(deep_cfg.split_mode, deep_cfg.val_fraction, deep_cfg.seed)
    abs_idx = np.asarray(pool)[sel]

    bundle = torch.load(ck, map_location="cpu", weights_only=False)
    model = build_model(deep_cfg)
    model.load_state_dict(bundle["state_dict"])
    mean = torch.tensor(bundle["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(bundle["std"]).view(1, 3, 1, 1)

    imgs = cache.X[abs_idx]
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float().div_(255.0)
    x = (x - mean) / std
    cams, _ = gradcam(model, x, torch.as_tensor(yp))

    cols = len(abs_idx)
    fig, axes = plt.subplots(2, cols, figsize=(1.7 * cols, 4.0))
    axes = np.atleast_2d(axes)
    for k in range(cols):
        axes[0, k].imshow(imgs[k])
        ok = yt[k] == yp[k]
        axes[0, k].set_title(
            f"{CLASS_NAMES[yt[k]]}\n{'OK' if ok else '-> ' + CLASS_NAMES[yp[k]]}",
            fontsize=6, color="black" if ok else "crimson",
        )
        axes[1, k].imshow(imgs[k])
        axes[1, k].imshow(cams[k], cmap="jet", alpha=0.45)
        for r in (0, 1):
            axes[r, k].set_xticks([])
            axes[r, k].set_yticks([])
    axes[0, 0].set_ylabel("input", fontsize=8)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=8)
    fig.suptitle(f"Grad-CAM: {deep_cfg.name} ({split} split)", fontsize=10)
    fig.tight_layout()
    out = FIGURES / f"gradcam_{deep_cfg.name}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOG.info("wrote %s", out.name)
    return out


def figure_hog_weights(clf_cfg: Config, class_pairs: list[tuple[int, int]] | None = None) -> Path | None:
    """Track A's counterpart to Grad-CAM: HOG descriptor + SVM weight maps."""
    import joblib
    from skimage.color import rgb2gray
    from skimage.feature import hog as sk_hog

    ck = CKPT / f"{clf_cfg.name}.joblib"
    if not ck.exists():
        LOG.warning("no checkpoint for %s; skipping HOG weight figure", clf_cfg.name)
        return None
    bundle = joblib.load(ck)
    est = bundle["estimator"]
    clf = est[-1] if hasattr(est, "__getitem__") and hasattr(est, "steps") else est
    coef = getattr(clf, "coef_", None)
    if coef is None:
        LOG.warning("%s has no linear coefficients; skipping HOG weight figure", clf_cfg.name)
        return None

    class_pairs = class_pairs or [(1, 2), (4, 5), (3, 7)]
    cache = load_cache(clf_cfg.image_size, clf_cfg.clahe, clf_cfg.clahe_clip, clf_cfg.clahe_grid)

    rows = len(class_pairs)
    fig, axes = plt.subplots(rows, 5, figsize=(11, 2.3 * rows))
    axes = np.atleast_2d(axes)

    for r, (ca, cb) in enumerate(class_pairs):
        ia = np.flatnonzero(cache.y == ca)
        if len(ia) == 0:
            continue
        img = cache.X[ia[0]]
        _, hog_img = sk_hog(
            rgb2gray(img),
            orientations=clf_cfg.hog_orientations,
            pixels_per_cell=(clf_cfg.hog_pixels_per_cell,) * 2,
            cells_per_block=(clf_cfg.hog_cells_per_block,) * 2,
            block_norm=clf_cfg.hog_block_norm,
            visualize=True,
        )
        wa = upsample_grid(svm_cell_weights(coef[ca], clf_cfg), clf_cfg.image_size)
        wb = upsample_grid(svm_cell_weights(coef[cb], clf_cfg), clf_cfg.image_size)
        diff = svm_cell_weights(coef[ca], clf_cfg) - svm_cell_weights(coef[cb], clf_cfg)
        dmax = max(abs(diff).max(), 1e-8)

        panels = [
            (img, f"{CLASS_NAMES[ca]}", None),
            (hog_img, "HOG descriptor", "gray"),
            (wa, f"|w| {CLASS_NAMES[ca][:16]}", "magma"),
            (wb, f"|w| {CLASS_NAMES[cb][:16]}", "magma"),
            (upsample_grid(diff, clf_cfg.image_size), "difference", "coolwarm"),
        ]
        for c, (data, title, cmap) in enumerate(panels):
            ax = axes[r, c]
            if c == 4:
                ax.imshow(data, cmap=cmap, vmin=-dmax, vmax=dmax)
            else:
                ax.imshow(data, cmap=cmap)
            ax.set_title(title, fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Track A interpretability: HOG + linear-SVM cell weights ({clf_cfg.name})", fontsize=10)
    fig.tight_layout()
    out = FIGURES / f"hog_svm_weights_{clf_cfg.name}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    LOG.info("wrote %s", out.name)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--deep-config", default=None)
    ap.add_argument("--classical-config", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--errors-only", action="store_true",
                    help="sample misclassified images -- usually the more informative figure")
    a = ap.parse_args(argv)

    made = []
    set_seed(a.seed)
    if a.deep_config:
        p = figure_gradcam(Config.load(a.deep_config), a.n, a.seed, a.errors_only)
        if p:
            made.append(str(p.name))
    if a.classical_config:
        p = figure_hog_weights(Config.load(a.classical_config))
        if p:
            made.append(str(p.name))
    if not made:
        LOG.warning("nothing generated -- pass --deep-config and/or --classical-config")
    save_json({"figures": made}, RESULTS / "explain.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
