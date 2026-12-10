"""CPU latency benchmark (RQ3): what accuracy is sacrificed for deployability?

Measured properly, or it is noise:
  * batch size 1 -- the deployment case is one frame at a time
  * a single thread (torch and OpenCV both pinned), so the number does not
    silently depend on how many cores the machine happens to have
  * 50 warmup iterations before timing (lazy init, cache warming, JIT)
  * median and p95 reported, not just the mean, because the tail is what a
    real-time system has to survive
  * the FULL pipeline is timed for both tracks, from a file on disk through
    preprocessing to a class index -- timing sklearn's predict() against a
    CNN's end-to-end path would flatter the classical track enormously
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from .common import CKPT, LOG, RESULTS, Config, environment_stamp, save_json, set_seed
from .data.preprocess import load_and_prepare, load_cache
from .features import hog_features as HF


def _pin_single_thread() -> None:
    cv2.setNumThreads(0)
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _summarise(times_ms: np.ndarray) -> dict:
    return {
        "n_timed": int(len(times_ms)),
        "mean_ms": float(times_ms.mean()),
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "std_ms": float(times_ms.std(ddof=1)) if len(times_ms) > 1 else 0.0,
        "min_ms": float(times_ms.min()),
        "fps_from_median": float(1000.0 / max(np.median(times_ms), 1e-9)),
    }


def benchmark_classical(cfg: Config, samples: list[tuple[str, tuple[int, int, int, int] | None]],
                        n_warmup: int, n_timed: int) -> dict:
    import joblib

    bundle = joblib.load(CKPT / f"{cfg.name}.joblib")
    est = bundle["estimator"]
    _pin_single_thread()

    def one(path, roi):
        img = load_and_prepare(path, roi, cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
        f = HF.feature_pipeline_one(
            img, cfg.hog_orientations, cfg.hog_pixels_per_cell,
            cfg.hog_cells_per_block, cfg.hog_block_norm, cfg.color_hist,
        )
        return est.predict(f)[0]

    for i in range(n_warmup):
        p, r = samples[i % len(samples)]
        one(p, r)

    end2end = np.empty(n_timed)
    pre = np.empty(n_timed)
    for i in range(n_timed):
        p, r = samples[i % len(samples)]
        t0 = time.perf_counter()
        img = load_and_prepare(p, r, cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
        t1 = time.perf_counter()
        f = HF.feature_pipeline_one(
            img, cfg.hog_orientations, cfg.hog_pixels_per_cell,
            cfg.hog_cells_per_block, cfg.hog_block_norm, cfg.color_hist,
        )
        est.predict(f)
        t2 = time.perf_counter()
        pre[i] = (t1 - t0) * 1000
        end2end[i] = (t2 - t0) * 1000

    return {
        "run": cfg.name, "track": "classical", "batch_size": 1, "threads": 1,
        "preprocess": _summarise(pre),
        "end_to_end": _summarise(end2end),
        "note": "end_to_end = imread + ROI crop + resize + CLAHE + HOG + SVM predict",
    }


def benchmark_deep(cfg: Config, samples: list[tuple[str, tuple[int, int, int, int] | None]],
                   n_warmup: int, n_timed: int) -> dict:
    import torch

    from .train_deep import build_model

    _pin_single_thread()
    ckpt = torch.load(CKPT / f"{cfg.name}.pt", map_location="cpu", weights_only=False)
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = torch.tensor(ckpt["mean"]).view(3, 1, 1)
    std = torch.tensor(ckpt["std"]).view(3, 1, 1)

    def to_tensor(img: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
        return ((t - mean) / std).unsqueeze(0)

    with torch.inference_mode():
        for i in range(n_warmup):
            p, r = samples[i % len(samples)]
            model(to_tensor(load_and_prepare(p, r, cfg.image_size, cfg.clahe,
                                             cfg.clahe_clip, cfg.clahe_grid)))

        end2end = np.empty(n_timed)
        pre = np.empty(n_timed)
        fwd = np.empty(n_timed)
        for i in range(n_timed):
            p, r = samples[i % len(samples)]
            t0 = time.perf_counter()
            img = load_and_prepare(p, r, cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
            t1 = time.perf_counter()
            x = to_tensor(img)
            model(x).argmax(1).item()
            t2 = time.perf_counter()
            pre[i] = (t1 - t0) * 1000
            fwd[i] = (t2 - t1) * 1000
            end2end[i] = (t2 - t0) * 1000

    return {
        "run": cfg.name, "track": "deep", "arch": cfg.arch, "batch_size": 1, "threads": 1,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "preprocess": _summarise(pre),
        "forward_only": _summarise(fwd),
        "end_to_end": _summarise(end2end),
        "note": "end_to_end = imread + ROI crop + resize + CLAHE + normalise + forward",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--n-warmup", type=int, default=50)
    ap.add_argument("--n-timed", type=int, default=500)
    ap.add_argument("--n-images", type=int, default=100, help="distinct images cycled through")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args(argv)

    set_seed(a.seed)
    results = []
    sample_cache: dict[tuple, list] = {}

    for cpath in a.configs:
        cfg = Config.load(cpath)
        key = (cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
        if key not in sample_cache:
            cache = load_cache(*key)
            if cache.image_paths is None:
                LOG.error("cache %s has no stored paths; rebuild with the current preprocess.py", cache.path.name)
                return 1
            idx = cache.test_indices()
            if len(idx) == 0:
                idx = cache.train_indices()
            rng = np.random.default_rng(a.seed)
            pick = rng.choice(idx, size=min(a.n_images, len(idx)), replace=False)
            sample_cache[key] = [
                (cache.image_paths[i],
                 tuple(int(v) for v in cache.roi[i]) if cache.roi is not None and cache.roi[i][2] > 0 else None)
                for i in pick
            ]
        samples = sample_cache[key]

        LOG.info("benchmarking %s (%s)", cfg.name, cfg.track)
        if cfg.track == "classical":
            r = benchmark_classical(cfg, samples, a.n_warmup, a.n_timed)
        else:
            r = benchmark_deep(cfg, samples, a.n_warmup, a.n_timed)
        r["environment"] = environment_stamp()
        results.append(r)
        LOG.info("%s: median %.2f ms (p95 %.2f) -> %.1f fps", cfg.name,
                 r["end_to_end"]["median_ms"], r["end_to_end"]["p95_ms"],
                 r["end_to_end"]["fps_from_median"])

    save_json({"results": results, "n_warmup": a.n_warmup, "n_timed": a.n_timed},
              RESULTS / "latency.json")

    print("\n=== CPU latency, batch=1, single thread ===")
    print(f"{'run':24s} {'median ms':>10s} {'p95 ms':>9s} {'fps':>8s} {'preproc ms':>11s}")
    for r in results:
        print(f"{r['run']:24s} {r['end_to_end']['median_ms']:10.2f} "
              f"{r['end_to_end']['p95_ms']:9.2f} {r['end_to_end']['fps_from_median']:8.1f} "
              f"{r['preprocess']['median_ms']:11.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
