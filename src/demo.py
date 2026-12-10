"""Demo: run the trained models on real GTSRB images and SEE the result.

Every prediction goes through the exact deployed pipeline that the latency
benchmark times: file -> ROI crop -> resize -> CLAHE -> normalise -> network.

    # A grid of random test images, true label vs each model's prediction
    python -m src.demo --models cnn32 resnet18 --samples 12

    # Show only images the first model gets WRONG (the interesting ones)
    python -m src.demo --models cnn32 resnet18 --samples 12 --only-errors

    # An mp4 you can drop into the slides / screen-record
    python -m src.demo --models cnn32 resnet18 --samples 20 --clip figures/demo.mp4

    # One image of your own (crop tightly around the sign for best results)
    python -m src.demo --models cnn32 resnet18 --image path/to/sign.png

IMPORTANT: this is classification, not detection. The models were trained on
tightly cropped signs, so they classify a sign that is already located; they do
not find signs in a full street scene. Say so in the demo and the report.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .classes import CLASS_NAMES  # noqa: E402
from .common import CKPT, FIGURES, LOG, Config  # noqa: E402
from .data.preprocess import load_and_prepare, load_cache  # noqa: E402
from .predictions import load_predictions  # noqa: E402
from .train_deep import build_model  # noqa: E402

GREEN_RGB, RED_RGB = "#1a7f37", "#c62828"
GREEN_BGR, RED_BGR = (55, 127, 26), (40, 40, 198)

torch.set_num_threads(1)


def label(i: int) -> str:
    return CLASS_NAMES[i] if 0 <= i < len(CLASS_NAMES) else "unknown"


class Loaded:
    """A trained model plus the preprocessing it was trained with."""

    def __init__(self, name: str):
        path = CKPT / f"{name}.pt"
        if not path.exists():
            raise SystemExit(
                f"no checkpoint for '{name}' at {path}.\n"
                f"Train it first, e.g.  python -m src.train_deep --config configs/{name}.yaml"
            )
        ck = torch.load(path, map_location="cpu", weights_only=False)
        d = dict(ck["config"])
        known = {f for f in Config.__dataclass_fields__ if f != "extra"}
        cfg = Config(**{k: v for k, v in d.items() if k in known})
        cfg.extra = {k: v for k, v in d.items() if k not in known}
        cfg.pretrained = False  # weights come from the checkpoint, never re-download
        self.name, self.cfg = name, cfg
        self.model = build_model(cfg)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.mean = torch.tensor(ck["mean"]).view(3, 1, 1)
        self.std = torch.tensor(ck["std"]).view(3, 1, 1)

    @torch.inference_mode()
    def predict(self, path: str, roi):
        c = self.cfg
        t0 = time.perf_counter()
        img = load_and_prepare(path, roi, c.image_size, c.clahe, c.clahe_clip, c.clahe_grid)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
        x = ((x - self.mean) / self.std).unsqueeze(0)
        p = torch.softmax(self.model(x).float(), dim=1)[0]
        ms = (time.perf_counter() - t0) * 1000
        top = torch.topk(p, 3)
        return [(int(i), float(v)) for v, i in zip(top.values, top.indices)], ms


def raw_view(path: str, roi) -> np.ndarray:
    """The image as a human sees it: original pixels, cropped to the sign box."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if roi is not None and roi[2] > roi[0] and roi[3] > roi[1]:
        x1, y1, x2, y2 = roi
        crop = rgb[max(0, y1):y2, max(0, x1):x2]
        if crop.size:
            rgb = crop
    return rgb


def pick_samples(models: list[Loaded], n: int, seed: int, only_errors: bool):
    c = models[0].cfg
    cache = load_cache(c.image_size, c.clahe, c.clahe_clip, c.clahe_grid)
    if cache.image_paths is None:
        raise SystemExit("this cache has no image paths; rebuild it with the current preprocess.py")
    tidx = cache.test_indices()
    if only_errors:
        d = load_predictions(models[0].name, "test")
        pool = np.flatnonzero(d["y_true"] != d["y_pred"])
        if len(pool) == 0:
            raise SystemExit(f"{models[0].name} made no test errors to show")
    else:
        pool = np.arange(len(tidx))
    sel = np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False)
    items = []
    for s in sel:
        g = tidx[s]
        roi = None
        if cache.roi is not None and cache.roi[g][2] > 0:
            roi = tuple(int(v) for v in cache.roi[g])
        items.append((str(cache.image_paths[g]), roi, int(cache.y[g])))
    return items


def run_all(models: list[Loaded], items):
    """Predict every item with every model once; reuse for grid, clip and table."""
    out = []
    # One untimed pass per model: the first call pays one-time start-up costs
    # (lazy init, caches) that would otherwise show up as a huge fake latency.
    for m in models:
        m.predict(items[0][0], items[0][1])
    for path, roi, true in items:
        per = [(m, *m.predict(path, roi)) for m in models]
        out.append((path, roi, true, per))
    return out


def print_table(results) -> None:
    for path, _, true, per in results:
        head = f"{Path(path).name:<22s} true: {label(true) if true >= 0 else '(unknown)'}"
        print(head)
        for m, top, ms in per:
            mark = "" if true < 0 else ("  OK" if top[0][0] == true else "  WRONG")
            alts = ", ".join(f"{label(i)} {p*100:.0f}%" for i, p in top[1:])
            print(f"    {m.name:<18s} {label(top[0][0])} {top[0][1]*100:.1f}%{mark}   ({ms:.1f} ms; next: {alts})")


def make_grid(results, out: Path) -> Path:
    cols = min(4, len(results))
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 4.4 * rows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (path, roi, true, per) in zip(axes, results):
        ax.imshow(raw_view(path, roi))
        ax.axis("off")
        lines = [f"true: {label(true)}"] if true >= 0 else []
        all_ok = True
        for m, top, _ in per:
            ok = true < 0 or top[0][0] == true
            all_ok &= ok
            lines.append(f"{m.name}: {label(top[0][0])} ({top[0][1]*100:.0f}%)"
                         + ("" if true < 0 else (" OK" if ok else " WRONG")))
        ax.set_title("\n".join(lines), fontsize=7.5, color=GREEN_RGB if all_ok else RED_RGB)
    for ax in axes[len(results):]:
        ax.axis("off")
    fig.suptitle("Sign classification demo (each title says OK or WRONG, not colour alone)", fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def make_clip(results, out: Path, seconds: float, fps: int = 10) -> Path:
    W, H, BOX = 900, 480, 420
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened():
        raise SystemExit("could not open a video writer for the mp4; use the PNG grid instead")
    font = cv2.FONT_HERSHEY_SIMPLEX
    hold = max(1, int(seconds * fps))
    for path, roi, true, per in results:
        frame = np.full((H, W, 3), 246, np.uint8)
        raw = cv2.cvtColor(raw_view(path, roi), cv2.COLOR_RGB2BGR)
        s = BOX / max(raw.shape[:2])
        raw = cv2.resize(raw, (max(1, int(raw.shape[1] * s)), max(1, int(raw.shape[0] * s))),
                         interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        y0, x0 = (H - raw.shape[0]) // 2, 30 + (BOX - raw.shape[1]) // 2
        frame[y0:y0 + raw.shape[0], x0:x0 + raw.shape[1]] = raw
        x = BOX + 70
        y = 60
        if true >= 0:
            cv2.putText(frame, f"true: {label(true)}", (x, y), font, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
            y += 50
        for m, top, ms in per:
            ok = true < 0 or top[0][0] == true
            col = GREEN_BGR if ok else RED_BGR
            tag = "" if true < 0 else ("  OK" if ok else "  WRONG")
            cv2.putText(frame, f"{m.name}{tag}", (x, y), font, 0.6, col, 2, cv2.LINE_AA)
            cv2.putText(frame, label(top[0][0]), (x, y + 28), font, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
            cv2.rectangle(frame, (x, y + 40), (x + 300, y + 54), (215, 215, 215), -1)
            cv2.rectangle(frame, (x, y + 40), (x + int(300 * top[0][1]), y + 54), col, -1)
            cv2.putText(frame, f"{top[0][1]*100:.1f}%   {ms:.1f} ms on 1 CPU thread",
                        (x, y + 80), font, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
            y += 125
        for _ in range(hold):
            vw.write(frame)
    vw.release()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["cnn32", "resnet18"],
                    help="checkpoint names under checkpoints/ (without .pt)")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--only-errors", action="store_true",
                    help="sample test images the FIRST model misclassified")
    ap.add_argument("--image", default=None, help="classify one image of your own")
    ap.add_argument("--clip", default=None, help="also write an mp4 here")
    ap.add_argument("--seconds", type=float, default=1.5, help="seconds per image in the clip")
    ap.add_argument("--out", default=None, help="PNG grid path")
    a = ap.parse_args(argv)

    models = [Loaded(n) for n in a.models]
    if a.image:
        if not Path(a.image).exists():
            raise SystemExit(f"image not found: {a.image}")
        items = [(a.image, None, -1)]
    else:
        items = pick_samples(models, a.samples, a.seed, a.only_errors)

    results = run_all(models, items)
    print_table(results)

    out = Path(a.out) if a.out else FIGURES / ("demo_errors.png" if a.only_errors else "demo_samples.png")
    LOG.info("wrote %s", make_grid(results, out))
    if a.clip:
        LOG.info("wrote %s", make_clip(results, Path(a.clip), a.seconds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
