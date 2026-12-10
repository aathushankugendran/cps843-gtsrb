"""All report figures, generated ONLY from results/*.json and cache metadata.

Nothing here touches a live model. If a figure and a table ever disagree, that
is a bug in the pipeline, not in the plotting -- which is the point: the report's
numbers and its pictures come from the same JSON files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .classes import (CLASS_NAMES, CLASS_TO_FAMILY, FAMILIES, FAMILY_NAMES,
                      NUM_CLASSES, PUBLISHED_BASELINES)
from .common import CACHE, FIGURES, LOG, RESULTS, load_json
from .style import (FAMILY_COLORS, GRID, INK_MUTED, SEQUENTIAL,
                    TRACK_COLORS, apply_style, caveat)

import matplotlib.pyplot as plt

apply_style()
made: list[str] = []


def _save(fig, name: str) -> Path:
    out = FIGURES / name
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    made.append(name)
    LOG.info("wrote figures/%s", name)
    return out


def _eval(split: str) -> dict | None:
    p = RESULTS / f"eval_{split}.json"
    if not p.exists():
        LOG.warning("missing %s -- run src.evaluate first", p.name)
        return None
    return load_json(p)


# ------------------------------------------------------------------ dataset

def fig_class_distribution() -> None:
    p = RESULTS / "data_verification.json"
    if not p.exists():
        return
    v = load_json(p)
    counts = {int(k): int(n) for k, n in v["per_class_counts"].items()}
    ids = sorted(counts)
    vals = [counts[i] for i in ids]
    cols = [FAMILY_COLORS[CLASS_TO_FAMILY[i]] for i in ids]

    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.bar(ids, vals, color=cols, width=0.8)
    ax.set_xlabel("class id")
    ax.set_ylabel("training images")
    ax.set_title("GTSRB training images per class, coloured by sign sub-family")
    ax.set_xticks(range(0, NUM_CLASSES, 2))
    ax.set_ylim(0, max(vals) * 1.28)  # headroom so legend/annotation never cover bars
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[i]) for i in range(len(FAMILY_NAMES))]
    ax.legend(handles, FAMILY_NAMES, ncol=3, loc="upper right")
    ax.annotate(f"imbalance {v['imbalance_ratio']}:1  (min {v['class_count_min']}, max {v['class_count_max']})",
                xy=(0.02, 0.95), xycoords="axes fraction", fontsize=8, color=INK_MUTED, va="top")
    caveat(ax, "Per-class imbalance is why macro-averaged metrics are reported alongside top-1 accuracy.")
    _save(fig, "fig_class_distribution.png")


def fig_resolution_histogram() -> None:
    cands = sorted(CACHE.glob("resolution_stats_*.json"))
    if not cands:
        return
    s = load_json(cands[0])
    pct = s["original_side_percentiles"]
    xs = [int(k) for k in pct]
    ys = [pct[k] for k in pct]

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(xs, ys, marker="o", color=TRACK_COLORS["deep"])
    for size in (32, 48):
        ax.axhline(size, color=GRID, linestyle="--", linewidth=1)
        ax.annotate(f"{size}px input", xy=(1, size), xytext=(2, size + 4),
                    fontsize=7, color=INK_MUTED)
    ax.set_xlabel("percentile of training images")
    ax.set_ylabel("original side length (px)")
    ax.set_title("Native resolution of GTSRB training images")
    ax.annotate(f"{s['fraction_below_32']:.0%} of images are below 32px",
                xy=(0.04, 0.92), xycoords="axes fraction", fontsize=8, color=INK_MUTED, va="top")
    caveat(ax, "Images below the input size are upsampled, which motivates the resolution ablation.")
    _save(fig, "fig_resolution_histogram.png")


# ------------------------------------------------------------------ results

def fig_accuracy_comparison(split: str = "test") -> None:
    ev = _eval(split)
    if not ev or not ev["summary"]:
        return
    rows = ev["summary"]
    names = [r["run"] for r in rows]
    accs = np.array([r["accuracy"] for r in rows]) * 100
    los = np.array([r["accuracy_ci"][0] for r in rows]) * 100
    his = np.array([r["accuracy_ci"][1] for r in rows]) * 100
    tracks = [ev["runs"][n].get("prediction_meta", {}).get("track", "deep") for n in names]
    cols = [TRACK_COLORS.get(t, TRACK_COLORS["deep"]) for t in tracks]

    fig, ax = plt.subplots(figsize=(7.2, 0.52 * len(names) + 3.0))
    ypos = np.arange(len(names))
    ax.barh(ypos, accs, color=cols, height=0.62,
            xerr=[accs - los, his - accs], error_kw=dict(ecolor="#444444", elinewidth=1.1, capsize=3))
    for y, a, h in zip(ypos, accs, his):
        ax.annotate(f"{a:.2f}%", xy=(h, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ref_handles = []
    for (label, val), dash in zip(PUBLISHED_BASELINES.items(), [(1, 1.6), (4, 1.6), (6, 1.6, 1, 1.6)]):
        ax.axvline(val, color=TRACK_COLORS["reference"], linewidth=1, dashes=dash)
        ref_handles.append(plt.Line2D([], [], color=TRACK_COLORS["reference"],
                                      linewidth=1, dashes=dash,
                                      label=f"{label}: {val:.2f}%"))
    ax.set_yticks(ypos, names)
    ax.invert_yaxis()
    ax.set_xlabel("top-1 accuracy (%)")
    ax.set_xlim(min(80, los.min() - 2), 104.5)
    ax.set_title(f"Top-1 accuracy on the GTSRB {split} set, with 95% bootstrap intervals")
    handles = [plt.Rectangle((0, 0), 1, 1, color=TRACK_COLORS[t]) for t in ("classical", "deep")]
    ax.legend(handles + ref_handles,
              ["Track A (hand-crafted)", "Track B (learned)"] + [h.get_label() for h in ref_handles],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax.grid(axis="y", visible=False)
    nb = ev["runs"][names[0]]["bootstrap"]["n_boot"]
    ax.annotate(f"Intervals are percentile bootstrap over test instances ({nb} resamples).",
                xy=(0, -0.31), xycoords="axes fraction", fontsize=7, color=INK_MUTED, va="top")
    _save(fig, f"fig_accuracy_comparison_{split}.png")


def fig_confusion_full(run: str, split: str = "test") -> None:
    ev = _eval(split)
    if not ev or run not in ev["runs"]:
        return
    cm = np.array(ev["runs"][run]["confusion_matrix"], dtype=float)
    rown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(rown, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(0, NUM_CLASSES, 2))
    ax.set_yticks(range(0, NUM_CLASSES, 2))
    ax.set_xlabel("predicted class id")
    ax.set_ylabel("true class id")
    ax.set_title(f"Row-normalised confusion matrix, {run} ({split})")
    # Family boundaries make the block structure legible at a glance.
    edges = np.cumsum([len(FAMILIES[f]) for f in FAMILY_NAMES])[:-1] - 0.5
    for e in edges:
        ax.axhline(e, color="#FFFFFF", linewidth=0.8)
        ax.axvline(e, color="#FFFFFF", linewidth=0.8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.042, label="share of true class")
    caveat(ax, "Class ids are grouped by sub-family; white lines mark family boundaries. Full matrix is an appendix figure.")
    _save(fig, f"fig_confusion_full_{run}_{split}.png")


def fig_confusion_family(run: str, split: str = "test") -> None:
    ev = _eval(split)
    if not ev or run not in ev["runs"]:
        return
    fa = ev["runs"][run]["family_analysis"]
    cm = np.array(fa["family_confusion_matrix"], dtype=float)
    rown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(rown, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(len(FAMILY_NAMES)), FAMILY_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(len(FAMILY_NAMES)), FAMILY_NAMES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] == 0:
                continue
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if rown[i, j] > 0.5 else "#1A1A1A")
    ax.set_xlabel("predicted family")
    ax.set_ylabel("true family")
    ax.set_title(f"Sub-family confusion, {run} ({split})")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, label="share of true family")
    caveat(ax, f"{fa['fraction_of_errors_within_family']:.1%} of all errors stay inside the true sub-family.")
    _save(fig, f"fig_confusion_family_{run}_{split}.png")


def fig_speed_limit_submatrix(run: str, split: str = "test") -> None:
    ev = _eval(split)
    if not ev or run not in ev["runs"]:
        return
    sub = ev["runs"][run]["family_analysis"]["speed_limit_submatrix"]
    ids = sub["class_ids"]
    cm = np.array(sub["matrix"], dtype=float)
    rown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = [CLASS_NAMES[i].replace("Speed limit ", "") for i in ids]

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(rown, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(len(ids)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(ids)), labels)
    for i in range(len(ids)):
        for j in range(len(ids)):
            if cm[i, j] == 0:
                continue
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if rown[i, j] > 0.5 else "#1A1A1A")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Speed-limit sub-family, {run} ({split})")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, label="share of true class")
    caveat(ax, "These classes differ by a single digit glyph -- the fine-grained core of the task.")
    _save(fig, f"fig_confusion_speedlimit_{run}_{split}.png")


def fig_per_class_recall(run: str, split: str = "test") -> None:
    ev = _eval(split)
    if not ev or run not in ev["runs"]:
        return
    pc = sorted(ev["runs"][run]["per_class"], key=lambda d: d["recall"])
    vals = [d["recall"] * 100 for d in pc]
    cols = [FAMILY_COLORS[CLASS_TO_FAMILY[d["class_id"]]] for d in pc]
    labels = [f"{d['class_id']} {d['name'][:22]}" for d in pc]

    fig, ax = plt.subplots(figsize=(7.0, 8.4))
    ypos = np.arange(len(pc))
    ax.barh(ypos, vals, color=cols, height=0.72)
    ax.set_yticks(ypos, labels, fontsize=6.5)
    ax.set_xlabel("recall (%)")
    ax.set_xlim(0, 103)
    ax.set_title(f"Per-class recall, worst first -- {run} ({split})")
    for y, v, d in zip(ypos, vals, pc):
        if v < 97:
            ax.annotate(f"{v:.1f} (n={d['support']})", xy=(v, y), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=6.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[i]) for i in range(len(FAMILY_NAMES))]
    ax.legend(handles, FAMILY_NAMES, ncol=3, loc="lower right")
    ax.grid(axis="y", visible=False)
    caveat(ax, "Residual error concentrates in low-support classes; support shown for classes below 97% recall.")
    _save(fig, f"fig_per_class_recall_{run}_{split}.png")


def fig_accuracy_vs_latency(split: str = "test") -> None:
    ev = _eval(split)
    lp = RESULTS / "latency.json"
    if not ev or not lp.exists():
        return
    _latdoc = load_json(lp)
    lat = {r["run"]: r for r in _latdoc["results"]}

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    plotted = 0
    for s in ev["summary"]:
        run = s["run"]
        if run not in lat:
            continue
        ms = lat[run]["end_to_end"]["median_ms"]
        acc = s["accuracy"] * 100
        track = lat[run].get("track", "deep")
        ax.errorbar(ms, acc, yerr=[[acc - s["accuracy_ci"][0] * 100], [s["accuracy_ci"][1] * 100 - acc]],
                    fmt="o", color=TRACK_COLORS.get(track, TRACK_COLORS["deep"]),
                    markersize=8, capsize=3, elinewidth=1)
        ax.annotate(run, xy=(ms, acc), xytext=(7, -3), textcoords="offset points", fontsize=7.5)
        plotted += 1
    if not plotted:
        plt.close(fig)
        return
    for fps, label in ((30, "30 fps"), (10, "10 fps")):
        ax.axvline(1000 / fps, color=GRID, linestyle="--", linewidth=1)
        ax.annotate(label, xy=(1000 / fps, 0.985), xycoords=("data", "axes fraction"),
                    xytext=(3, 0), textcoords="offset points", fontsize=7,
                    color=INK_MUTED, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("median end-to-end CPU latency per frame (ms, log scale)")
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_title("Accuracy against single-frame CPU latency")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=TRACK_COLORS[t]) for t in ("classical", "deep")]
    ax.legend(handles, ["Track A (hand-crafted)", "Track B (learned)"], loc="lower right")
    caveat(ax, "Batch size 1, single thread, full pipeline from file to class index; "
               f"median of {_latdoc.get('n_timed', '?')} timed iterations.")
    _save(fig, f"fig_accuracy_vs_latency_{split}.png")


def fig_training_curves() -> None:
    runs = []
    for p in sorted(RESULTS.glob("train_*.json")):
        r = load_json(p)
        if r.get("track") == "deep" and r.get("history"):
            runs.append(r)
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, r in enumerate(runs):
        h = r["history"]
        ep = [d["epoch"] for d in h]
        va = [d["val_accuracy"] * 100 for d in h]
        c = FAMILY_COLORS[i % len(FAMILY_COLORS)]
        ax.plot(ep, va, color=c, label=r["run"])
        ax.annotate(r["run"], xy=(ep[-1], va[-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7.5, color=c, va="center")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Validation accuracy per epoch, Track B models")
    if len(runs) >= 2:
        ax.legend(loc="lower right")
    caveat(ax, "Model selection is on validation macro-F1, not the final epoch.")
    _save(fig, "fig_training_curves.png")


def fig_ablations() -> None:
    p = RESULTS / "ablations.json"
    if not p.exists():
        return
    ab = load_json(p)

    res = ab.get("resolution", [])
    if res:
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        xs = [r["image_size"] for r in res]
        ys = [r["val_accuracy"] * 100 for r in res]
        ax.plot(xs, ys, marker="o", color=TRACK_COLORS["deep"])
        ax.margins(y=0.18)
        for i, (x, y) in enumerate(zip(xs, ys)):
            below = i == 0  # first point: the line rises away from it, so label goes underneath
            ax.annotate(f"{y:.2f}", xy=(x, y), xytext=(0, -14 if below else 8),
                        textcoords="offset points", ha="center", fontsize=7.5)
        ax.set_xticks(xs)
        ax.set_xlabel("input resolution (px)")
        ax.set_ylabel("validation accuracy (%)")
        ax.set_title("Compact CNN accuracy against input resolution")
        caveat(ax, "Same architecture, seed and schedule at every resolution; only the cached input size changes.\n"
               "Single seed, validation set, y-axis zoomed: differences of a few tenths of a point are within run-to-run noise.")
        _save(fig, "fig_ablation_resolution.png")

    bars = [(k, v) for k, v in ab.items() if isinstance(v, dict) and "val_accuracy" in v]
    if bars:
        fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(bars) + 2.0))
        names = [k for k, _ in bars]
        vals = [v["val_accuracy"] * 100 for _, v in bars]
        ypos = np.arange(len(names))
        leaky = [("LEAKY" in n) for n in names]
        ax.barh(ypos, vals, height=0.6,
                color=[TRACK_COLORS["reference"] if l else TRACK_COLORS["deep"] for l in leaky],
                hatch=None)
        for y, l in zip(ypos, leaky):
            if l:
                ax.patches[y].set_hatch("//")
                ax.patches[y].set_edgecolor("white")
        for y, v in zip(ypos, vals):
            ax.annotate(f"{v:.2f}%", xy=(v, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_yticks(ypos, names)
        ax.invert_yaxis()
        ax.set_xlabel("validation accuracy (%)")
        ax.set_xlim(min(vals) - 2, 100.4)
        ax.set_title("Ablations: validation accuracy")
        ax.grid(axis="y", visible=False)
        caveat(ax, "Each row changes exactly one factor against the reference configuration. Single seed; x-axis does not start at zero.\n"
               "Hatched LEAKY bar uses a different (track-leaking) validation split, so it is not comparable with the other rows.")
        _save(fig, "fig_ablation_bars.png")


def fig_error_locality(split: str = "test") -> None:
    ev = _eval(split)
    if not ev or not ev["summary"]:
        return
    rows = ev["summary"]
    names = [r["run"] for r in rows]
    within = np.array([ev["runs"][n]["family_analysis"]["fraction_of_errors_within_family"] for n in names]) * 100

    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(names) + 2.0))
    ypos = np.arange(len(names))
    ax.barh(ypos, within, color=FAMILY_COLORS[0], height=0.6, label="inside true sub-family")
    ax.barh(ypos, 100 - within, left=within, color=FAMILY_COLORS[3], height=0.6,
            label="across sub-families")
    for y, w, n in zip(ypos, within, names):
        total = ev["runs"][n]["family_analysis"]["n_errors"]
        ax.annotate(f"{w:.0f}% of {total} errors", xy=(2, y), fontsize=7.5,
                    va="center", color="white")
    ax.set_yticks(ypos, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of errors (%)")
    ax.set_title("Where the residual error goes (RQ2)")
    ax.legend(loc="lower right", ncol=2)
    ax.grid(axis="y", visible=False)
    caveat(ax, "A high inside-family share means errors are fine-grained confusions, not gross category failures.")
    _save(fig, f"fig_error_locality_{split}.png")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--runs", nargs="*", default=None)
    a = ap.parse_args(argv)

    fig_class_distribution()
    fig_resolution_histogram()
    fig_training_curves()
    fig_ablations()

    ev = _eval(a.split)
    if ev:
        runs = a.runs or list(ev["runs"])
        fig_accuracy_comparison(a.split)
        fig_accuracy_vs_latency(a.split)
        fig_error_locality(a.split)
        for r in runs:
            fig_confusion_family(r, a.split)
            fig_speed_limit_submatrix(r, a.split)
            fig_per_class_recall(r, a.split)
            fig_confusion_full(r, a.split)

    LOG.info("generated %d figures", len(made))
    print("\n".join(f"figures/{m}" for m in made))
    return 0


if __name__ == "__main__":
    sys.exit(main())
