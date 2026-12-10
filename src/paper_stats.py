"""Regenerate the report's Table II and Figures 2-3 from saved test predictions.

No retraining and no re-scoring: everything is computed from
results/predictions/<run>__test.npz (and results/latency.json for latency).

Writes
  results/paper_table_ii.json / .md   accuracy, Wilson 95% interval, macro-F1, errors
  figures/paper_fig_acc_latency.pdf   Figure 2 (accuracy bars + accuracy vs latency)
  figures/paper_fig_family.pdf        Figure 3 (family confusion, best learned vs best HOG)

The 95% interval here is the Wilson score interval for a binomial proportion
(test images treated as independent trials), which is what the paper reports. The
bootstrap intervals in results/eval_test.json are a cross-check.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from .classes import CLASS_TO_FAMILY, FAMILY_NAMES, NUM_CLASSES
from .common import FIGURES, LOG, RESULTS
from .evaluate import core_metrics
from .predictions import load_predictions, pred_path

ORDER = [  # run name, label, track
    ("resnet18", "ResNet-18 (pretrained)", "B"),
    ("resnet18_scratch", "ResNet-18 (scratch)", "B"),
    ("cnn32", "Compact CNN", "B"),
    ("hog_rbf", "HOG + RBF-SVM", "A"),
    ("hog_svm", "HOG + linear SVM", "A"),
    ("hog_svm_color", "HOG + colour + SVM", "A"),
    ("hog_rf", "HOG + random forest", "A"),
]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def family_matrix(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    f = np.array([CLASS_TO_FAMILY[i] for i in range(NUM_CLASSES)])
    m = np.zeros((len(FAMILY_NAMES),) * 2, dtype=int)
    np.add.at(m, (f[y], f[p]), 1)
    return m


def compute(split: str) -> list[dict]:
    rows = []
    for run, label, track in ORDER:
        if not pred_path(run, split).exists():
            LOG.warning("skipping %s: no %s predictions", run, split)
            continue
        d = load_predictions(run, split)
        y, p = d["y_true"], d["y_pred"]
        n, k = len(y), int((y == p).sum())
        lo, hi = wilson(k, n)
        fm = family_matrix(y, p)
        errors = n - k
        cross = int(fm.sum() - np.trace(fm))
        rows.append({
            "run": run, "label": label, "track": track, "n": n, "correct": k,
            "errors": errors, "accuracy": k / n, "wilson_lo": lo, "wilson_hi": hi,
            "macro_f1": core_metrics(y, p)["macro_f1"],
            "in_family_error_share": ((errors - cross) / errors) if errors else None,
            "family_confusion": fm.tolist(),
        })
    return rows


def latency_table() -> dict:
    p = RESULTS / "latency.json"
    if not p.exists():
        return {}
    out = {}
    for r in json.loads(p.read_text())["results"]:
        e = r["end_to_end"]
        out[r["run"]] = (e["median_ms"], e["fps_from_median"])
    return out


def write_table(rows: list[dict]) -> None:
    (RESULTS / "paper_table_ii.json").write_text(json.dumps(rows, indent=1))
    lines = ["| Model | Accuracy (%) | 95% Wilson interval | Macro-F1 (%) | Errors |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {100*r['accuracy']:.2f} | "
                     f"[{100*r['wilson_lo']:.2f}, {100*r['wilson_hi']:.2f}] | "
                     f"{100*r['macro_f1']:.2f} | {r['errors']:,} |")
    (RESULTS / "paper_table_ii.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def figures(rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    A, B, GREY = "#D55E00", "#0072B2", "#6b6b6b"
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    lat = latency_table()
    FIGURES.mkdir(exist_ok=True)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.16, 2.25), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, r in enumerate(rows):
        a = 100 * r["accuracy"]
        lo, hi = 100 * r["wilson_lo"], 100 * r["wilson_hi"]
        ax.barh(i, a - 80, left=80, color=B if r["track"] == "B" else A, height=0.62,
                xerr=[[a - lo], [hi - a]], error_kw=dict(ecolor="#333", elinewidth=0.7, capsize=1.6))
        ax.text(hi + 0.25, i, f"{a:.2f}", va="center", fontsize=6.8)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(80, 102.6); ax.set_xlabel("Top-1 test accuracy (%), 95% Wilson interval")
    for v, ls in [(96.14, ":"), (98.84, "--")]:
        ax.axvline(v, color=GREY, lw=0.8, ls=ls)
    ax.set_title("(a) Accuracy on the official test set", loc="left", fontsize=7.8)
    for r in rows:
        if r["run"] in lat:
            ms, fps = lat[r["run"]]
            bx.scatter(ms, 100 * r["accuracy"], s=22, color=B if r["track"] == "B" else A, zorder=3)
            bx.annotate(f"{r['label']}\n{fps:,.0f} fps", (ms, 100 * r["accuracy"]),
                        xytext=(7, 0), textcoords="offset points", fontsize=6.5, va="center")
    bx.axvline(1000 / 30, color=GREY, lw=0.8, ls="--")
    bx.set_xscale("log"); bx.set_xlim(0.3, 40)
    bx.set_xlabel("Median CPU latency per frame (ms, log), batch 1, 1 thread")
    bx.set_ylabel("Top-1 accuracy (%)"); bx.grid(alpha=0.25, lw=0.4)
    bx.set_title("(b) Accuracy versus latency", loc="left", fontsize=7.8)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIGURES / "paper_fig_acc_latency.pdf"); fig.savefig(FIGURES / "paper_fig_acc_latency.png", dpi=300)
    plt.close(fig)

    best_b = next((r for r in rows if r["track"] == "B"), None)
    # Figure 3 compares the best learned model with HOG + linear SVM: the same-resolution
    # (32 px) comparison used in the paper, not the best HOG model overall.
    best_a = next((r for r in rows if r["run"] == "hog_svm"), None)
    if best_b and best_a:
        short = ["Speed", "Derestr.", "Prohib.", "Priority", "Danger", "Mandat."]
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7))
        for ax, r, tag in [(axes[0], best_b, "(a)"), (axes[1], best_a, "(b)")]:
            M = np.array(r["family_confusion"]); R = M / M.sum(1, keepdims=True)
            ax.imshow(R, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for i in range(6):
                for j in range(6):
                    if M[i, j]:
                        ax.text(j, i, f"{M[i, j]:,}", ha="center", va="center", fontsize=6.6,
                                color="white" if R[i, j] > 0.55 else "#111")
            ax.set_xticks(range(6), short, rotation=35, ha="right"); ax.set_yticks(range(6), short)
            ax.set_xlabel("Predicted family"); ax.tick_params(length=0)
            ax.set_title(f"{tag} {r['label']}: {r['errors']:,} errors", fontsize=7.4, loc="left")
        axes[0].set_ylabel("True family")
        fig.tight_layout(w_pad=1.0)
        fig.savefig(FIGURES / "paper_fig_family.pdf"); fig.savefig(FIGURES / "paper_fig_family.png", dpi=300)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    rows = compute(a.split)
    if not rows:
        LOG.error("no predictions found for split=%s", a.split)
        return 1
    write_table(rows)
    figures(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
