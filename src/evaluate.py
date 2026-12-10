"""The shared evaluation harness. Every model is scored here and nowhere else.

What this adds beyond a plain accuracy print:

  bootstrap CIs   1000 resamples of the test predictions, so "98.7 vs 96.4"
                  becomes a gap with an interval around it.
  McNemar         both models see the identical test set, so the paired
                  correct/incorrect table is exactly the right test for RQ1.
                  Reported as an exact binomial test on the discordant pairs.
  family analysis a 6x6 sub-family confusion matrix plus the fraction of errors
                  that stay inside a visually confusable family -- one number
                  that answers RQ2.

Test-set discipline: every evaluation on the test split is appended to
results/test_evaluation_log.jsonl, and a repeat evaluation of the same run is
refused without --force. That makes "the test set is evaluated once per model
family" an auditable claim rather than a promise.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from scipy.stats import binomtest

from .classes import CLASS_NAMES, CLASS_TO_FAMILY, FAMILY_NAMES, NUM_CLASSES
from .common import LOG, RESULTS, save_json
from .predictions import available_runs, load_predictions

TEST_LOG = RESULTS / "test_evaluation_log.jsonl"


# ------------------------------------------------------------------ metrics

def core_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(NUM_CLASSES), zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": [
            {
                "class_id": i,
                "name": CLASS_NAMES[i],
                "family": FAMILY_NAMES[CLASS_TO_FAMILY[i]],
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in range(NUM_CLASSES)
        ],
    }


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 1337, alpha: float = 0.05
) -> dict:
    """Percentile bootstrap over test instances for accuracy and macro-F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = np.empty(n_boot)
    f1s = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        accs[b] = (yt == yp).mean()
        f1s[b] = f1_score(yt, yp, average="macro", zero_division=0)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "n_boot": n_boot,
        "accuracy_ci": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
        "macro_f1_ci": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))],
        "accuracy_se": float(accs.std(ddof=1)),
        "macro_f1_se": float(f1s.std(ddof=1)),
    }


def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
            name_a: str = "A", name_b: str = "B") -> dict:
    """Exact McNemar test on the discordant pairs.

    Only the cases where the two models disagree carry information; the exact
    binomial test is preferred over the chi-square approximation because the
    discordant count can be small when both models are strong.
    """
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    n10 = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n_disc = n01 + n10
    p = float(binomtest(n01, n_disc, 0.5).pvalue) if n_disc else 1.0
    return {
        "model_a": name_a,
        "model_b": name_b,
        "both_correct": int(np.sum(a_ok & b_ok)),
        "both_wrong": int(np.sum(~a_ok & ~b_ok)),
        "a_correct_b_wrong": n01,
        "a_wrong_b_correct": n10,
        "n_discordant": n_disc,
        "p_value": p,
        "significant_at_0.05": bool(p < 0.05),
        "accuracy_a": float(a_ok.mean()),
        "accuracy_b": float(b_ok.mean()),
        "accuracy_delta_b_minus_a": float(b_ok.mean() - a_ok.mean()),
    }


def family_analysis(y_true: np.ndarray, y_pred: np.ndarray, top_k: int = 15) -> dict:
    """RQ2: do errors concentrate inside visually confusable sub-families?"""
    fam_true = np.array([CLASS_TO_FAMILY[int(c)] for c in y_true])
    fam_pred = np.array([CLASS_TO_FAMILY[int(c)] for c in y_pred])

    errors = y_true != y_pred
    n_err = int(errors.sum())
    within = int(np.sum(errors & (fam_true == fam_pred)))

    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [
        {
            "true_id": int(i), "true": CLASS_NAMES[i],
            "pred_id": int(j), "pred": CLASS_NAMES[j],
            "count": int(off[i, j]),
            "same_family": CLASS_TO_FAMILY[int(i)] == CLASS_TO_FAMILY[int(j)],
            "share_of_errors": float(off[i, j] / n_err) if n_err else 0.0,
        }
        for i, j in zip(*np.nonzero(off))
    ]
    pairs.sort(key=lambda d: -d["count"])

    fam_cm = confusion_matrix(fam_true, fam_pred, labels=range(len(FAMILY_NAMES)))
    per_family = []
    for fi, fname in enumerate(FAMILY_NAMES):
        m = fam_true == fi
        per_family.append({
            "family": fname,
            "support": int(m.sum()),
            "accuracy": float((y_true[m] == y_pred[m]).mean()) if m.any() else None,
            "errors": int(np.sum(errors & m)),
            "errors_staying_in_family": int(np.sum(errors & m & (fam_pred == fi))),
        })

    return {
        "n_errors": n_err,
        "errors_within_family": within,
        "fraction_of_errors_within_family": float(within / n_err) if n_err else 0.0,
        "family_confusion_matrix": fam_cm.tolist(),
        "family_names": FAMILY_NAMES,
        "per_family": per_family,
        "top_confusions": pairs[:top_k],
        "speed_limit_submatrix": {
            "class_ids": [0, 1, 2, 3, 4, 5, 7, 8],
            "matrix": cm[np.ix_([0, 1, 2, 3, 4, 5, 7, 8], [0, 1, 2, 3, 4, 5, 7, 8])].tolist(),
        },
    }


# ------------------------------------------------------------------ test lock

def _log_test_evaluation(run: str, acc: float) -> None:
    rec = {"run": run, "accuracy": acc, "timestamp": datetime.now(timezone.utc).isoformat()}
    with TEST_LOG.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _previous_test_evaluations(run: str) -> list[dict]:
    if not TEST_LOG.exists():
        return []
    out = []
    for line in TEST_LOG.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("run") == run:
            out.append(rec)
    return out


# ------------------------------------------------------------------ driver

def evaluate_run(run: str, split: str, n_boot: int = 1000, seed: int = 1337,
                 force: bool = False) -> dict:
    prev = _previous_test_evaluations(run) if split == "test" else []
    if prev and not force:
        raise SystemExit(
            f"\nREFUSING to re-evaluate '{run}' on the test set.\n"
            f"It was already evaluated {len(prev)} time(s), most recently at "
            f"{prev[-1]['timestamp']} (accuracy {prev[-1]['accuracy']:.4f}).\n"
            "The protocol is one test evaluation per model family. Tune on the\n"
            "validation split. Pass --force only if you genuinely need to repeat it,\n"
            "and disclose the repeat in the report.\n"
        )

    d = load_predictions(run, split)
    yt, yp = d["y_true"], d["y_pred"]
    res = {
        "run": run,
        "split": split,
        **core_metrics(yt, yp),
        "bootstrap": bootstrap_ci(yt, yp, n_boot=n_boot, seed=seed),
        "family_analysis": family_analysis(yt, yp),
        "confusion_matrix": confusion_matrix(yt, yp, labels=range(NUM_CLASSES)).tolist(),
    }
    if "meta" in d:
        res["prediction_meta"] = d["meta"]
    if split == "test":
        _log_test_evaluation(run, res["accuracy"])
    LOG.info("%s [%s]: acc %.4f (95%% CI %.4f-%.4f)  macroF1 %.4f  errors-in-family %.1f%%",
             run, split, res["accuracy"], *res["bootstrap"]["accuracy_ci"],
             res["macro_f1"], 100 * res["family_analysis"]["fraction_of_errors_within_family"])
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="run names; default = all available")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--compare", nargs=2, action="append", default=None,
                    metavar=("A", "B"), help="pairwise McNemar; repeatable")
    ap.add_argument("--compare-all", action="store_true", help="McNemar for every pair")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--force", action="store_true", help="allow repeat test evaluation")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    runs = a.runs or available_runs(a.split)
    if not runs:
        LOG.error("no predictions found for split=%s. Train a model first.", a.split)
        return 1
    LOG.info("evaluating %d run(s) on %s: %s", len(runs), a.split, ", ".join(runs))

    report: dict = {"split": a.split, "runs": {}, "comparisons": [], "summary": []}
    preds: dict[str, dict] = {}
    for r in runs:
        report["runs"][r] = evaluate_run(r, a.split, a.n_boot, a.seed, a.force)
        preds[r] = load_predictions(r, a.split)

    pairs = list(a.compare or [])
    if a.compare_all:
        pairs += [[x, y] for i, x in enumerate(runs) for y in runs[i + 1:]]
    seen = set()
    for x, y in pairs:
        key = tuple(sorted((x, y)))
        if key in seen or x not in preds or y not in preds:
            continue
        seen.add(key)
        if not np.array_equal(preds[x]["y_true"], preds[y]["y_true"]):
            LOG.warning("skipping McNemar for %s vs %s: different ground-truth ordering", x, y)
            continue
        m = mcnemar(preds[x]["y_true"], preds[x]["y_pred"], preds[y]["y_pred"], x, y)
        report["comparisons"].append(m)
        LOG.info("McNemar %s vs %s: delta %+.4f, discordant %d, p=%.3g",
                 x, y, m["accuracy_delta_b_minus_a"], m["n_discordant"], m["p_value"])

    report["summary"] = sorted(
        (
            {
                "run": r,
                "accuracy": report["runs"][r]["accuracy"],
                "accuracy_ci": report["runs"][r]["bootstrap"]["accuracy_ci"],
                "macro_f1": report["runs"][r]["macro_f1"],
                "balanced_accuracy": report["runs"][r]["balanced_accuracy"],
                "errors_within_family": report["runs"][r]["family_analysis"][
                    "fraction_of_errors_within_family"],
            }
            for r in runs
        ),
        key=lambda d: -d["accuracy"],
    )

    out = Path(a.out) if a.out else RESULTS / f"eval_{a.split}.json"
    save_json(report, out)

    print(f"\n=== {a.split} results ===")
    print(f"{'run':28s} {'acc':>8s} {'95% CI':>18s} {'macroF1':>9s} {'in-fam err':>11s}")
    for s in report["summary"]:
        ci = f"[{s['accuracy_ci'][0]:.4f},{s['accuracy_ci'][1]:.4f}]"
        print(f"{s['run']:28s} {s['accuracy']:8.4f} {ci:>18s} "
              f"{s['macro_f1']:9.4f} {s['errors_within_family']:10.1%}")
    if report["comparisons"]:
        print("\n=== McNemar ===")
        for m in report["comparisons"]:
            print(f"{m['model_a']:>20s} vs {m['model_b']:<20s} "
                  f"delta={m['accuracy_delta_b_minus_a']:+.4f}  "
                  f"discordant={m['n_discordant']:5d}  p={m['p_value']:.3g}"
                  f"{'  *' if m['significant_at_0.05'] else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
