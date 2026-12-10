"""Assemble every table in the report from results/*.json.

Writes results/report_tables.md. Paste the tables straight into the report, or
read the numbers off them -- either way they cannot disagree with the figures,
because both are generated from the same JSON files.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .classes import PUBLISHED_BASELINES
from .common import LOG, RESULTS, load_json


def _fmt_pct(x: float | None, nd: int = 2) -> str:
    return "--" if x is None else f"{100 * x:.{nd}f}"


def table_main(ev: dict, latency: dict | None, train_meta: dict) -> str:
    lat = {r["run"]: r for r in (latency or {}).get("results", [])}
    lines = [
        "### Table 1. Accuracy, macro-F1 and CPU latency under the shared protocol",
        "",
        "| Model | Representation | Top-1 (%) | 95% CI | Macro-F1 (%) | Bal. acc (%) | Median ms | p95 ms | fps |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in ev["summary"]:
        run = s["run"]
        meta = train_meta.get(run, {})
        track = meta.get("track") or ev["runs"][run].get("prediction_meta", {}).get("track", "")
        rep = "HOG" + (" + colour hist." if meta.get("config", {}).get("color_hist") else "") \
            if track == "classical" else meta.get("config", {}).get("arch", "learned")
        l = lat.get(run)
        ci = f"[{_fmt_pct(s['accuracy_ci'][0])}, {_fmt_pct(s['accuracy_ci'][1])}]"
        lines.append(
            f"| {run} | {rep} | {_fmt_pct(s['accuracy'])} | {ci} | "
            f"{_fmt_pct(s['macro_f1'])} | {_fmt_pct(s['balanced_accuracy'])} | "
            f"{l['end_to_end']['median_ms']:.2f} | {l['end_to_end']['p95_ms']:.2f} | "
            f"{l['end_to_end']['fps_from_median']:.1f} |"
            if l else
            f"| {run} | {rep} | {_fmt_pct(s['accuracy'])} | {ci} | "
            f"{_fmt_pct(s['macro_f1'])} | {_fmt_pct(s['balanced_accuracy'])} | -- | -- | -- |"
        )
    lines += ["", "Published reference points:", ""]
    for k, v in PUBLISHED_BASELINES.items():
        lines.append(f"- {k}: {v:.2f}%")
    lines += ["", "Latency: batch size 1, single thread, full pipeline from file to class index.", ""]
    return "\n".join(lines)


def table_mcnemar(ev: dict) -> str:
    if not ev.get("comparisons"):
        return ""
    lines = [
        "### Table 2. Paired significance tests (exact McNemar, identical test set)",
        "",
        "| Model A | Model B | Acc A (%) | Acc B (%) | B-A | A ok / B wrong | A wrong / B ok | n discordant | p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in ev["comparisons"]:
        star = " *" if m["significant_at_0.05"] else ""
        lines.append(
            f"| {m['model_a']} | {m['model_b']} | {_fmt_pct(m['accuracy_a'])} | "
            f"{_fmt_pct(m['accuracy_b'])} | {100*m['accuracy_delta_b_minus_a']:+.2f} | "
            f"{m['a_correct_b_wrong']} | {m['a_wrong_b_correct']} | {m['n_discordant']} | "
            f"{m['p_value']:.3g}{star} |"
        )
    lines += ["", "`*` significant at alpha = 0.05.", ""]
    return "\n".join(lines)


def table_family(ev: dict) -> str:
    lines = [
        "### Table 3. Error locality by sub-family (RQ2)",
        "",
        "| Model | Errors | Inside true family | Share inside family (%) | Worst family | Worst family acc (%) |",
        "|---|---|---|---|---|---|",
    ]
    for s in ev["summary"]:
        fa = ev["runs"][s["run"]]["family_analysis"]
        fams = [f for f in fa["per_family"] if f["accuracy"] is not None]
        worst = min(fams, key=lambda f: f["accuracy"]) if fams else None
        lines.append(
            f"| {s['run']} | {fa['n_errors']} | {fa['errors_within_family']} | "
            f"{100*fa['fraction_of_errors_within_family']:.1f} | "
            f"{worst['family'] if worst else '--'} | {_fmt_pct(worst['accuracy']) if worst else '--'} |"
        )
    return "\n".join(lines) + "\n"


def table_top_confusions(ev: dict, run: str | None = None, k: int = 10) -> str:
    if not ev["summary"]:
        return ""
    run = run or ev["summary"][0]["run"]
    fa = ev["runs"][run]["family_analysis"]
    lines = [
        f"### Table 4. Most frequent confusions, {run}",
        "",
        "| True class | Predicted class | Count | Share of errors (%) | Same family |",
        "|---|---|---|---|---|",
    ]
    for c in fa["top_confusions"][:k]:
        lines.append(
            f"| {c['true_id']} {c['true']} | {c['pred_id']} {c['pred']} | {c['count']} | "
            f"{100*c['share_of_errors']:.1f} | {'yes' if c['same_family'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def table_ablations() -> str:
    p = RESULTS / "ablations.json"
    if not p.exists():
        return ""
    ab = load_json(p)
    lines = ["### Table 5. Ablations (validation split)", "",
             "| Factor | Setting | Val top-1 (%) | Val macro-F1 (%) |", "|---|---|---|---|"]
    for r in ab.get("resolution", []):
        lines.append(f"| Input resolution | {r['image_size']} px | {_fmt_pct(r['val_accuracy'])} | "
                     f"{_fmt_pct(r['val_macro_f1'])} |")
    for k, v in ab.items():
        if isinstance(v, dict) and "val_accuracy" in v:
            lines.append(f"| {k.replace('_', ' ')} | {v.get('overrides')} | "
                         f"{_fmt_pct(v['val_accuracy'])} | {_fmt_pct(v['val_macro_f1'])} |")
    if "leakage_inflation" in ab:
        li = ab["leakage_inflation"]
        lines += [
            "", f"**Split leakage.** Random (image-level) splitting reports "
                f"{_fmt_pct(li['random_split_val_accuracy'])}% validation accuracy against "
                f"{_fmt_pct(li['track_aware_val_accuracy'])}% for the track-aware split: an "
                f"inflation of {100*li['inflation']:+.2f} points attributable to near-duplicate "
                "frames of the same physical sign appearing on both sides of the split.", "",
        ]
    return "\n".join(lines) + "\n"


def table_dataset() -> str:
    p = RESULTS / "data_verification.json"
    if not p.exists():
        return ""
    v = load_json(p)
    return "\n".join([
        "### Table 0. Dataset integrity",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Training images | {v['n_train']} (official {v['official_train']}) |",
        f"| Test images | {v['n_test']} (official {v['official_test']}) |",
        f"| Classes | {v['n_classes_train']} |",
        f"| Distinct training tracks | {v['n_train_tracks']} |",
        f"| Per-class count range | {v['class_count_min']}-{v['class_count_max']} "
        f"({v['imbalance_ratio']}:1) |",
        f"| ROI annotation coverage | train {v['train_roi_coverage']:.1%}, "
        f"test {v['test_roi_coverage']:.1%} |",
        f"| Checks passed | {v['ok']} |",
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    evp = RESULTS / f"eval_{a.split}.json"
    if not evp.exists():
        LOG.error("missing %s -- run src.evaluate first", evp.name)
        return 1
    ev = load_json(evp)
    latency = load_json(RESULTS / "latency.json") if (RESULTS / "latency.json").exists() else None
    train_meta = {}
    for p in RESULTS.glob("train_*.json"):
        r = load_json(p)
        train_meta[r["run"]] = r

    env = next(iter(train_meta.values()), {}).get("environment", {})
    parts = [
        f"# GTSRB results tables ({a.split} split)",
        "",
        "Generated by `python -m src.report`. Every number comes from `results/*.json`;",
        "nothing here is typed by hand.",
        "",
        table_dataset(),
        table_main(ev, latency, train_meta),
        table_mcnemar(ev),
        table_family(ev),
        table_top_confusions(ev),
        table_ablations(),
        "### Environment",
        "",
        "| Component | Version |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in env.items() if v],
        "",
    ]
    out = Path(a.out) if a.out else RESULTS / "report_tables.md"
    out.write_text("\n".join(parts))
    LOG.info("wrote %s", out)
    print(out.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
