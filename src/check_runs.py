"""Fail with a clear message if a reported model is missing from the final results.

Checks that every expected run has test predictions, appears in results/eval_<split>.json
with the official number of test images, and (for pretrained runs) that the ImageNet
weights were really loaded rather than silently falling back to random initialisation.
"""
from __future__ import annotations

import argparse
import json
import sys

from .common import LOG, RESULTS
from .predictions import pred_path

OFFICIAL_TEST = 12630


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="test")
    ap.add_argument("--expect", nargs="+", required=True)
    a = ap.parse_args(argv)

    problems: list[str] = []
    ev_path = RESULTS / f"eval_{a.split}.json"
    ev = json.loads(ev_path.read_text()) if ev_path.exists() else {}
    if not ev:
        problems.append(f"{ev_path} is missing")
    for run in a.expect:
        if not pred_path(run, a.split).exists():
            problems.append(f"{run}: no {a.split} predictions")
            continue
        rec = ev.get("runs", {}).get(run)
        if rec is None:
            problems.append(f"{run}: missing from {ev_path.name}")
        elif a.split == "test" and rec.get("n") != OFFICIAL_TEST:
            problems.append(f"{run}: scored on {rec.get('n')} images, expected {OFFICIAL_TEST}")
        tr = RESULTS / f"train_{run}.json"
        if tr.exists():
            info = json.loads(tr.read_text())
            if info.get("config", {}).get("pretrained") and info.get("pretrained_weights_loaded") is False:
                problems.append(f"{run}: pretrained=true but ImageNet weights were NOT loaded")
    if problems:
        LOG.error("final result check FAILED:\n  - " + "\n  - ".join(problems))
        return 1
    LOG.info("final result check passed for: %s", ", ".join(a.expect))
    return 0


if __name__ == "__main__":
    sys.exit(main())
