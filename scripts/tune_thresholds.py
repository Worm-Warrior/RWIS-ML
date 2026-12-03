#!/usr/bin/env python3
"""Class-prior / threshold tuning to trade overall accuracy for minority recall.

The classifier's argmax prediction is biased toward the majority Dry class. By
scaling the predicted probabilities per class before argmax we can move the
operating point along the accuracy-vs-recall frontier. This script sweeps a
grid of class multipliers on the validation split and reports the frontier and
the macro-F1-optimal point.

    python scripts/tune_thresholds.py \
        --model model_output/final_hgb.joblib \
        --data-dir dataset/testing_features \
        --split val \
        --out scripts/threshold_frontier.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np

try:
    from feature_testing import dense, load_split, metrics
except ImportError:
    from scripts.feature_testing import dense, load_split, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/testing_features"))
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--out", type=Path, default=Path("scripts/threshold_frontier.csv"))
    parser.add_argument("--summary", type=Path, default=Path("scripts/threshold_summary.json"))
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--wet-grid", nargs="+", type=float,
                        default=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    parser.add_argument("--ice-grid", nargs="+", type=float,
                        default=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model, features = bundle["model"], bundle["features"]

    data, y = load_split(args.data_dir / f"{args.split}.csv", args.chunksize)
    proba = model.predict_proba(dense(data, features))
    print(f"Scored {len(y):,} rows", flush=True)

    base = metrics(y, proba.argmax(axis=1))
    rows = []
    best = None
    for wet in args.wet_grid:
        for ice in args.ice_grid:
            scaled = proba * np.array([1.0, wet, ice])
            pred = scaled.argmax(axis=1)
            m = metrics(y, pred)
            row = {"wet_mult": wet, "ice_mult": ice, **m}
            rows.append(row)
            if best is None or m["macro_f1"] > best["macro_f1"]:
                best = row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "split": args.split,
        "n_rows": int(len(y)),
        "argmax_baseline": base,
        "best_macro_f1": best,
    }
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"argmax   : macro_f1={base['macro_f1']:.4f} acc={base['acc']:.4f} ice={base['ice_recall']:.4f}", flush=True)
    print(f"best grid: macro_f1={best['macro_f1']:.4f} acc={best['acc']:.4f} ice={best['ice_recall']:.4f} "
          f"(wet x{best['wet_mult']}, ice x{best['ice_mult']})", flush=True)
    print(f"Wrote {args.out} and {args.summary}", flush=True)


if __name__ == "__main__":
    main()
