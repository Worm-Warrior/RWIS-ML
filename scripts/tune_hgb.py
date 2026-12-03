#!/usr/bin/env python3
"""Random-search hyperparameter tuning for the final HGB model.

Two modes:

  search  Draw a random set of HGB configurations, fit each on a random
          subsample of the training split for speed, evaluate on the full
          2023-2024 validation split, and checkpoint results to CSV. Selection
          is by validation macro-F1.

  refit   Take the top-N configurations from the search CSV, refit each on the
          full training split (no subsampling), evaluate on validation, and
          write a second CSV. This is the reported, full-data result.

Selecting on macro-F1 rather than accuracy is deliberate: accuracy is dominated
by the Dry class, and the project cares about Wet and Ice/Snow detection.

Example:

    python scripts/tune_hgb.py search --n-configs 24 --subsample 5000000
    python scripts/tune_hgb.py refit --top 3
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

try:
    from feature_testing import CORE, CYCLICAL, ALL_FEATURES, dense, load_split, metrics
except ImportError:
    from scripts.feature_testing import (
        CORE,
        CYCLICAL,
        ALL_FEATURES,
        dense,
        load_split,
        metrics,
    )

HGB_SELECTED = [
    "tmpf", "dwpf", "drct", "sknt", "gust", "relh", "tfs0",
    "longitude", "latitude",
    "hour_sin", "hour_cos", "month_sin",
    "doy_sin", "doy_cos",
    "obtime_month", "obtime_hour",
    "pcpn", "tfs1",
]
FEATURE_SETS = {
    "core": list(CORE),
    "weather_time": list(CORE) + list(CYCLICAL),
    "hgb_simpler": [f for f in HGB_SELECTED if f != "tfs1"],
    "hgb_selected": list(HGB_SELECTED),
    "all_candidates": list(ALL_FEATURES),
}

RESULT_COLUMNS = [
    "config_id",
    "feature_set",
    "n_features",
    "learning_rate",
    "max_iter",
    "max_leaf_nodes",
    "min_samples_leaf",
    "l2_regularization",
    "class_weight",
    "subsample_rows",
    "val_acc",
    "val_bal_acc",
    "val_macro_f1",
    "val_ice_recall",
    "val_wet_recall",
    "val_dry_recall",
    "fit_seconds",
]

BOUNDS = {
    "learning_rate": [0.05, 0.08, 0.1, 0.15, 0.2],
    "max_iter": [100, 200, 300, 500],
    "max_leaf_nodes": [15, 31, 63, 127],
    "min_samples_leaf": [20, 50, 100, 200],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    "class_weight": ["none", "balanced"],
}


def sample_config(rng: random.Random, feature_set: str) -> dict:
    cfg = {key: rng.choice(values) for key, values in BOUNDS.items()}
    cfg["feature_set"] = feature_set
    return cfg


def build(cfg: dict, random_state: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=cfg["learning_rate"],
        max_iter=cfg["max_iter"],
        max_leaf_nodes=cfg["max_leaf_nodes"],
        min_samples_leaf=cfg["min_samples_leaf"],
        l2_regularization=cfg["l2_regularization"],
        class_weight=None if cfg["class_weight"] == "none" else cfg["class_weight"],
        early_stopping=False,
        random_state=random_state,
    )


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def save_results(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in RESULT_COLUMNS})


def evaluate(model, data, y, features) -> dict:
    pred = model.predict(dense(data, features))
    return metrics(y, pred)


def run_search(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    rows = load_results(args.output)
    done = {int(r["config_id"]) for r in rows if r.get("config_id")}

    print("Loading training split ...", flush=True)
    x_train, y_train = load_split(args.data_dir / "train.csv", args.chunksize)

    sample_idx = None
    if args.subsample and args.subsample < len(y_train):
        sample_idx = np.random.default_rng(args.seed).choice(
            len(y_train), size=args.subsample, replace=False
        )

    print("Loading validation split ...", flush=True)
    x_val, y_val = load_split(args.data_dir / "val.csv", args.chunksize)

    next_id = max(done) + 1 if done else 0
    for step in range(args.n_configs):
        feature_set = args.feature_set or rng.choice(list(FEATURE_SETS))
        features = FEATURE_SETS[feature_set]
        cfg = sample_config(rng, feature_set)
        config_id = next_id + step
        if config_id in done:
            continue

        x_sub = dense(x_train, features)
        y_sub = y_train
        if sample_idx is not None:
            x_sub = x_sub[sample_idx]
            y_sub = y_train[sample_idx]

        model = build(cfg, args.seed)
        started = time.time()
        model.fit(x_sub, y_sub)
        fit_seconds = time.time() - started
        del x_sub

        m = evaluate(model, x_val, y_val, features)
        row = {
            "config_id": config_id,
            "feature_set": feature_set,
            "n_features": len(features),
            **{k: cfg[k] for k in BOUNDS},
            "subsample_rows": len(y_sub),
            "val_acc": m["acc"],
            "val_bal_acc": m["bal_acc"],
            "val_macro_f1": m["macro_f1"],
            "val_ice_recall": m["ice_recall"],
            "val_wet_recall": m["wet_recall"],
            "val_dry_recall": m["dry_recall"],
            "fit_seconds": fit_seconds,
        }
        rows.append(row)
        save_results(rows, args.output)
        print(
            f"[{config_id}] {feature_set} lr={cfg['learning_rate']} "
            f"iter={cfg['max_iter']} leaf={cfg['max_leaf_nodes']} "
            f"cw={cfg['class_weight']} -> val_macro_f1={m['macro_f1']:.4f} "
            f"acc={m['acc']:.4f} ice={m['ice_recall']:.4f} "
            f"({fit_seconds:.1f}s)",
            flush=True,
        )

    print(f"Wrote {args.output}", flush=True)


def run_refit(args: argparse.Namespace) -> None:
    rows = load_results(args.search_csv)
    if not rows:
        raise SystemExit(f"No rows in {args.search_csv}")
    ranked = sorted(rows, key=lambda r: float(r["val_macro_f1"]), reverse=True)[: args.top]

    print("Loading training split ...", flush=True)
    x_train, y_train = load_split(args.data_dir / "train.csv", args.chunksize)
    print("Loading validation split ...", flush=True)
    x_val, y_val = load_split(args.data_dir / "val.csv", args.chunksize)

    out_rows = []
    for rank, row in enumerate(ranked, start=1):
        feature_set = row["feature_set"]
        features = FEATURE_SETS[feature_set]
        cfg = {
            "learning_rate": float(row["learning_rate"]),
            "max_iter": int(float(row["max_iter"])),
            "max_leaf_nodes": int(float(row["max_leaf_nodes"])),
            "min_samples_leaf": int(float(row["min_samples_leaf"])),
            "l2_regularization": float(row["l2_regularization"]),
            "class_weight": row["class_weight"],
        }
        model = build(cfg, args.seed)
        started = time.time()
        model.fit(dense(x_train, features), y_train)
        fit_seconds = time.time() - started
        m = evaluate(model, x_val, y_val, features)
        out = {
            "rank": rank,
            "source_config_id": row["config_id"],
            "feature_set": feature_set,
            "n_features": len(features),
            **cfg,
            "full_train_rows": len(y_train),
            "val_acc": m["acc"],
            "val_bal_acc": m["bal_acc"],
            "val_macro_f1": m["macro_f1"],
            "val_ice_recall": m["ice_recall"],
            "val_wet_recall": m["wet_recall"],
            "val_dry_recall": m["dry_recall"],
            "fit_seconds": fit_seconds,
        }
        out_rows.append(out)
        print(
            f"[refit {rank}] {feature_set} -> val_macro_f1={m['macro_f1']:.4f} "
            f"acc={m['acc']:.4f} ice={m['ice_recall']:.4f} ({fit_seconds:.1f}s)",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "rank", "source_config_id", "feature_set", "n_features",
        "learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf",
        "l2_regularization", "class_weight", "full_train_rows",
        "val_acc", "val_bal_acc", "val_macro_f1", "val_ice_recall",
        "val_wet_recall", "val_dry_recall", "fit_seconds",
    ]
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)
    print(f"Wrote {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/testing_features"))
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    sub = parser.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("search")
    s.add_argument("--n-configs", type=int, default=24)
    s.add_argument("--subsample", type=int, default=5_000_000,
                   help="Training rows per config; 0 uses the full split.")
    s.add_argument("--feature-set", default=None, choices=list(FEATURE_SETS))
    s.add_argument("--output", type=Path, default=Path("scripts/hgb_tuning.csv"))
    s.set_defaults(func=run_search)

    r = sub.add_parser("refit")
    r.add_argument("--search-csv", type=Path, default=Path("scripts/hgb_tuning.csv"))
    r.add_argument("--top", type=int, default=3)
    r.add_argument("--output", type=Path, default=Path("scripts/hgb_tuning_refit.csv"))
    r.set_defaults(func=run_refit)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
