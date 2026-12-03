#!/usr/bin/env python3
"""Train and save the final RWIS road-condition model.

This is the deployment path. It is separate from the comparison harnesses
(`feature_testing.py`, `model_comparison.py`) which fixed training at
2015-2022. Here we can train on any year window and freeze the result to disk
with a metadata record so the exact model can be reloaded and scored later.

Example (train on everything through 2025):

    OMP_NUM_THREADS=8 python scripts/train_final_model.py \
        --data-dir dataset/testing_features \
        --feature-set hgb_simpler \
        --out model_output/final_hgb.joblib

The metadata JSON next to the model records the feature list, hyperparameters,
training window, git commit, and validation metrics.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

try:
    from feature_testing import (
        ALL_FEATURES,
        CORE,
        CYCLICAL,
        LABEL_MAP,
        dense,
        load_split,
        metrics,
    )
except ImportError:  # imported as scripts.train_final_model
    from scripts.feature_testing import (
        ALL_FEATURES,
        CORE,
        CYCLICAL,
        LABEL_MAP,
        dense,
        load_split,
        metrics,
    )

# Feature sets for the final model. Kept local so this script does not depend
# on model_comparison.py.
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

# The three on-disk splits that together cover 2015-2025.
SPLIT_FILES = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}


def git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def load_many(
    data_dir: Path, split_names: list[str], chunksize: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load and concatenate several split files into one feature/label set."""
    data_parts: list[dict[str, np.ndarray]] = []
    label_parts: list[np.ndarray] = []
    for name in split_names:
        path = data_dir / SPLIT_FILES[name]
        if not path.exists():
            raise FileNotFoundError(path)
        data, y = load_split(path, chunksize)
        data_parts.append(data)
        label_parts.append(y)

    if len(data_parts) == 1:
        return data_parts[0], label_parts[0]

    merged = {
        key: np.concatenate([part[key] for part in data_parts])
        for key in data_parts[0]
    }
    del data_parts
    labels = np.concatenate(label_parts)
    return merged, labels


def build_model(args: argparse.Namespace) -> HistGradientBoostingClassifier:
    class_weight = None if args.class_weight == "none" else args.class_weight
    return HistGradientBoostingClassifier(
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        min_samples_leaf=args.min_samples_leaf,
        l2_regularization=args.l2_regularization,
        early_stopping=False,
        random_state=args.random_state,
        class_weight=class_weight,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/testing_features"))
    parser.add_argument("--feature-set", default="hgb_simpler", choices=list(FEATURE_SETS))
    parser.add_argument("--features", nargs="*", default=None,
                        help="Explicit feature list; overrides --feature-set.")
    parser.add_argument("--train-splits", nargs="+", default=["train", "val", "test"],
                        choices=list(SPLIT_FILES),
                        help="Split files to concatenate for training.")
    parser.add_argument("--out", type=Path, default=Path("model_output/final_hgb.joblib"))
    parser.add_argument("--metadata", type=Path, default=None,
                        help="Defaults to <out>.json")
    parser.add_argument("--chunksize", type=int, default=1_000_000)

    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--max-leaf-nodes", type=int, default=31)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    parser.add_argument("--l2-regularization", type=float, default=0.0)
    parser.add_argument("--class-weight", default="none",
                        help="'none' or 'balanced'.")
    parser.add_argument("--random-state", type=int, default=0)
    args = parser.parse_args()

    features = args.features if args.features else FEATURE_SETS[args.feature_set]
    features = list(dict.fromkeys(features))
    print(f"Features ({len(features)}): {', '.join(features)}", flush=True)

    x_train, y_train = load_many(args.data_dir, args.train_splits, args.chunksize)
    print(f"Training rows: {len(y_train):,}", flush=True)

    model = build_model(args)
    print(f"Training: {model}", flush=True)
    started = time.time()
    model.fit(dense(x_train, features), y_train)
    fit_seconds = time.time() - started
    del x_train
    print(f"Fit: {fit_seconds:.1f}s", flush=True)

    # Validation metrics on the 2023-2024 split for the record. Skip this when
    # the validation split is part of training, since those metrics would be
    # in-sample and misleading.
    val_metrics = None
    val_is_training = "val" in args.train_splits
    val_path = args.data_dir / SPLIT_FILES["val"]
    if val_path.exists() and not val_is_training:
        x_val, y_val = load_split(val_path, args.chunksize)
        val_pred = model.predict(dense(x_val, features))
        val_metrics = metrics(y_val, val_pred)
        print(
            "Validation: "
            + " ".join(f"{k}={v:.4f}" for k, v in val_metrics.items()),
            flush=True,
        )
        del x_val

    import joblib

    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, args.out)
    print(f"Wrote model to {args.out}", flush=True)

    metadata = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "feature_set": args.feature_set,
        "features": features,
        "n_features": len(features),
        "train_splits": args.train_splits,
        "n_train_rows": int(len(y_train)),
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "max_iter": args.max_iter,
            "max_leaf_nodes": args.max_leaf_nodes,
            "min_samples_leaf": args.min_samples_leaf,
            "l2_regularization": args.l2_regularization,
            "class_weight": args.class_weight,
            "random_state": args.random_state,
        },
        "fit_seconds": fit_seconds,
        "validation_metrics": val_metrics,
        "validation_in_training": val_is_training,
    }
    metadata_path = args.metadata or args.out.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Wrote metadata to {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
