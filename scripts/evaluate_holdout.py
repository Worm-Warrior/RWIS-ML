#!/usr/bin/env python3
"""Score a frozen RWIS model on a held-out split.

Loads a joblib bundle written by `scripts/train_final_model.py` and evaluates it
on a split file (for example the cleaned 2026 data). Writes a metrics JSON with
overall, per-class, and sliced results, and optionally a per-row predictions
CSV.

Reference baselines are computed alongside the model so the report can compare
against them:

- majority: always predict the most common training class (Dry)
- rule: a simple physical rule using the current pavement temperature and
  precipitation (tfs0 <= 32 -> Ice/Snow; pcpn > 0 -> Wet; else Dry)

Example:

    python scripts/evaluate_holdout.py \
        --model model_output/final_hgb.joblib \
        --data dataset/testing_features_2026/rwis_2026_clean.csv \
        --out scripts/holdout_2026_metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, log_loss

try:
    from feature_testing import (
        LABEL_MAP,
        LABEL_NAMES,
        LOAD_COLS,
        NUMERIC_RAW,
        add_engineered_features,
        metrics,
    )
except ImportError:  # imported as scripts.evaluate_holdout
    from scripts.feature_testing import (
        LABEL_MAP,
        LABEL_NAMES,
        LOAD_COLS,
        NUMERIC_RAW,
        add_engineered_features,
        metrics,
    )


def load_target(
    path: Path, chunksize: int
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    """Load a split file for scoring, keeping metadata for slices."""
    feature_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    station_chunks: list[np.ndarray] = []
    usecols = LOAD_COLS + ["label", "station"]
    dtype = {c: "float32" for c in LOAD_COLS}

    for chunk in pd.read_csv(
        path, usecols=usecols, dtype=dtype, chunksize=chunksize, low_memory=False
    ):
        label_series = chunk.pop("label")
        y = label_series.map(LABEL_MAP)
        if y.isna().any():
            bad = sorted(label_series[y.isna()].astype(str).unique())
            raise ValueError(f"Unknown labels in {path}: {bad}")

        array = chunk[LOAD_COLS].to_numpy(dtype=np.float32, copy=True)
        for index, name in enumerate(LOAD_COLS):
            if name in NUMERIC_RAW:
                column = array[:, index]
                column[column == -99.0] = np.nan

        feature_chunks.append(array)
        label_chunks.append(y.to_numpy(dtype=np.int8))
        station_chunks.append(chunk["station"].to_numpy(dtype=object))

    stacked = np.vstack(feature_chunks)
    del feature_chunks
    data = {name: stacked[:, i] for i, name in enumerate(LOAD_COLS)}
    del stacked
    add_engineered_features(data)
    meta = {
        "station": np.concatenate(station_chunks),
        "month": data["obtime_month"].copy(),
        "tfs0_present": (~np.isnan(data["tfs0"])).astype(np.int8),
        "tfs0": data["tfs0"].copy(),
        "pcpn": data["pcpn"].copy(),
    }
    return data, np.concatenate(label_chunks), meta


def rule_predictions(meta: dict[str, np.ndarray]) -> np.ndarray:
    tfs0 = meta["tfs0"]
    pcpn = meta["pcpn"]
    pred = np.zeros(len(tfs0), dtype=np.int8)  # Dry
    wet = np.nan_to_num(pcpn, nan=0.0) > 0.0
    ice = np.nan_to_num(tfs0, nan=999.0) <= 32.0
    pred[wet] = 1
    pred[ice] = 2
    return pred


def slice_metrics(y_true, y_pred, mask, labels=(0, 1, 2)) -> dict:
    mask = np.asarray(mask)
    if mask.sum() == 0:
        return {"n": 0}
    m = metrics(y_true[mask], y_pred[mask])
    m["n"] = int(mask.sum())
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="Split CSV with a 'label' column.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--top-stations", type=int, default=15)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    features = bundle["features"]
    print(f"Loaded model with {len(features)} features", flush=True)

    data, y, meta = load_target(args.data, args.chunksize)
    print(f"Scoring {len(y):,} rows", flush=True)

    x = np.column_stack([data[f] for f in features])
    y_pred = model.predict(x)
    proba = model.predict_proba(x)

    overall = metrics(y, y_pred)
    cm = confusion_matrix(y, y_pred, labels=[0, 1, 2])

    result: dict = {
        "data": str(args.data),
        "n_rows": int(len(y)),
        "features": features,
        "overall": overall,
        "log_loss": float(log_loss(y, proba, labels=[0, 1, 2])),
        "confusion_matrix": cm.tolist(),
        "label_names": LABEL_NAMES,
        "baselines": {
            "majority": metrics(y, np.zeros_like(y)),
            "rule": metrics(y, rule_predictions(meta)),
        },
    }

    # Slices by month.
    months = sorted(int(m) for m in np.unique(meta["month"]) if not np.isnan(m))
    result["by_month"] = {
        str(m): slice_metrics(y, y_pred, meta["month"] == m) for m in months
    }

    # Slices by tfs0 availability.
    result["by_tfs0"] = {
        "present": slice_metrics(y, y_pred, meta["tfs0_present"] == 1),
        "missing": slice_metrics(y, y_pred, meta["tfs0_present"] == 0),
    }

    # Slices by station (top-k by row count).
    stations, counts = np.unique(meta["station"], return_counts=True)
    order = np.argsort(counts)[::-1][: args.top_stations]
    result["by_station"] = {
        str(stations[i]): slice_metrics(y, y_pred, meta["station"] == stations[i])
        for i in order
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"Wrote metrics to {args.out}", flush=True)
    print(
        "accuracy={acc:.4f} macro_f1={macro_f1:.4f} ice_recall={ice_recall:.4f}".format(
            **overall
        ),
        flush=True,
    )

    if args.save_predictions:
        frame = pd.DataFrame(
            {
                "station": meta["station"],
                "month": meta["month"].astype("int16"),
                "y_true": y,
                "y_pred": y_pred,
                "p_dry": proba[:, 0],
                "p_wet": proba[:, 1],
                "p_ice": proba[:, 2],
                "tfs0_present": meta["tfs0_present"],
            }
        )
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.save_predictions, index=False)
        print(f"Wrote predictions to {args.save_predictions}", flush=True)


if __name__ == "__main__":
    main()
