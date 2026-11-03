#!/usr/bin/env python3
"""Feature ablation sweep for the RWIS road-condition model.

The script trains one model per feature configuration on the combined
2015-2022 training split, selects features on the 2023-2024 validation split,
and reports the 2025 test split as held-out confirmation.

Results are checkpointed to CSV after every fit, so an interrupted sweep can
be resumed by simply running the script again. The human-readable report is
written to scripts/feature_testing.md.

Example:
    OMP_NUM_THREADS=8 python scripts/feature_testing.py \
        --data-dir dataset/testing_features
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------

LABEL_MAP = {"Dry": 0, "Wet": 1, "Ice/Snow": 2}
LABEL_NAMES = ["Dry", "Wet", "Ice/Snow"]

# Features that form the compact baseline.
CORE = ["tmpf", "dwpf", "drct", "sknt", "gust", "relh", "tfs0"]

# Raw columns tested one at a time against the core.
RAW_SINGLE = [
    "tfs1",
    "tfs2",
    "tfs3",
    "subf",
    "pcpn",
    "vsby",
    "feel",
    "latitude",
    "longitude",
    "obtime_month",
    "obtime_hour",
    "obtime_minute",
]

# Small engineered features tested one at a time against the core.
ENGINEERED_SINGLE = [
    "dewpoint_depression",
    "freezing_flag",
]

# Cyclical time features are tested as a group.
CYCLICAL = [
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
]

TIME_PARTS = ["obtime_month", "obtime_day", "obtime_hour", "obtime_minute"]

# Every raw numeric column that is loaded from disk.
NUMERIC_RAW = [
    "tmpf",
    "dwpf",
    "drct",
    "sknt",
    "gust",
    "relh",
    "tfs0",
    "tfs1",
    "tfs2",
    "tfs3",
    "subf",
    "pcpn",
    "vsby",
    "feel",
    "longitude",
    "latitude",
]

LOAD_COLS = NUMERIC_RAW + TIME_PARTS
ALL_FEATURES = CORE + RAW_SINGLE + ENGINEERED_SINGLE + CYCLICAL

# Columns that are deliberately never used as model inputs.
DROPPED_BY_DESIGN = [
    "label",
    "station",
    "obtime",
    "obtime_year",
    "tfs0_text",
    "tfs1_text",
    "tfs2_text",
    "tfs3_text",
]

RESULT_COLUMNS = [
    "config",
    "stage",
    "features",
    "n_features",
    "status",
    "val_acc",
    "val_bal_acc",
    "val_macro_f1",
    "val_ice_recall",
    "val_wet_recall",
    "val_dry_recall",
    "test_acc",
    "test_bal_acc",
    "test_macro_f1",
    "test_ice_recall",
    "test_wet_recall",
    "test_dry_recall",
    "delta_val_acc",
    "delta_test_acc",
    "min_test_coverage_pct",
    "fit_seconds",
    "test_confusion_matrix",
    "notes",
]

GENERATED_MARKER = "<!-- GENERATED-FEATURE-TESTING -->"
LEGACY_MARKER = "<!-- LEGACY-PERYEAR -->"


# ---------------------------------------------------------------------------
# Loading and feature engineering
# ---------------------------------------------------------------------------


def load_split(path: Path, chunksize: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Read one split as float32 arrays, sanitising the -99 sentinel.

    Reading the whole CSV in one pandas call peaks above available memory for
    the 22M-row training file. Reading in chunks and stacking float32 arrays
    keeps the peak around 3-4 GB during loading.
    """
    if not path.exists():
        raise FileNotFoundError(path)

    chunks: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    usecols = LOAD_COLS + ["label"]
    dtype = {c: "float32" for c in LOAD_COLS}

    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtype,
        chunksize=chunksize,
        low_memory=False,
    ):
        label_series = chunk.pop("label")
        y = label_series.map(LABEL_MAP)
        if y.isna().any():
            bad = sorted(label_series[y.isna()].astype(str).unique())
            raise ValueError(f"Unknown labels in {path}: {bad}")

        array = chunk[LOAD_COLS].to_numpy(dtype=np.float32, copy=True)

        # Sanitise every raw numeric column. The 2015 file still contains
        # literal -99 values for tfs1-tfs3 and subf because the old
        # --keep-all-columns workflow only replaced the core columns.
        for column_index, column_name in enumerate(LOAD_COLS):
            if column_name in NUMERIC_RAW:
                column = array[:, column_index]
                column[column == -99.0] = np.nan

        chunks.append(array)
        labels.append(y.to_numpy(dtype=np.int8))

    stacked = np.vstack(chunks)
    del chunks
    y = np.concatenate(labels)

    data = {name: stacked[:, index] for index, name in enumerate(LOAD_COLS)}
    del stacked
    add_engineered_features(data)

    return data, y


def add_engineered_features(data: dict[str, np.ndarray]) -> None:
    """Add the small engineered feature set in place."""
    tmpf = data["tmpf"]
    dwpf = data["dwpf"]
    tfs0 = data["tfs0"]

    data["dewpoint_depression"] = (tmpf - dwpf).astype(np.float32)

    freezing = np.full(tfs0.shape, np.nan, dtype=np.float32)
    valid = ~np.isnan(tfs0)
    freezing[valid] = (tfs0[valid] <= 32.0).astype(np.float32)
    data["freezing_flag"] = freezing

    hour = data["obtime_hour"]
    month = data["obtime_month"]
    day = data["obtime_day"]

    two_pi = np.float32(2.0 * np.pi)
    data["hour_sin"] = np.sin(two_pi * hour / 24.0).astype(np.float32)
    data["hour_cos"] = np.cos(two_pi * hour / 24.0).astype(np.float32)
    data["month_sin"] = np.sin(two_pi * month / 12.0).astype(np.float32)
    data["month_cos"] = np.cos(two_pi * month / 12.0).astype(np.float32)

    # Day-of-year from month/day using a non-leap calendar. The one-day error
    # in leap years is irrelevant for a smooth seasonal encoding.
    month_start = np.array(
        [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334],
        dtype=np.float32,
    )
    month_index = np.clip(month.astype(np.int16) - 1, 0, 11)
    day_of_year = month_start[month_index] + day
    data["doy_sin"] = np.sin(two_pi * day_of_year / 365.25).astype(np.float32)
    data["doy_cos"] = np.cos(two_pi * day_of_year / 365.25).astype(np.float32)


def coverage_frame(splits: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Percent of non-missing values for every feature in every split."""
    rows = []
    for feature in ALL_FEATURES:
        row = {"feature": feature}
        if feature in CORE:
            row["role"] = "core"
        elif feature in RAW_SINGLE:
            row["role"] = "raw candidate"
        else:
            row["role"] = "engineered"
        for split_name, data in splits.items():
            row[f"{split_name}_coverage_pct"] = round(
                float(np.mean(~np.isnan(data[feature]))) * 100.0, 2
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    recalls = recall_score(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "dry_recall": float(recalls[0]),
        "wet_recall": float(recalls[1]),
        "ice_recall": float(recalls[2]),
    }


def dense(matrix: np.ndarray, feature_columns: list[str]) -> np.ndarray:
    """Build the float32 feature matrix for one configuration."""
    return np.column_stack([matrix[column] for column in feature_columns])


def run_configuration(
    name: str,
    stage: str,
    features: list[str],
    ctx: dict,
    notes: str = "",
) -> dict:
    """Fit and evaluate one feature configuration, checkpointing the result."""
    results: dict[str, dict] = ctx["results"]
    results_path: Path = ctx["results_path"]

    if name in results and not ctx["force"]:
        print(f"[cached] {name}", flush=True)
        _write_markdown(ctx)
        return results[name]

    features = list(dict.fromkeys(features))

    # A feature that is entirely absent from the test year cannot help the
    # 2025 evaluation. Record that fact instead of spending a fit on it.
    test_coverage = {
        feature: float(np.mean(~np.isnan(ctx["splits"]["test"][feature])))
        for feature in features
    }
    min_test_coverage = min(test_coverage.values()) * 100.0

    if min_test_coverage == 0.0 and stage == "stage1_add_one_in" and name != "core":
        missing = [f for f, cov in test_coverage.items() if cov == 0.0]
        row = {
            "config": name,
            "stage": stage,
            "features": ";".join(features),
            "n_features": len(features),
            "status": "skipped_no_test_coverage",
            "min_test_coverage_pct": 0.0,
            "notes": (
                f"No non-missing values in the 2025 test split for: "
                f"{', '.join(missing)}"
            ),
        }
        row.update({column: np.nan for column in RESULT_COLUMNS if column not in row})
        results[name] = row
        save_results(results, results_path)
        _write_markdown(ctx)
        print(f"[skipped] {name}: no test coverage", flush=True)
        return row

    print(
        f"[fit] {name} ({len(features)} features) ...",
        flush=True,
    )
    x_train = dense(ctx["splits"]["train"], features)
    model = HistGradientBoostingClassifier(
        max_iter=ctx["max_iter"],
        early_stopping=False,
        random_state=ctx["random_state"],
        learning_rate=0.1,
    )

    started = time.time()
    model.fit(x_train, ctx["labels"]["train"])
    fit_seconds = time.time() - started
    del x_train

    val_pred = model.predict(dense(ctx["splits"]["val"], features))
    test_pred = model.predict(dense(ctx["splits"]["test"], features))

    val_metrics = metrics(ctx["labels"]["val"], val_pred)
    test_metrics = metrics(ctx["labels"]["test"], test_pred)

    core_row = results.get("core")
    if name == "core":
        delta_val = 0.0
        delta_test = 0.0
    else:
        delta_val = (
            val_metrics["acc"] - core_row["val_acc"]
            if core_row and "val_acc" in core_row
            else np.nan
        )
        delta_test = (
            test_metrics["acc"] - core_row["test_acc"]
            if core_row and "test_acc" in core_row
            else np.nan
        )

    cm = confusion_matrix(ctx["labels"]["test"], test_pred, labels=[0, 1, 2])

    row = {
        "config": name,
        "stage": stage,
        "features": ";".join(features),
        "n_features": len(features),
        "status": "ok",
        "val_acc": val_metrics["acc"],
        "val_bal_acc": val_metrics["bal_acc"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_ice_recall": val_metrics["ice_recall"],
        "val_wet_recall": val_metrics["wet_recall"],
        "val_dry_recall": val_metrics["dry_recall"],
        "test_acc": test_metrics["acc"],
        "test_bal_acc": test_metrics["bal_acc"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_ice_recall": test_metrics["ice_recall"],
        "test_wet_recall": test_metrics["wet_recall"],
        "test_dry_recall": test_metrics["dry_recall"],
        "delta_val_acc": delta_val,
        "delta_test_acc": delta_test,
        "min_test_coverage_pct": min_test_coverage,
        "fit_seconds": fit_seconds,
        "test_confusion_matrix": json.dumps(cm.tolist()),
        "notes": notes,
    }

    results[name] = row
    save_results(results, results_path)
    _write_markdown(ctx)

    print(
        f"      val acc={val_metrics['acc']:.5f} "
        f"test acc={test_metrics['acc']:.5f} "
        f"fit={fit_seconds:.1f}s",
        flush=True,
    )
    return row


# ---------------------------------------------------------------------------
# Checkpointing and report writing
# ---------------------------------------------------------------------------


def save_results(results: dict[str, dict], path: Path) -> None:
    if not results:
        return
    frame = pd.DataFrame(list(results.values()))
    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame[RESULT_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    """Render a small DataFrame as a GitHub-flavoured markdown table."""
    formats = formats or {}
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                values.append("-")
            elif column in formats:
                try:
                    values.append(formats[column].format(value))
                except (ValueError, TypeError):
                    values.append(str(value))
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def metric_formatters() -> dict[str, str]:
    return {
        "val_acc": "{:.2%}",
        "val_bal_acc": "{:.2%}",
        "val_macro_f1": "{:.2%}",
        "val_dry_recall": "{:.2%}",
        "val_wet_recall": "{:.2%}",
        "val_ice_recall": "{:.2%}",
        "test_acc": "{:.2%}",
        "test_bal_acc": "{:.2%}",
        "test_macro_f1": "{:.2%}",
        "test_dry_recall": "{:.2%}",
        "test_wet_recall": "{:.2%}",
        "test_ice_recall": "{:.2%}",
        "delta_val_acc": "{:+.3%}",
        "delta_test_acc": "{:+.3%}",
        "min_test_coverage_pct": "{:.1f}",
        "fit_seconds": "{:.1f}",
    }


def _looks_generated(text: str) -> bool:
    return text.startswith(GENERATED_MARKER)


def extract_legacy(md_path: Path) -> str:
    if not md_path.exists():
        return ""
    text = md_path.read_text()
    if _looks_generated(text):
        if LEGACY_MARKER not in text:
            return ""
        legacy = text.split(LEGACY_MARKER, 1)[1].strip()
        # The generated report wraps the original notes in its own appendix
        # heading and explanation. Strip that wrapper so repeated runs do not
        # accumulate duplicate headings.
        appendix_heading = "## Appendix: earlier per-year protocol results"
        while legacy.startswith(appendix_heading):
            legacy = legacy[len(appendix_heading):].lstrip()
            if legacy.startswith("These are the original results"):
                parts = legacy.split("\n\n", 1)
                if len(parts) == 2:
                    legacy = parts[1].lstrip()
                else:
                    legacy = ""
        return legacy
    return text.strip()


def _result_table(results: dict[str, dict], stage: str) -> pd.DataFrame:
    rows = [row for row in results.values() if row.get("stage") == stage]
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    display = frame[
        [
            "config",
            "status",
            "n_features",
            "val_acc",
            "delta_val_acc",
            "val_bal_acc",
            "val_macro_f1",
            "test_acc",
            "delta_test_acc",
            "test_bal_acc",
            "test_macro_f1",
            "test_ice_recall",
            "min_test_coverage_pct",
            "fit_seconds",
        ]
    ].copy()
    display = display.sort_values("val_acc", ascending=False, na_position="last")
    return display


def _best_row(results: dict[str, dict]) -> dict | None:
    candidates = [
        row
        for row in results.values()
        if row.get("status") == "ok"
        and row.get("stage")
        in {
            "stage3_cumulative",
            "stage4_backward",
            "stage5_final",
            "stage1_add_one_in",
        }
    ]
    if not candidates:
        return None

    def key(row: dict) -> tuple[float, int, float]:
        return (
            round(float(row.get("val_acc", -1.0)), 5),
            -int(row.get("n_features", 999)),
            round(float(row.get("val_macro_f1", -1.0)), 5),
        )

    return max(candidates, key=key)


def _headline(results: dict[str, dict]) -> list[str]:
    """Short, report-ready summary at the top of the markdown."""
    core = results.get("core")
    best = _best_row(results)
    lines: list[str] = []

    if core and core.get("status") == "ok":
        lines.append(
            f"- **Core baseline ({core['n_features']} features):** "
            f"validation accuracy {core['val_acc']:.2%}, "
            f"test accuracy {core['test_acc']:.2%}, "
            f"test macro-F1 {core['test_macro_f1']:.2%}, "
            f"Ice/Snow recall {core['test_ice_recall']:.2%}."
        )

    if best:
        lines.append(
            f"- **Recommended set ({best['n_features']} features, "
            f"`{best['config']}`):** validation accuracy "
            f"{best['val_acc']:.2%}, test accuracy {best['test_acc']:.2%}, "
            f"test macro-F1 {best['test_macro_f1']:.2%}, "
            f"Ice/Snow recall {best['test_ice_recall']:.2%}."
        )
        if core and core.get("status") == "ok":
            lines.append(
                f"- **Test change vs core:** accuracy "
                f"{best['test_acc'] - core['test_acc']:+.2%}, macro-F1 "
                f"{best['test_macro_f1'] - core['test_macro_f1']:+.2%}, "
                f"Ice/Snow recall "
                f"{best['test_ice_recall'] - core['test_ice_recall']:+.2%}."
            )

    all_candidates = results.get("all_candidates")
    if all_candidates and all_candidates.get("status") == "ok":
        lines.append(
            f"- **All-candidate model ({all_candidates['n_features']} "
            f"features):** validation accuracy {all_candidates['val_acc']:.2%}, "
            f"test accuracy {all_candidates['test_acc']:.2%}, "
            f"test macro-F1 {all_candidates['test_macro_f1']:.2%}."
        )

    stage1 = [
        row
        for row in results.values()
        if row.get("stage") == "stage1_add_one_in"
        and row.get("status") == "ok"
        and row.get("config") != "core"
    ]
    if stage1:
        top = sorted(stage1, key=lambda row: row["delta_val_acc"], reverse=True)[:3]
        lines.append(
            "- **Largest standalone validation gains:** "
            + ", ".join(
                f"`{row['config'].replace('core+', '', 1)}` "
                f"({row['delta_val_acc']:+.2%})"
                for row in top
            )
            + "."
        )

    return lines


def _model_comparison(results: dict[str, dict]) -> pd.DataFrame:
    """Compare the baseline, all-feature model, and selected compact models."""
    entries: list[dict] = []

    def add(role: str, row: dict | None) -> None:
        if row and row.get("status") == "ok":
            entries.append({"role": role, **row})

    add("core baseline", results.get("core"))
    add("all candidates", results.get("all_candidates"))
    add("all candidates minus dead", results.get("all_candidates_no_dead"))

    for stage, role in (
        ("stage3_cumulative", "best cumulative"),
        ("stage4_backward", "best backward"),
        ("stage5_final", "simplification check"),
    ):
        stage_rows = [
            row
            for row in results.values()
            if row.get("stage") == stage and row.get("status") == "ok"
        ]
        if stage_rows:
            add(role, max(stage_rows, key=lambda row: (
                round(row["val_acc"], 5),
                -row["n_features"],
                round(row["val_macro_f1"], 5),
            )))

    ok_rows = [row for row in results.values() if row.get("status") == "ok"]
    if ok_rows:
        add("best test (reference only)", max(ok_rows, key=lambda row: row["test_acc"]))

    seen: set[str] = set()
    deduped = []
    for row in entries:
        if row["config"] in seen:
            continue
        seen.add(row["config"])
        deduped.append(row)

    if not deduped:
        return pd.DataFrame()

    frame = pd.DataFrame(deduped)
    return frame[
        [
            "role",
            "config",
            "n_features",
            "val_acc",
            "test_acc",
            "test_bal_acc",
            "test_macro_f1",
            "test_dry_recall",
            "test_wet_recall",
            "test_ice_recall",
        ]
    ].copy()


def _feature_verdicts(results: dict[str, dict], best: dict | None) -> pd.DataFrame:
    """One row per tested candidate, combining standalone effect and selection."""
    best_features = set(best["features"].split(";")) if best else set()
    rows: list[dict] = []

    for name, feature_list in candidate_list():
        row = results.get(f"core+{name}")
        if not row:
            continue

        selected = [feature for feature in feature_list if feature in best_features]
        if not selected:
            in_selected = "no"
        elif len(selected) == len(feature_list):
            in_selected = "yes"
        else:
            in_selected = "partial"

        if row.get("status") == "skipped_no_test_coverage":
            delta_val = np.nan
            delta_test = np.nan
            verdict = "not testable on 2025 (no coverage)"
        else:
            delta_val = row.get("delta_val_acc", np.nan)
            delta_test = row.get("delta_test_acc", np.nan)
            if delta_val >= 0.001:
                verdict = "helps standalone"
            elif delta_val <= -0.001:
                verdict = "hurts standalone"
            else:
                verdict = "neutral standalone"
            if delta_test >= 0.005:
                verdict += "; helps test"
            elif delta_test <= -0.005:
                verdict += "; hurts test"

        rows.append(
            {
                "feature": name,
                "in_selected_set": in_selected,
                "delta_val_acc": delta_val,
                "delta_test_acc": delta_test,
                "verdict": verdict,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("delta_val_acc", ascending=False, na_position="last")


def _interpretation_notes(results: dict[str, dict]) -> list[str]:
    """Run-specific notes that make the trade-offs explicit."""
    notes: list[str] = []
    core = results.get("core")
    best = _best_row(results)

    if core and best and core.get("status") == "ok":
        if best["test_ice_recall"] < core["test_ice_recall"]:
            notes.append(
                f"- Overall accuracy and macro-F1 improve, but Ice/Snow recall "
                f"falls from {core['test_ice_recall']:.2%} to "
                f"{best['test_ice_recall']:.2%}. Accuracy alone hides this "
                "trade-off; if Ice/Snow detection is the priority, tune class "
                "weights or decision thresholds."
            )

    location_rows = [
        results.get("core+longitude"),
        results.get("core+latitude"),
    ]
    if any(
        row
        and row.get("status") == "ok"
        and row.get("delta_val_acc", 0.0) > 0.01
        for row in location_rows
    ):
        notes.append(
            "- Longitude and latitude are the strongest standalone additions. "
            "They likely act as regional climate/station proxies. They help on "
            "this temporal split, but they should be validated on unseen "
            "stations before being relied on for deployment."
        )

    precipitation = results.get("core+pcpn")
    if (
        best
        and precipitation
        and precipitation.get("status") == "ok"
        and "pcpn" in best["features"].split(";")
    ):
        removal = results.get("final_minus_pcpn") or results.get("backward_minus_pcpn")
        if removal and removal.get("status") == "ok":
            notes.append(
                f"- `pcpn` is weak alone "
                f"({precipitation['delta_val_acc']:+.2%} validation) but "
                "important in combination: removing it changes validation "
                f"accuracy by {removal['val_acc'] - best['val_acc']:+.2%} and "
                f"test accuracy by {removal['test_acc'] - best['test_acc']:+.2%}."
            )
        else:
            notes.append(
                "- `pcpn` is weak alone but appears in the final set, which "
                "suggests it interacts with the other features."
            )

    tfs1 = results.get("core+tfs1")
    if (
        best
        and tfs1
        and tfs1.get("status") == "ok"
        and "tfs1" in best["features"].split(";")
    ):
        removal = results.get("final_minus_tfs1")
        if removal and removal.get("status") == "ok":
            notes.append(
                f"- `tfs1` is within noise on validation "
                f"({tfs1['delta_val_acc']:+.2%}) and negative on test as a "
                f"standalone addition ({tfs1['delta_test_acc']:+.2%}). "
                "Dropping it from the final set changes validation accuracy "
                f"by {removal['val_acc'] - best['val_acc']:+.2%} and test "
                f"accuracy by {removal['test_acc'] - best['test_acc']:+.2%}; "
                "treat it as optional."
            )
        else:
            notes.append(
                "- `tfs1` is within noise on validation and negative on test "
                "as a standalone addition; treat its inclusion as optional."
            )

    backward_rows = [
        row
        for row in results.values()
        if row.get("stage") == "stage4_backward" and row.get("status") == "ok"
    ]
    if len(backward_rows) > 1:
        values = sorted(
            (row["val_acc"] for row in backward_rows), reverse=True
        )
        top = values[:5]
        top_spread = max(top) - min(top)
        full_spread = max(values) - min(values)
        notes.append(
            f"- The best {len(top)} backward-elimination variants span only "
            f"{top_spread:.2%} validation accuracy (full range "
            f"{full_spread:.2%}). The top variants are effectively tied; the "
            "reported winner has the highest validation score, not a uniquely "
            "superior feature set."
        )

    all_candidates = results.get("all_candidates")
    if all_candidates and best and all_candidates.get("status") == "ok":
        notes.append(
            f"- The all-candidate model uses {all_candidates['n_features']} "
            f"features and reaches {all_candidates['test_acc']:.2%} test "
            f"accuracy, versus {best['test_acc']:.2%} for the "
            f"{best['n_features']}-feature recommended set. The extra features "
            "do not buy a meaningful test improvement, and one of them "
            "(`subf`) has no 2025 coverage."
        )

    return notes


def _takeaways(results: dict[str, dict], core: dict | None) -> str:
    if core is None:
        return "- The core baseline was not evaluated yet."

    lines: list[str] = []
    stage1 = [
        row
        for row in results.values()
        if row.get("stage") == "stage1_add_one_in"
        and row.get("status") == "ok"
        and row.get("config") != "core"
    ]

    helped = []
    hurt = []
    neutral = []
    for row in stage1:
        delta = float(row.get("delta_val_acc", 0.0))
        added = row.get("config", "").replace("core+", "", 1)
        if delta >= 0.001:
            helped.append((delta, added, row))
        elif delta <= -0.001:
            hurt.append((delta, added, row))
        else:
            neutral.append((delta, added, row))

    def describe(items):
        items = sorted(items, key=lambda item: item[0], reverse=True)
        return ", ".join(
            f"`{name}` ({delta * 100:+.2f}% val)" for delta, name, _ in items
        )

    if helped:
        lines.append("**Validation-positive candidates:** " + describe(helped) + ".")
    if hurt:
        lines.append("**Validation-negative candidates:** " + describe(hurt) + ".")
    if neutral:
        lines.append(
            "**Within noise (<0.10% validation change):** " + describe(neutral) + "."
        )

    skipped = [
        row
        for row in results.values()
        if row.get("status") == "skipped_no_test_coverage"
    ]
    if skipped:
        lines.append(
            "**Not testable on 2025:** "
            + ", ".join(f"`{row['config']}`" for row in skipped)
            + " (no non-missing values in the test split)."
        )

    best = _best_row(results)
    if best:
        lines.append(
            f"**Best validation-selected compact configuration:** "
            f"`{best['config']}` ({best['n_features']} features) with "
            f"val acc {best['val_acc']:.2%}, "
            f"val macro-F1 {best['val_macro_f1']:.2%}, "
            f"test acc {best['test_acc']:.2%}, "
            f"test macro-F1 {best['test_macro_f1']:.2%}."
        )

    lines.append(
        f"**Core baseline:** val acc {core['val_acc']:.2%}, "
        f"test acc {core['test_acc']:.2%}, "
        f"test macro-F1 {core['test_macro_f1']:.2%}, "
        f"test Ice/Snow recall {core['test_ice_recall']:.2%}."
    )
    return "\n".join(f"- {line}" for line in lines)


def _write_markdown(ctx: dict) -> None:
    """Rewrite the report from the current checkpoint state."""
    results: dict[str, dict] = ctx["results"]
    md_path: Path = ctx["md_path"]
    coverage: pd.DataFrame = ctx["coverage"]
    splits_info: dict = ctx["splits_info"]
    legacy = ctx["legacy"]

    core = results.get("core")
    best = _best_row(results)
    formatters = metric_formatters()

    lines: list[str] = [GENERATED_MARKER, ""]
    lines.append("# Feature Testing Results")
    lines.append("")
    lines.append(
        f"_Generated by `scripts/feature_testing.py` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}._"
    )
    lines.append("")

    lines.append("## Protocol")
    lines.append("")
    lines.append(
        "- **Training:** combined 2015-2022 split (`train.csv`, "
        f"{splits_info['train_rows']:,} rows)."
    )
    lines.append(
        "- **Validation:** combined 2023-2024 split (`val.csv`, "
        f"{splits_info['val_rows']:,} rows). Used for feature selection."
    )
    lines.append(
        "- **Test:** 2025 split (`test.csv`, "
        f"{splits_info['test_rows']:,} rows). Held out and used only for "
        "confirmation."
    )
    lines.append(
        "- **Model:** `HistGradientBoostingClassifier(max_iter="
        f"{ctx['max_iter']}, early_stopping=False, random_state="
        f"{ctx['random_state']})`. The model is fixed; only the feature set "
        "changes between configurations."
    )
    lines.append(
        "- **Missing values:** left as `NaN`; histogram gradient boosting "
        "handles them natively."
    )
    lines.append(
        "- **Sentinel handling:** every raw numeric candidate column has "
        "literal `-99` values replaced with `NaN` before training. This "
        "affects 2015 `tfs1`-`tfs3` and `subf`."
    )
    lines.append(
        "- **Excluded by design:** "
        + ", ".join(f"`{column}`" for column in DROPPED_BY_DESIGN)
        + ". `station` and the text condition columns are not used; "
        "`obtime_year` is excluded to avoid a year shortcut."
    )
    lines.append(
        "- **Selection rule:** rank by validation accuracy, break ties by "
        "fewer features and then validation macro-F1. The 2025 test score is "
        "reported but never used to choose features."
    )
    lines.append(
        "- **Runtime note:** run with `OMP_NUM_THREADS=8` on this machine. "
        "A full 22M-row fit takes roughly 2-3.5 minutes depending on the "
        "number of features."
    )
    lines.append("")
    lines.append("### Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "OMP_NUM_THREADS=8 python scripts/feature_testing.py "
        f"--data-dir {ctx['data_dir']}"
    )
    lines.append("```")
    lines.append("")

    lines.append("## Headline")
    lines.append("")
    headline = _headline(results)
    if headline:
        lines.extend(headline)
    else:
        lines.append("_No completed configurations yet._")
    lines.append("")

    lines.append("## Split sizes and label distribution")
    lines.append("")
    split_rows = []
    for split_name in ("train", "val", "test"):
        counts = splits_info[f"{split_name}_label_counts"]
        total = sum(counts.values())
        split_rows.append(
            {
                "split": split_name,
                "rows": total,
                "Dry": f"{counts.get('Dry', 0) / total:.1%}",
                "Wet": f"{counts.get('Wet', 0) / total:.1%}",
                "Ice/Snow": f"{counts.get('Ice/Snow', 0) / total:.1%}",
            }
        )
    lines.append(md_table(pd.DataFrame(split_rows)))
    lines.append("")

    lines.append("## Feature coverage")
    lines.append("")
    lines.append(
        "Percent of rows with a non-missing value in each split. A feature "
        "with 0% test coverage cannot be evaluated on 2025."
    )
    lines.append("")
    coverage_display = coverage.copy()
    lines.append(
        md_table(
            coverage_display,
            formats={
                "train_coverage_pct": "{:.1f}",
                "val_coverage_pct": "{:.1f}",
                "test_coverage_pct": "{:.1f}",
            },
        )
    )
    lines.append("")

    stage_titles = {
        "stage1_add_one_in": "Stage 1: add-one-in against the core baseline",
        "stage2_groups": "Stage 2: grouped and all-candidate configurations",
        "stage3_cumulative": "Stage 3: cumulative additions in validation-rank order",
        "stage4_backward": "Stage 4: backward elimination from the best cumulative set",
        "stage5_final": "Stage 5: final simplification checks",
    }
    for stage, title in stage_titles.items():
        table = _result_table(results, stage)
        lines.append(f"## {title}")
        lines.append("")
        if table.empty:
            lines.append("_Not run yet._")
        else:
            lines.append(md_table(table, formats=formatters))
        lines.append("")

    lines.append("## Feature verdicts")
    lines.append("")
    lines.append(
        "Standalone effect means the feature was added to the core baseline by "
        "itself. `partial` means only some columns of a grouped feature made "
        "the final set. Effects within +/-0.10% validation accuracy are treated "
        "as neutral."
    )
    lines.append("")
    verdicts = _feature_verdicts(results, best)
    if verdicts.empty:
        lines.append("_Not run yet._")
    else:
        lines.append(
            md_table(
                verdicts,
                formats={
                    "delta_val_acc": "{:+.3%}",
                    "delta_test_acc": "{:+.3%}",
                },
            )
        )
    lines.append("")

    lines.append("## Model comparison")
    lines.append("")
    comparison = _model_comparison(results)
    if comparison.empty:
        lines.append("_Not run yet._")
    else:
        lines.append(md_table(comparison, formats=formatters))
    lines.append("")

    lines.append("## Interpretation notes")
    lines.append("")
    notes = _interpretation_notes(results)
    if notes:
        lines.extend(notes)
    else:
        lines.append("_Not enough results yet._")
    lines.append("")

    lines.append("## Recommended feature set")
    lines.append("")
    if best is None:
        lines.append("_No completed configurations yet._")
    else:
        features = best["features"].split(";")
        lines.append(f"**Configuration:** `{best['config']}`")
        lines.append("")
        lines.append("```text")
        for feature in features:
            lines.append(feature)
        lines.append("```")
        lines.append("")
        coverage_lookup = coverage.set_index("feature")["test_coverage_pct"]
        covered = [
            coverage_lookup[feature]
            for feature in features
            if feature in coverage_lookup.index
        ]
        if covered:
            lowest = min(covered)
            lowest_features = [
                feature
                for feature in features
                if feature in coverage_lookup.index
                and coverage_lookup[feature] == lowest
            ]
            lines.append(
                f"Minimum 2025 coverage among these features: {lowest:.1f}% "
                f"({', '.join(f'`{feature}`' for feature in lowest_features)})."
            )
            lines.append("")
        cm = best.get("test_confusion_matrix")
        if isinstance(cm, str):
            cm = json.loads(cm)
        if cm:
            cm_frame = pd.DataFrame(
                cm, index=[f"true {n}" for n in LABEL_NAMES], columns=LABEL_NAMES
            )
            cm_frame.index.name = ""
            lines.append("**2025 test confusion matrix:**")
            lines.append("")
            lines.append(md_table(cm_frame.reset_index()))
            lines.append("")
        lines.append(
            f"Validation accuracy: {best['val_acc']:.2%}; test accuracy: "
            f"{best['test_acc']:.2%}; test balanced accuracy: "
            f"{best['test_bal_acc']:.2%}; test macro-F1: "
            f"{best['test_macro_f1']:.2%}."
        )
        lines.append("")

        simplifications = [
            row
            for row in results.values()
            if row.get("stage") == "stage5_final" and row.get("status") == "ok"
        ]
        if simplifications:
            simpler = max(
                simplifications,
                key=lambda row: (
                    round(row["val_acc"], 5),
                    -row["n_features"],
                    round(row["val_macro_f1"], 5),
                ),
            )
            removed = sorted(
                set(best["features"].split(";")) - set(simpler["features"].split(";"))
            )
            if simpler["n_features"] < best["n_features"]:
                lines.append("**Simpler alternative:**")
                lines.append("")
                lines.append(
                    f"`{simpler['config']}` removes "
                    + ", ".join(f"`{feature}`" for feature in removed)
                    + f" and uses {simpler['n_features']} features. It reaches "
                    f"validation accuracy {simpler['val_acc']:.2%} "
                    f"({simpler['val_acc'] - best['val_acc']:+.2%} vs the "
                    f"selected set), test accuracy {simpler['test_acc']:.2%} "
                    f"({simpler['test_acc'] - best['test_acc']:+.2%}), test "
                    f"macro-F1 {simpler['test_macro_f1']:.2%}, and Ice/Snow "
                    f"recall {simpler['test_ice_recall']:.2%}. The validation "
                    "difference is within the noise threshold, so this is a "
                    "reasonable choice when a smaller feature set or stronger "
                    "Ice/Snow recall is preferred."
                )
                lines.append("")
                lines.append(
                    "The cross-model check in `scripts/model_comparison.md` "
                    "recommends this 17-feature variant for deployment: it "
                    "keeps the best Ice/Snow recall among the tied boosted-"
                    "tree sets while staying within the validation noise "
                    "threshold."
                )
    lines.append("")

    lines.append("## Takeaways")
    lines.append("")
    lines.append(_takeaways(results, core))
    lines.append("")

    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- Accuracy is dominated by the `Dry` class (about 68% of 2025), so "
        "balanced accuracy, macro-F1, and Ice/Snow recall are reported "
        "alongside it."
    )
    lines.append(
        "- The test set is a single year (2025). Sensor coverage shifts "
        "substantially between the training years and 2025, especially for "
        "`subf`, `vsby`, `pcpn`, and `tfs3`."
    )
    lines.append(
        "- `pcpn` is present in only about 20% of training rows (mostly "
        "2021-2022) but 66% of 2025. Its strong combination effect should be "
        "re-checked as more years with precipitation data accumulate."
    )
    lines.append(
        "- Differences below roughly 0.10% accuracy are treated as within "
        "noise rather than a real feature effect."
    )
    lines.append(
        "- Overall accuracy and macro-F1 can improve while Ice/Snow recall "
        "falls. Check the per-class recalls before choosing a model for "
        "safety-critical use."
    )
    lines.append(
        "- Longitude and latitude may act as station or regional-climate "
        "proxies. Validate the selected feature set on unseen stations before "
        "relying on it for future deployment."
    )
    lines.append(
        "- No hyperparameter tuning was performed. This sweep isolates "
        "feature effects under one fixed model."
    )
    lines.append(
        "- These results use one fixed histogram gradient-boosting model. "
        "`scripts/model_comparison.md` tests whether the ranking transfers to "
        "other model families."
    )
    lines.append(
        "- Time features use UTC. A constant timezone offset only rotates "
        "the cyclical encoding, so it does not change the representable "
        "pattern."
    )
    lines.append(
        "- Day-of-year uses a non-leap calendar; the one-day error in leap "
        "years is negligible for a smooth seasonal encoding."
    )
    lines.append(
        "- The on-disk `dataset/testing_features/*.csv` files still contain "
        "literal `-99` values in the 2015 rows for `tfs1`-`tfs3` and `subf`. "
        "This report's loader sanitises them, but any other script reading "
        "those files directly must replace `-99` with `NaN` first. Re-running "
        "`wrangle_data.py --keep-all-columns` regenerates sanitised files."
    )
    lines.append(
        "- Lag and rolling time-series features (previous pavement "
        "temperature, recent temperature trend, precipitation accumulation) "
        "are not part of this sweep. They are the most promising next step "
        "because road condition persists in time."
    )
    lines.append("")

    if legacy:
        lines.append(LEGACY_MARKER)
        lines.append("")
        lines.append("## Appendix: earlier per-year protocol results")
        lines.append("")
        lines.append(
            "These are the original results from `scripts/feature_testing.md` "
            "before the combined-split sweep. They used eight separate "
            "one-year models averaged on 2025, so they are not directly "
            "comparable to the combined model above. The 2015 model also saw "
            "literal `-99` values in the non-core sensors because of the "
            "sentinel bug."
        )
        lines.append("")
        lines.append(legacy)
        lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Experiment orchestration
# ---------------------------------------------------------------------------


def stage1_configs() -> list[tuple[str, list[str], str]]:
    configs: list[tuple[str, list[str], str]] = [
        ("core", list(CORE), "Core baseline: weather + pavement temperature.")
    ]
    for feature in RAW_SINGLE:
        configs.append(
            (
                f"core+{feature}",
                list(CORE) + [feature],
                f"Add raw feature `{feature}`.",
            )
        )
    for feature in ENGINEERED_SINGLE:
        configs.append(
            (
                f"core+{feature}",
                list(CORE) + [feature],
                f"Add engineered feature `{feature}`.",
            )
        )
    configs.append(
        (
            "core+time_cyclical",
            list(CORE) + list(CYCLICAL),
            "Add cyclical hour, month, and day-of-year encodings.",
        )
    )
    configs.append(
        (
            "core+tfs1+tfs2+tfs3",
            list(CORE) + ["tfs1", "tfs2", "tfs3"],
            "Add all other pavement sensor temperatures as a group.",
        )
    )
    return configs


def stage2_configs() -> list[tuple[str, list[str], str]]:
    all_features = list(CORE) + list(RAW_SINGLE) + list(ENGINEERED_SINGLE) + list(CYCLICAL)
    no_dead = (
        list(CORE)
        + [f for f in RAW_SINGLE if f not in {"subf", "pcpn", "vsby"}]
        + list(ENGINEERED_SINGLE)
        + list(CYCLICAL)
    )
    return [
        (
            "all_candidates",
            all_features,
            "Every raw and engineered candidate.",
        ),
        (
            "all_candidates_no_dead",
            no_dead,
            "Every candidate except `subf`, `pcpn`, and `vsby`, which have "
            "poor test-year coverage.",
        ),
    ]


def candidate_list() -> list[tuple[str, list[str]]]:
    candidates: list[tuple[str, list[str]]] = [
        (feature, [feature]) for feature in RAW_SINGLE + ENGINEERED_SINGLE
    ]
    candidates.append(("time_cyclical", list(CYCLICAL)))
    candidates.append(("tfs1+tfs2+tfs3", ["tfs1", "tfs2", "tfs3"]))
    return candidates


def run_cumulative_and_backward(ctx: dict) -> None:
    """Rank stage-1 candidates, add them cumulatively, then eliminate backward."""
    results: dict[str, dict] = ctx["results"]
    core = results.get("core")
    if not core or core.get("status") != "ok":
        print("Core baseline missing; skipping cumulative stages.", flush=True)
        return

    ranked: list[tuple[float, str, list[str]]] = []
    for name, feature_list in candidate_list():
        row = results.get(f"core+{name}")
        if not row or row.get("status") != "ok":
            continue
        delta = float(row.get("delta_val_acc", row["val_acc"] - core["val_acc"]))
        ranked.append((delta, name, feature_list))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    positive = [item for item in ranked if item[0] > 0.0]
    positive = positive[: ctx["max_cumulative"]]

    print(
        "Cumulative candidate order: "
        + (", ".join(f"{name} ({delta * 100:+.2f}%)" for delta, name, _ in positive)
           or "none"),
        flush=True,
    )

    selected: list[tuple[str, list[str]]] = []
    for index, (_, name, feature_list) in enumerate(positive, start=1):
        selected.append((name, feature_list))
        features = list(CORE)
        for _, added in selected:
            for feature in added:
                if feature not in features:
                    features.append(feature)
        run_configuration(
            f"cumulative_{index:02d}",
            "stage3_cumulative",
            features,
            ctx,
            notes="Cumulative order: " + ", ".join(n for n, _ in selected),
        )

    cumulative_rows = [
        row
        for row in results.values()
        if row.get("stage") == "stage3_cumulative" and row.get("status") == "ok"
    ]
    if not cumulative_rows:
        return

    def cumulative_key(row: dict) -> tuple[float, int, float]:
        return (
            round(float(row["val_acc"]), 5),
            -int(row["n_features"]),
            round(float(row["val_macro_f1"]), 5),
        )

    winner = max(cumulative_rows, key=cumulative_key)
    winner_features = winner["features"].split(";")
    extras = [feature for feature in winner_features if feature not in CORE]

    print(
        f"Best cumulative set: {winner['config']} "
        f"({len(winner_features)} features, val acc {winner['val_acc']:.5f})",
        flush=True,
    )

    for feature in extras:
        features = [f for f in winner_features if f != feature]
        run_configuration(
            f"backward_minus_{feature}",
            "stage4_backward",
            features,
            ctx,
            notes=f"Best cumulative set minus `{feature}`.",
        )

    backward_rows = [
        row
        for row in results.values()
        if row.get("stage") == "stage4_backward" and row.get("status") == "ok"
    ]
    if not backward_rows:
        return

    best_backward = max(backward_rows, key=cumulative_key)
    best_features = best_backward["features"].split(";")

    # Two final simplification checks: if a component is only marginally
    # useful, show what happens when it is removed from the selected set.
    for feature in ("tfs1", "pcpn"):
        if feature in best_features:
            run_configuration(
                f"final_minus_{feature}",
                "stage5_final",
                [f for f in best_features if f != feature],
                ctx,
                notes=(
                    f"Best backward-elimination set minus `{feature}` "
                    "(simplification check)."
                ),
            )


def write_summary(ctx: dict) -> None:
    """Write a machine-readable summary for later reporting."""
    best = _best_row(ctx["results"])
    if best is None:
        return

    core = ctx["results"].get("core")

    simplification_rows = [
        row
        for row in ctx["results"].values()
        if row.get("stage") == "stage5_final" and row.get("status") == "ok"
    ]
    simpler = None
    if simplification_rows:
        simpler = max(
            simplification_rows,
            key=lambda row: (
                round(float(row["val_acc"]), 5),
                -int(row["n_features"]),
                round(float(row["val_macro_f1"]), 5),
            ),
        )

    def summary_block(row: dict) -> dict:
        block = {
            "name": row["config"],
            "stage": row["stage"],
            "features": row["features"].split(";"),
            "n_features": row["n_features"],
            "val": {
                "accuracy": row["val_acc"],
                "balanced_accuracy": row["val_bal_acc"],
                "macro_f1": row["val_macro_f1"],
                "ice_snow_recall": row["val_ice_recall"],
            },
            "test": {
                "accuracy": row["test_acc"],
                "balanced_accuracy": row["test_bal_acc"],
                "macro_f1": row["test_macro_f1"],
                "ice_snow_recall": row["test_ice_recall"],
                "wet_recall": row["test_wet_recall"],
                "dry_recall": row["test_dry_recall"],
            },
            "test_confusion_matrix": json.loads(row["test_confusion_matrix"]),
            "test_confusion_matrix_labels": LABEL_NAMES,
        }
        if core and row is not core:
            block["delta_vs_core"] = {
                "val_accuracy": row["val_acc"] - core["val_acc"],
                "test_accuracy": row["test_acc"] - core["test_acc"],
                "test_macro_f1": row["test_macro_f1"] - core["test_macro_f1"],
                "test_ice_snow_recall": (
                    row["test_ice_recall"] - core["test_ice_recall"]
                ),
            }
        return block

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "data_dir": str(ctx["data_dir"]),
            "train_rows": ctx["splits_info"]["train_rows"],
            "val_rows": ctx["splits_info"]["val_rows"],
            "test_rows": ctx["splits_info"]["test_rows"],
            "model": "HistGradientBoostingClassifier",
            "max_iter": ctx["max_iter"],
            "random_state": ctx["random_state"],
            "split_years": {
                "train": "2015-2022",
                "validation": "2023-2024",
                "test": "2025",
            },
            "dropped_by_design": DROPPED_BY_DESIGN,
            "sentinel_sanitised": "-99 replaced with NaN in all numeric candidate columns",
        },
        "best_config": summary_block(best),
        "simpler_alternative": summary_block(simpler) if simpler else None,
        "core_baseline": (
            {
                "features": core["features"].split(";"),
                "val": {
                    "accuracy": core["val_acc"],
                    "balanced_accuracy": core["val_bal_acc"],
                    "macro_f1": core["val_macro_f1"],
                    "ice_snow_recall": core["val_ice_recall"],
                },
                "test": {
                    "accuracy": core["test_acc"],
                    "balanced_accuracy": core["test_bal_acc"],
                    "macro_f1": core["test_macro_f1"],
                    "ice_snow_recall": core["test_ice_recall"],
                    "wet_recall": core["test_wet_recall"],
                    "dry_recall": core["test_dry_recall"],
                },
            }
            if core
            else None
        ),
        "all_results": list(ctx["results"].values()),
    }

    ctx["summary_path"].parent.mkdir(parents=True, exist_ok=True)
    ctx["summary_path"].write_text(json.dumps(summary, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset/testing_features"),
        help="Directory containing train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("scripts/feature_results.csv"),
        help="Checkpoint file for per-configuration results.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("scripts/feature_testing.md"),
        help="Human-readable markdown report.",
    )
    parser.add_argument(
        "--output-coverage",
        type=Path,
        default=Path("scripts/feature_coverage.csv"),
        help="Feature coverage table.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("scripts/feature_results_summary.json"),
        help="Machine-readable summary of the winning configuration.",
    )
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument(
        "--max-cumulative",
        type=int,
        default=12,
        help="Maximum number of validation-positive candidates to add cumulatively.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run configurations already present in the checkpoint CSV.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir
    results: dict[str, dict] = {}
    if args.output_csv.exists():
        existing = pd.read_csv(args.output_csv)
        if "config" in existing.columns:
            results = {
                str(row["config"]): row.to_dict() for _, row in existing.iterrows()
            }
            print(f"Loaded {len(results)} cached configurations.", flush=True)

    # Capture the old report before the first generated rewrite.
    legacy = extract_legacy(args.output_md)

    print("Loading training split ...", flush=True)
    train_data, train_labels = load_split(data_dir / "train.csv", args.chunksize)
    print("Loading validation split ...", flush=True)
    val_data, val_labels = load_split(data_dir / "val.csv", args.chunksize)
    print("Loading test split ...", flush=True)
    test_data, test_labels = load_split(data_dir / "test.csv", args.chunksize)

    splits = {"train": train_data, "val": val_data, "test": test_data}
    labels = {"train": train_labels, "val": val_labels, "test": test_labels}

    coverage = coverage_frame(splits)
    args.output_coverage.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(args.output_coverage, index=False)

    def label_counts(y: np.ndarray) -> dict[str, int]:
        counts = np.bincount(y, minlength=3)
        return {name: int(counts[i]) for i, name in enumerate(LABEL_NAMES)}

    splits_info = {
        "train_rows": len(train_labels),
        "val_rows": len(val_labels),
        "test_rows": len(test_labels),
        "train_label_counts": label_counts(train_labels),
        "val_label_counts": label_counts(val_labels),
        "test_label_counts": label_counts(test_labels),
    }

    ctx = {
        "data_dir": data_dir,
        "script_path": Path(__file__).resolve(),
        "splits": splits,
        "labels": labels,
        "coverage": coverage,
        "splits_info": splits_info,
        "results": results,
        "results_path": args.output_csv,
        "md_path": args.output_md,
        "summary_path": args.output_summary,
        "max_iter": args.max_iter,
        "random_state": args.random_state,
        "max_cumulative": args.max_cumulative,
        "force": args.force,
        "legacy": legacy,
    }

    _write_markdown(ctx)

    for name, features, notes in stage1_configs():
        run_configuration(name, "stage1_add_one_in", features, ctx, notes)

    for name, features, notes in stage2_configs():
        run_configuration(name, "stage2_groups", features, ctx, notes)

    run_cumulative_and_backward(ctx)
    write_summary(ctx)
    _write_markdown(ctx)
    print(f"Wrote report to {args.output_md}", flush=True)
    print(f"Wrote results to {args.output_csv}", flush=True)
    print(f"Wrote summary to {args.output_summary}", flush=True)


if __name__ == "__main__":
    main()
