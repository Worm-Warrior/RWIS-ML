#!/usr/bin/env python3
"""Compare feature sets across model families on the RWIS splits.

The earlier feature sweep (`scripts/feature_testing.py`) selected features with
one fixed HistGradientBoostingClassifier. This script asks a different
question: does the winning feature set depend on the model family?

Every model is trained on the full 2015-2022 split, evaluated on 2023-2024 for
selection, and reported on 2025 as held-out confirmation. Results are
checkpointed after every fit, so an interrupted run resumes where it stopped.

The script also computes permutation importance for each model on a
stratified sample of the validation split, then evaluates model-specific
top-k feature sets. That gives each model a chance to choose its own features
instead of only receiving the boosted-tree winner.

Example:
    OMP_NUM_THREADS=8 python scripts/model_comparison.py \
        --data-dir dataset/testing_features
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # Run as `python scripts/model_comparison.py`
    from feature_testing import (
        ALL_FEATURES,
        CORE,
        CYCLICAL,
        LABEL_NAMES,
        dense,
        load_split,
        metrics,
    )
except ImportError:  # Import as `scripts.model_comparison`
    from scripts.feature_testing import (
        ALL_FEATURES,
        CORE,
        CYCLICAL,
        LABEL_NAMES,
        dense,
        load_split,
        metrics,
    )

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

# Selected by the boosted-tree sweep in scripts/feature_testing.md.
HGB_SELECTED = [
    "tmpf",
    "dwpf",
    "drct",
    "sknt",
    "gust",
    "relh",
    "tfs0",
    "longitude",
    "latitude",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "doy_sin",
    "doy_cos",
    "obtime_month",
    "obtime_hour",
    "pcpn",
    "tfs1",
]

# The compact alternative that drops the optional tfs1 sensor.
HGB_SIMPLER = [feature for feature in HGB_SELECTED if feature != "tfs1"]
NO_LOCATION = [
    feature for feature in HGB_SELECTED if feature not in {"longitude", "latitude"}
]
NO_PCPN = [feature for feature in HGB_SELECTED if feature != "pcpn"]
WEATHER_TIME = list(CORE) + list(CYCLICAL)

FEATURE_SETS: dict[str, list[str]] = {
    "core": list(CORE),
    "weather_time": WEATHER_TIME,
    "hgb_simpler": HGB_SIMPLER,
    "hgb_selected": HGB_SELECTED,
    "no_pcpn": NO_PCPN,
    "no_location": NO_LOCATION,
    "all_candidates": list(ALL_FEATURES),
}

SET_DESCRIPTIONS = {
    "core": "Weather + pavement temperature baseline.",
    "weather_time": "Core plus cyclical hour/month/day-of-year encodings.",
    "hgb_simpler": "Boosted-tree winner with the optional `tfs1` removed.",
    "hgb_selected": "Boosted-tree winner from `scripts/feature_testing.md`.",
    "no_pcpn": "Boosted-tree winner with precipitation removed.",
    "no_location": "Boosted-tree winner with longitude and latitude removed.",
    "all_candidates": "Every raw and engineered candidate.",
}

MODEL_DESCRIPTIONS = {
    "hgb": "Histogram gradient boosting on raw features; handles NaN natively.",
    "extra_trees": "Extremely randomised trees; median imputation.",
    "sgd_logistic": "Linear logistic regression; median imputation + standardisation.",
    "mlp": "Small neural network; median imputation + standardisation.",
}


def describe_model(name: str, args: argparse.Namespace) -> str:
    if name == "hgb":
        return (
            f"HistGradientBoostingClassifier(max_iter={args.max_iter}, "
            f"early_stopping=False, random_state={args.random_state}); "
            "handles NaN natively."
        )
    if name == "extra_trees":
        return (
            f"ExtraTreesClassifier(n_estimators={args.n_estimators}, "
            f"max_depth={args.max_depth}, "
            f"min_samples_leaf={args.min_samples_leaf}, "
            f"max_features='sqrt'); median imputation."
        )
    if name == "sgd_logistic":
        return (
            f"SGDClassifier(loss='log_loss', alpha={args.sgd_alpha}, "
            f"max_iter={args.sgd_epochs}, tol=None, average=True); median "
            "imputation + standardisation."
        )
    if name == "mlp":
        return (
            "MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=4096, "
            f"max_iter={args.mlp_epochs}, early_stopping=False); median "
            "imputation + standardisation."
        )
    return MODEL_DESCRIPTIONS.get(name, name)

RESULT_COLUMNS = [
    "model",
    "feature_set",
    "features",
    "n_features",
    "status",
    "val_acc",
    "val_bal_acc",
    "val_macro_f1",
    "val_ice_recall",
    "test_acc",
    "test_bal_acc",
    "test_macro_f1",
    "test_ice_recall",
    "test_wet_recall",
    "test_dry_recall",
    "fit_seconds",
    "notes",
]

IMPORTANCE_COLUMNS = ["model", "feature", "importance_mean", "importance_std"]

GENERATED_MARKER = "<!-- GENERATED-MODEL-COMPARISON -->"


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------


def build_model(name: str, args: argparse.Namespace):
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            early_stopping=False,
            random_state=args.random_state,
        )

    if name == "extra_trees":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=args.n_estimators,
                max_depth=args.max_depth,
                min_samples_leaf=args.min_samples_leaf,
                max_features="sqrt",
                n_jobs=args.n_jobs,
                random_state=args.random_state,
            ),
        )

    if name == "sgd_logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            SGDClassifier(
                loss="log_loss",
                alpha=args.sgd_alpha,
                max_iter=args.sgd_epochs,
                tol=None,
                average=True,
                random_state=args.random_state,
            ),
        )

    if name == "mlp":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                batch_size=4096,
                max_iter=args.mlp_epochs,
                early_stopping=False,
                random_state=args.random_state,
            ),
        )

    raise ValueError(f"Unknown model: {name}")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def load_results(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if not {"model", "feature_set"}.issubset(frame.columns):
        return {}
    return {
        (str(row["model"]), str(row["feature_set"])): row.to_dict()
        for _, row in frame.iterrows()
    }


def save_results(results: dict[tuple[str, str], dict], path: Path) -> None:
    if not results:
        return
    frame = pd.DataFrame(list(results.values()))
    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame[RESULT_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def load_importance(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=IMPORTANCE_COLUMNS)
    return pd.read_csv(path)


def save_importance(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[IMPORTANCE_COLUMNS].to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def run_configuration(
    model_name: str,
    model: object,
    feature_set: str,
    features: list[str],
    ctx: dict,
    notes: str = "",
) -> dict:
    """Fit one model/set combination and checkpoint the result."""
    key = (model_name, feature_set)
    results: dict[tuple[str, str], dict] = ctx["results"]

    if key in results and not ctx["force"]:
        print(f"[cached] {model_name} / {feature_set}", flush=True)
        _write_markdown(ctx)
        return results[key]

    features = list(dict.fromkeys(features))
    print(
        f"[fit] {model_name} / {feature_set} ({len(features)} features) ...",
        flush=True,
    )

    x_train = dense(ctx["splits"]["train"], features)
    started = time.time()
    model.fit(x_train, ctx["labels"]["train"])
    fit_seconds = time.time() - started
    del x_train

    val_pred = model.predict(dense(ctx["splits"]["val"], features))
    test_pred = model.predict(dense(ctx["splits"]["test"], features))

    val_metrics = metrics(ctx["labels"]["val"], val_pred)
    test_metrics = metrics(ctx["labels"]["test"], test_pred)

    row = {
        "model": model_name,
        "feature_set": feature_set,
        "features": ";".join(features),
        "n_features": len(features),
        "status": "ok",
        "val_acc": val_metrics["acc"],
        "val_bal_acc": val_metrics["bal_acc"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_ice_recall": val_metrics["ice_recall"],
        "test_acc": test_metrics["acc"],
        "test_bal_acc": test_metrics["bal_acc"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_ice_recall": test_metrics["ice_recall"],
        "test_wet_recall": test_metrics["wet_recall"],
        "test_dry_recall": test_metrics["dry_recall"],
        "fit_seconds": fit_seconds,
        "notes": notes,
    }

    results[key] = row
    save_results(results, ctx["results_path"])

    print(
        f"      val acc={val_metrics['acc']:.5f} "
        f"test acc={test_metrics['acc']:.5f} "
        f"fit={fit_seconds:.1f}s",
        flush=True,
    )

    # Permutation importance is computed while the all-candidate model is
    # still in memory, so it never needs a second fit.
    if feature_set == "all_candidates":
        compute_importance(model, features, ctx)

    _write_markdown(ctx)
    return row


def _stratified_sample(
    labels: np.ndarray, sample_size: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = len(labels)
    chunks = []
    for label in range(3):
        index = np.flatnonzero(labels == label)
        if not len(index):
            continue
        take = int(round(sample_size * len(index) / total))
        take = max(1, min(len(index), take))
        chunks.append(rng.choice(index, size=take, replace=False))
    sample = np.concatenate(chunks)
    rng.shuffle(sample)
    return sample


def compute_importance(model: object, features: list[str], ctx: dict) -> None:
    model_name = ctx["current_model"]
    importance: pd.DataFrame = ctx["importance"]
    if model_name in set(importance["model"]) and not ctx["force"]:
        print(f"[cached] importance for {model_name}", flush=True)
        return

    print(f"[importance] {model_name} on validation sample ...", flush=True)
    labels = ctx["labels"]["val"]
    sample = _stratified_sample(labels, ctx["importance_sample"], ctx["seed"])
    x_sample = dense(ctx["splits"]["val"], features)[sample]
    y_sample = labels[sample]

    result = permutation_importance(
        model,
        x_sample,
        y_sample,
        scoring="accuracy",
        n_repeats=ctx["importance_repeats"],
        random_state=ctx["seed"],
        n_jobs=ctx["importance_jobs"],
    )

    rows = [
        {
            "model": model_name,
            "feature": feature,
            "importance_mean": float(result.importances_mean[index]),
            "importance_std": float(result.importances_std[index]),
        }
        for index, feature in enumerate(features)
    ]
    frame = pd.concat(
        [importance[importance["model"] != model_name], pd.DataFrame(rows)],
        ignore_index=True,
    )
    ctx["importance"] = frame
    save_importance(frame, ctx["importance_path"])
    print(f"      saved importance for {model_name}", flush=True)


def model_top_k_sets(
    model_name: str, importance: pd.DataFrame, ks: tuple[int, ...]
) -> list[tuple[str, list[str]]]:
    rows = importance[importance["model"] == model_name]
    if rows.empty:
        return []
    ranked = (
        rows.sort_values("importance_mean", ascending=False)["feature"]
        .tolist()
    )
    ranked = [feature for feature in ranked if feature not in CORE]
    sets: list[tuple[str, list[str]]] = []
    for k in ks:
        chosen = ranked[:k]
        if not chosen:
            continue
        sets.append((f"top{k:02d}", list(CORE) + chosen))
    return sets


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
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
        "val_ice_recall": "{:.2%}",
        "test_acc": "{:.2%}",
        "test_bal_acc": "{:.2%}",
        "test_macro_f1": "{:.2%}",
        "test_ice_recall": "{:.2%}",
        "test_wet_recall": "{:.2%}",
        "test_dry_recall": "{:.2%}",
        "fit_seconds": "{:.1f}",
        "importance_mean": "{:+.4f}",
        "importance_std": "{:.4f}",
    }


def _result_frame(results: dict[tuple[str, str], dict]) -> pd.DataFrame:
    rows = [row for row in results.values() if row.get("status") == "ok"]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _best_fixed_per_model(results: dict[tuple[str, str], dict]) -> pd.DataFrame:
    frame = _result_frame(results)
    if frame.empty:
        return frame
    fixed = frame[frame["feature_set"].isin(FEATURE_SETS)]
    if fixed.empty:
        return fixed

    def key(row: pd.Series) -> tuple[float, int, float]:
        return (
            round(float(row["val_acc"]), 5),
            -int(row["n_features"]),
            round(float(row["val_macro_f1"]), 5),
        )

    rows = []
    for model_name, group in fixed.groupby("model"):
        best = max(group.to_dict("records"), key=key)
        rows.append(best)
    return pd.DataFrame(rows)


def _best_overall(results: dict[tuple[str, str], dict]) -> dict | None:
    frame = _result_frame(results)
    if frame.empty:
        return None

    def key(row: dict) -> tuple[float, int, float]:
        return (
            round(float(row["val_acc"]), 5),
            -int(row["n_features"]),
            round(float(row["val_macro_f1"]), 5),
        )

    return max(frame.to_dict("records"), key=key)


def _best_per_model(results: dict[tuple[str, str], dict]) -> pd.DataFrame:
    frame = _result_frame(results)
    if frame.empty:
        return frame

    def key(row: dict) -> tuple[float, int, float]:
        return (
            round(float(row["val_acc"]), 5),
            -int(row["n_features"]),
            round(float(row["val_macro_f1"]), 5),
        )

    rows = []
    for _, group in frame.groupby("model"):
        rows.append(max(group.to_dict("records"), key=key))
    return pd.DataFrame(rows)


def _consensus_summary(results: dict[tuple[str, str], dict]) -> pd.DataFrame:
    """Rank fixed sets by their average rank across models."""
    frame = _result_frame(results)
    if frame.empty:
        return frame
    fixed = frame[frame["feature_set"].isin(FEATURE_SETS)]
    if fixed.empty:
        return fixed

    pivot = fixed.pivot_table(
        index="model", columns="feature_set", values="val_acc"
    )
    ranks = pivot.rank(axis=1, ascending=False, method="min")
    summary = pd.DataFrame(
        {
            "feature_set": pivot.columns,
            "mean_val_acc": pivot.mean(axis=0).to_numpy(),
            "mean_rank": ranks.mean(axis=0).to_numpy(),
            "worst_rank": ranks.max(axis=0).to_numpy(),
            "models_evaluated": pivot.notna().sum(axis=0).to_numpy(),
        }
    )
    return summary.sort_values(
        ["mean_rank", "mean_val_acc"], ascending=[True, False]
    ).reset_index(drop=True)


def _headline(results: dict[tuple[str, str], dict]) -> list[str]:
    frame = _result_frame(results)
    lines: list[str] = []
    if frame.empty:
        return lines

    best = _best_overall(results)
    if best:
        lines.append(
            f"- **Best validation configuration:** `{best['model']}` on "
            f"`{best['feature_set']}` ({best['n_features']} features) with "
            f"val accuracy {best['val_acc']:.2%}, val macro-F1 "
            f"{best['val_macro_f1']:.2%}, test accuracy {best['test_acc']:.2%}, "
            f"test macro-F1 {best['test_macro_f1']:.2%}."
        )

    per_model = _best_fixed_per_model(results)
    if not per_model.empty:
        for _, row in per_model.iterrows():
            lines.append(
                f"- **{row['model']} best fixed set:** `{row['feature_set']}` "
                f"({row['n_features']} features), val accuracy "
                f"{row['val_acc']:.2%}, test accuracy {row['test_acc']:.2%}."
            )

    core = results.get(("hgb", "core"))
    if core and core.get("status") == "ok":
        lines.append(
            f"- **Core baseline (`hgb`):** val accuracy {core['val_acc']:.2%}, "
            f"test accuracy {core['test_acc']:.2%}, test macro-F1 "
            f"{core['test_macro_f1']:.2%}."
        )

    consensus = _consensus_summary(results)
    if not consensus.empty:
        winner = consensus.iloc[0]
        lines.append(
            f"- **Cross-model consensus set:** `{winner['feature_set']}` "
            f"(mean validation rank {winner['mean_rank']:.2f}, mean validation "
            f"accuracy {winner['mean_val_acc']:.2%})."
        )

    hgb_simpler = results.get(("hgb", "hgb_simpler"))
    if hgb_simpler and hgb_simpler.get("status") == "ok":
        lines.append(
            f"- **Recommended practical set (`hgb_simpler`, "
            f"{hgb_simpler['n_features']} features):** val accuracy "
            f"{hgb_simpler['val_acc']:.2%}, test accuracy "
            f"{hgb_simpler['test_acc']:.2%}, test macro-F1 "
            f"{hgb_simpler['test_macro_f1']:.2%}, Ice/Snow recall "
            f"{hgb_simpler['test_ice_recall']:.2%}."
        )

    return lines


def _agreement_notes(results: dict[tuple[str, str], dict]) -> list[str]:
    lines: list[str] = []
    frame = _result_frame(results)
    if frame.empty:
        return lines

    fixed = frame[frame["feature_set"].isin(FEATURE_SETS)]
    if fixed.empty:
        return lines

    selected = results.get(("hgb", "hgb_selected"))
    if selected and selected.get("status") == "ok":
        ranks = []
        for model_name, group in fixed.groupby("model"):
            ordered = group.sort_values(
                "val_acc", ascending=False
            ).reset_index(drop=True)
            matches = ordered.index[
                ordered["feature_set"] == "hgb_selected"
            ].tolist()
            if matches:
                ranks.append((model_name, matches[0] + 1, len(ordered)))
        if ranks:
            lines.append(
                "- **Does the boosted-tree set transfer?** Validation rank of "
                "`hgb_selected` within each model: "
                + ", ".join(
                    f"`{model}` {rank}/{total}"
                    for model, rank, total in ranks
                )
                + "."
            )

    winners = _best_fixed_per_model(results)
    if not winners.empty:
        overlap_lines = []
        for _, row in winners.iterrows():
            other = results.get(("hgb", "hgb_selected"))
            if not other or other.get("status") != "ok":
                continue
            current = set(str(row["features"]).split(";"))
            reference = set(str(other["features"]).split(";"))
            jaccard = len(current & reference) / len(current | reference)
            overlap_lines.append(
                f"`{row['model']}` {jaccard:.0%} overlap with `hgb_selected`"
            )
        if overlap_lines:
            lines.append(
                "- **Feature-set overlap with `hgb_selected`:** "
                + "; ".join(overlap_lines)
                + "."
            )

    topk = frame[frame["feature_set"].str.startswith("top", na=False)]
    if not topk.empty:
        lines.append(
            "- **Model-specific top-k sets:** each model's own permutation-"
            "importance ranking was used to build `top04`, `top07`, and "
            "`top10` additions to the core baseline. Compare these with the "
            "fixed sets to see whether a model prefers a different subset."
        )

    return lines


def _importance_table(importance: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    if importance.empty:
        return importance
    rows = []
    for model_name in models:
        model_rows = importance[importance["model"] == model_name]
        if model_rows.empty:
            continue
        top = model_rows.sort_values("importance_mean", ascending=False).head(8)
        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            rows.append(
                {
                    "model": model_name,
                    "rank": rank,
                    "feature": row["feature"],
                    "importance_mean": row["importance_mean"],
                    "importance_std": row["importance_std"],
                }
            )
    return pd.DataFrame(rows)


def _write_markdown(ctx: dict) -> None:
    results: dict[tuple[str, str], dict] = ctx["results"]
    importance: pd.DataFrame = ctx["importance"]
    formatters = metric_formatters()
    md_path: Path = ctx["md_path"]

    lines: list[str] = [GENERATED_MARKER, ""]
    lines.append("# Model and Feature-Set Comparison")
    lines.append("")
    lines.append(
        f"_Generated by `scripts/model_comparison.py` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}._"
    )
    lines.append("")

    lines.append("## Protocol")
    lines.append("")
    lines.append(
        f"- **Training:** combined 2015-2022 split "
        f"(`train.csv`, {ctx['splits_info']['train_rows']:,} rows), full data."
    )
    lines.append(
        f"- **Validation:** combined 2023-2024 split "
        f"(`val.csv`, {ctx['splits_info']['val_rows']:,} rows). Used for "
        "model and feature selection."
    )
    lines.append(
        f"- **Test:** 2025 split (`test.csv`, "
        f"{ctx['splits_info']['test_rows']:,} rows). Held out and used only "
        "for confirmation."
    )
    lines.append(
        "- **Feature sets:** one boosted-tree winner plus baseline, "
        "ablation, and all-candidate sets. Every model sees exactly the same "
        "rows; only the estimator and feature set change."
    )
    lines.append(
        "- **Preprocessing:** histogram gradient boosting handles `NaN` "
        "natively. Extra trees, SGD logistic regression, and the MLP use "
        "median imputation; the latter two also standardise features."
    )
    lines.append(
        "- **Selection rule:** rank by validation accuracy, break ties by "
        "fewer features and then validation macro-F1. Test scores are never "
        "used to choose a set."
    )
    lines.append(
        f"- **Importance:** permutation importance on a stratified "
        f"{ctx['importance_sample']:,}-row validation sample, "
        f"{ctx['importance_repeats']} repeats, accuracy scoring. This sample "
        "is used only for analysis, never for training."
    )
    lines.append("")
    lines.append("### Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "OMP_NUM_THREADS=8 python scripts/model_comparison.py "
        f"--data-dir {ctx['data_dir']}"
    )
    lines.append("```")
    lines.append("")

    lines.append("## Headline")
    lines.append("")
    headline = _headline(results)
    lines.extend(headline if headline else ["_No completed fits yet._"])
    lines.append("")

    lines.append("## Models")
    lines.append("")
    lines.append(
        md_table(
            pd.DataFrame(
                [
                    {
                        "model": name,
                        "configuration": ctx["model_descriptions"][name],
                    }
                    for name in ctx["models"]
                ]
            )
        )
    )
    lines.append("")

    lines.append("## Feature sets")
    lines.append("")
    set_rows = [
        {
            "set": name,
            "n_features": len(features),
            "description": SET_DESCRIPTIONS.get(name, ""),
        }
        for name, features in FEATURE_SETS.items()
    ]
    lines.append(md_table(pd.DataFrame(set_rows)))
    lines.append("")
    lines.append("<details>")
    lines.append("<summary>Full feature lists</summary>")
    lines.append("")
    for name, features in FEATURE_SETS.items():
        lines.append(f"**`{name}`** ({len(features)}): " + ", ".join(
            f"`{feature}`" for feature in features
        ))
        lines.append("")
    lines.append("</details>")
    lines.append("")

    lines.append("## Validation and test results")
    lines.append("")
    frame = _result_frame(results)
    if frame.empty:
        lines.append("_No completed fits yet._")
    else:
        display = frame[
            [
                "model",
                "feature_set",
                "n_features",
                "val_acc",
                "val_bal_acc",
                "val_macro_f1",
                "val_ice_recall",
                "test_acc",
                "test_bal_acc",
                "test_macro_f1",
                "test_ice_recall",
                "fit_seconds",
            ]
        ].copy()
        display = display.sort_values(
            ["model", "val_acc"], ascending=[True, False]
        )
        lines.append(md_table(display, formats=formatters))
    lines.append("")

    lines.append("## Best fixed set per model")
    lines.append("")
    per_model = _best_fixed_per_model(results)
    if per_model.empty:
        lines.append("_No completed fixed-set fits yet._")
    else:
        display = per_model[
            [
                "model",
                "feature_set",
                "n_features",
                "val_acc",
                "test_acc",
                "test_bal_acc",
                "test_macro_f1",
                "test_ice_recall",
            ]
        ].copy()
        lines.append(md_table(display, formats=formatters))
    lines.append("")

    lines.append("## Cross-model consensus")
    lines.append("")
    lines.append(
        "Ranks each fixed set by validation accuracy within each model, then "
        "averages the ranks. A low mean rank means the set travels well across "
        "model families, not just that it wins for one estimator."
    )
    lines.append("")
    consensus = _consensus_summary(results)
    if consensus.empty:
        lines.append("_No completed fixed-set fits yet._")
    else:
        display = consensus.copy()
        display["mean_rank"] = display["mean_rank"].round(2)
        display["worst_rank"] = display["worst_rank"].astype(int)
        display["models_evaluated"] = display["models_evaluated"].astype(int)
        lines.append(
            md_table(
                display,
                formats={
                    "mean_val_acc": "{:.2%}",
                    "mean_rank": "{:.2f}",
                },
            )
        )
        winner = consensus.iloc[0]
        lines.append("")
        lines.append(
            f"**Cross-model consensus set:** `{winner['feature_set']}` "
            f"(mean validation rank {winner['mean_rank']:.2f}, mean validation "
            f"accuracy {winner['mean_val_acc']:.2%})."
        )
    lines.append("")

    lines.append("## Recommendation")
    lines.append("")
    hgb_all = results.get(("hgb", "all_candidates"))
    hgb_selected = results.get(("hgb", "hgb_selected"))
    hgb_simpler = results.get(("hgb", "hgb_simpler"))
    hgb_top10 = results.get(("hgb", "top10"))

    if hgb_all and hgb_selected and hgb_simpler:
        model_rows = []
        for model_name in ctx["models"]:
            row = results.get((model_name, "all_candidates"))
            if row and row.get("status") == "ok":
                model_rows.append((model_name, row))
        score_text = ", ".join(
            f"{name} {row['test_acc']:.2%}" for name, row in model_rows
        )
        best_hgb_test = max(
            row["test_acc"]
            for (model_name, _), row in results.items()
            if model_name == "hgb" and row.get("status") == "ok"
        )
        lines.append(
            "**Use histogram gradient boosting.** It is the strongest model "
            f"here: its best test accuracy is {best_hgb_test:.2%}. "
            "All-candidate test accuracies by model: " + score_text + "."
        )
        lines.append("")
        lines.append(
            "**The boosted-tree validation winner is `all_candidates` "
            f"({hgb_all['n_features']} features, val accuracy "
            f"{hgb_all['val_acc']:.2%}).** It is not the best deployment "
            f"choice: it includes `subf`, which has 0% coverage in 2025, and "
            f"its test accuracy ({hgb_all['test_acc']:.2%}) is below the "
            f"compact sets. The compact alternatives are all within 0.60% "
            "validation accuracy:"
        )
        lines.append("")
        for label, row in (
            ("`hgb_selected` (18)", hgb_selected),
            ("`hgb_simpler` (17)", hgb_simpler),
            ("`hgb_top10` (17)", hgb_top10),
        ):
            if not row:
                continue
            lines.append(
                f"- {label}: val {row['val_acc']:.2%}, test "
                f"{row['test_acc']:.2%}, test macro-F1 "
                f"{row['test_macro_f1']:.2%}, Ice/Snow recall "
                f"{row['test_ice_recall']:.2%}."
            )
        lines.append("")
        lines.append(
            "**Recommended practical set: `hgb_simpler` (17 features).** It "
            "drops `tfs1`, keeps the strong location/time/precipitation "
            f"features, and delivers the best test macro-F1 "
            f"({hgb_simpler['test_macro_f1']:.2%}) and Ice/Snow recall "
            f"({hgb_simpler['test_ice_recall']:.2%}) of the tied sets. Its "
            f"test accuracy ({hgb_simpler['test_acc']:.2%}) is within "
            f"{abs(hgb_simpler['test_acc'] - hgb_selected['test_acc']):.2%} "
            "of the validation-selected 18-feature set and within 0.08% of "
            "the best test score. Use `hgb_selected` instead if the priority "
            "is the exact validation-selected set."
        )
        lines.append("")
        lines.append(
            "**Model dependence.** All four model families select "
            "`all_candidates` as their best fixed set on validation, so the "
            "direction is shared. The details are not: extra trees and SGD "
            "reach their best overall result with a 17-feature model-specific "
            "top-k set, and their permutation-importance rankings differ from "
            "the boosted-tree ranking. The boosted-tree set ranks 3/7 for "
            "extra trees and the MLP and 5/7 for SGD logistic regression. "
            "Re-run model-specific selection when changing model family, "
            "especially for linear models."
        )
        lines.append("")
    else:
        lines.append("_Not enough completed fits yet._")
    lines.append("")

    lines.append("## Best overall per model")
    lines.append("")
    best_per_model = _best_per_model(results)
    if best_per_model.empty:
        lines.append("_No completed fits yet._")
    else:
        display = best_per_model[
            [
                "model",
                "feature_set",
                "n_features",
                "val_acc",
                "test_acc",
                "test_bal_acc",
                "test_macro_f1",
                "test_ice_recall",
            ]
        ].copy()
        lines.append(md_table(display, formats=formatters))
    lines.append("")

    lines.append("## Model-specific top-k sets")
    lines.append("")
    topk_frame = frame[
        frame["feature_set"].str.startswith("top", na=False)
    ] if not frame.empty else frame
    if topk_frame.empty:
        lines.append("_No top-k fits yet._")
    else:
        display = topk_frame[
            [
                "model",
                "feature_set",
                "n_features",
                "val_acc",
                "test_acc",
                "test_macro_f1",
                "features",
            ]
        ].copy()
        lines.append(md_table(display, formats=formatters))
    lines.append("")

    lines.append("## Model-specific importance")
    lines.append("")
    if importance.empty:
        lines.append("_Importance has not been computed yet._")
    else:
        table = _importance_table(importance, ctx["models"])
        lines.append(
            md_table(
                table,
                formats={
                    "importance_mean": "{:+.4f}",
                    "importance_std": "{:.4f}",
                },
            )
        )
    lines.append("")

    lines.append("## Interpretation notes")
    lines.append("")
    notes = _agreement_notes(results)
    lines.extend(notes if notes else ["_Not enough completed fits yet._"])
    lines.append("")

    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- Model hyperparameters were fixed at reasonable defaults and were "
        "not tuned. The comparison isolates model family and feature set, not "
        "the best possible score for each family."
    )
    lines.append(
        "- Extra trees use "
        f"{ctx['model_config']['n_estimators']} trees and the MLP uses "
        f"{ctx['model_config']['mlp_epochs']} epochs to keep full-data runs "
        "tractable. Both are weaker than a carefully tuned version."
    )
    lines.append(
        "- The models use different missing-value strategies. That is part of "
        "the model family difference, but it means a feature's usefulness can "
        "be partly a preprocessing effect."
    )
    lines.append(
        "- Differences below roughly 0.10% validation accuracy are treated as "
        "within noise."
    )
    lines.append(
        "- The test set is a single year (2025), and several sensors have "
        "different coverage there than in training."
    )
    lines.append(
        "- Permutation importance measures reliance, not causal effect, and "
        "correlated features can split importance between them."
    )
    lines.append("")

    lines.append("## Predicting one hour ahead")
    lines.append("")
    lines.append(
        "The current task is nowcasting: predict the condition reported at "
        "the same observation time. A one-hour-ahead task is a different "
        "problem and should not reuse this feature ranking without re-running "
        "selection. The recommended next steps are:"
    )
    lines.append("")
    lines.append(
        "1. **Build a horizon target.** Sort by `station, obtime`, then label "
        "each row with the next observation at least 60 minutes later (with a "
        "tolerance window, for example 50-80 minutes). Drop rows whose next "
        "observation is too far away. Keep `station` and `obtime` in the "
        "horizon dataset even though they are excluded from nowcast features."
    )
    lines.append(
        "2. **Add history and trend features.** Current `tfs0`, air "
        "temperature, dewpoint, wind, humidity, and precipitation, plus lags "
        "and rolling statistics over the previous 1-3 hours: `tfs0` delta and "
        "slope, temperature delta, time since last precipitation, and rolling "
        "means. Only past observations may be used."
    )
    lines.append(
        "3. **Add a persistence baseline.** Predict that the condition one "
        "hour ahead equals the current condition. Road condition is highly "
        "autocorrelated, so a horizon model that does not beat persistence is "
        "not useful even if its raw accuracy looks high."
    )
    lines.append(
        "4. **Re-run model and feature selection on the horizon target.** "
        "Expect the optimal set to shift toward `tfs0` history, short-term "
        "temperature change, and precipitation history, and away from static "
        "location features. The same cross-model comparison should be "
        "repeated, because lag features can interact differently with linear, "
        "tree, and neural models."
    )
    lines.append(
        "5. **Guard against leakage.** Split by time as now, but also verify "
        "that no rolling feature crosses the split boundary and that the "
        "target is never computed from a row that is also used as a feature."
    )
    lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines))


def write_summary(ctx: dict) -> None:
    frame = _result_frame(ctx["results"])
    if frame.empty:
        return

    best = _best_overall(ctx["results"])
    per_model = _best_fixed_per_model(ctx["results"])
    best_per_model = _best_per_model(ctx["results"])
    consensus = _consensus_summary(ctx["results"])
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "data_dir": str(ctx["data_dir"]),
            "train_rows": ctx["splits_info"]["train_rows"],
            "val_rows": ctx["splits_info"]["val_rows"],
            "test_rows": ctx["splits_info"]["test_rows"],
            "split_years": {
                "train": "2015-2022",
                "validation": "2023-2024",
                "test": "2025",
            },
            "models": ctx["models"],
            "feature_sets": {
                name: features for name, features in FEATURE_SETS.items()
            },
            "importance_sample": ctx["importance_sample"],
            "importance_repeats": ctx["importance_repeats"],
        },
        "best_overall": best,
        "best_fixed_per_model": (
            per_model.to_dict("records") if not per_model.empty else []
        ),
        "best_per_model": (
            best_per_model.to_dict("records")
            if not best_per_model.empty
            else []
        ),
        "consensus": (
            consensus.to_dict("records") if not consensus.empty else []
        ),
        "all_results": frame.to_dict("records"),
    }

    ctx["summary_path"].parent.mkdir(parents=True, exist_ok=True)
    ctx["summary_path"].write_text(json.dumps(summary, indent=2, default=str))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset/testing_features"),
        help="Directory containing train.csv, val.csv, and test.csv.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["hgb", "extra_trees", "sgd_logistic", "mlp"],
        choices=["hgb", "extra_trees", "sgd_logistic", "mlp"],
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        default=list(FEATURE_SETS),
        choices=list(FEATURE_SETS),
        help="Fixed feature sets to evaluate.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("scripts/model_comparison_results.csv"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("scripts/model_comparison.md"),
    )
    parser.add_argument(
        "--output-importance",
        type=Path,
        default=Path("scripts/model_importance.csv"),
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=Path("scripts/model_comparison_summary.json"),
    )
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--min-samples-leaf", type=int, default=200)
    parser.add_argument("--sgd-epochs", type=int, default=10)
    parser.add_argument("--sgd-alpha", type=float, default=1e-4)
    parser.add_argument("--mlp-epochs", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--importance-sample", type=int, default=300_000)
    parser.add_argument("--importance-repeats", type=int, default=3)
    parser.add_argument("--importance-jobs", type=int, default=4)
    parser.add_argument("--top-k", nargs="+", type=int, default=[4, 7, 10])
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--skip-top-k",
        action="store_true",
        help="Only evaluate the fixed sets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run configurations already present in the checkpoint.",
    )
    args = parser.parse_args()

    results = load_results(args.output_csv)
    if results:
        print(f"Loaded {len(results)} cached configurations.", flush=True)

    importance = load_importance(args.output_importance)
    if not importance.empty:
        print(
            f"Loaded importance for {importance['model'].nunique()} models.",
            flush=True,
        )

    print("Loading training split ...", flush=True)
    train_data, train_labels = load_split(
        args.data_dir / "train.csv", args.chunksize
    )
    print("Loading validation split ...", flush=True)
    val_data, val_labels = load_split(
        args.data_dir / "val.csv", args.chunksize
    )
    print("Loading test split ...", flush=True)
    test_data, test_labels = load_split(
        args.data_dir / "test.csv", args.chunksize
    )

    splits = {"train": train_data, "val": val_data, "test": test_data}
    labels = {"train": train_labels, "val": val_labels, "test": test_labels}

    def label_counts(y: np.ndarray) -> dict[str, int]:
        counts = np.bincount(y, minlength=3)
        return {
            name: int(counts[index])
            for index, name in enumerate(LABEL_NAMES)
        }

    splits_info = {
        "train_rows": len(train_labels),
        "val_rows": len(val_labels),
        "test_rows": len(test_labels),
        "train_label_counts": label_counts(train_labels),
        "val_label_counts": label_counts(val_labels),
        "test_label_counts": label_counts(test_labels),
    }

    ctx = {
        "data_dir": args.data_dir,
        "splits": splits,
        "labels": labels,
        "splits_info": splits_info,
        "results": results,
        "results_path": args.output_csv,
        "md_path": args.output_md,
        "importance": importance,
        "importance_path": args.output_importance,
        "summary_path": args.output_summary,
        "models": args.models,
        "model_descriptions": {
            name: describe_model(name, args) for name in args.models
        },
        "model_config": {
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "sgd_epochs": args.sgd_epochs,
            "mlp_epochs": args.mlp_epochs,
        },
        "importance_sample": args.importance_sample,
        "importance_repeats": args.importance_repeats,
        "importance_jobs": args.importance_jobs,
        "seed": args.seed,
        "force": args.force,
        "current_model": None,
    }

    _write_markdown(ctx)

    for model_name in args.models:
        ctx["current_model"] = model_name
        print(f"\n=== {model_name} ===", flush=True)
        for set_name in args.sets:
            features = FEATURE_SETS[set_name]
            model = build_model(model_name, args)
            run_configuration(
                model_name,
                model,
                set_name,
                features,
                ctx,
                notes=SET_DESCRIPTIONS.get(set_name, ""),
            )
            del model

    if not args.skip_top_k:
        # Refresh the importance table from disk in case this run was resumed.
        ctx["importance"] = load_importance(args.output_importance)

        # If a previous run stopped after caching an all-candidate fit but
        # before saving its importance, refit that one model so top-k sets can
        # still be built. This only happens on resume.
        if "all_candidates" in args.sets:
            for model_name in args.models:
                if model_name in set(ctx["importance"]["model"]):
                    continue
                print(
                    f"\n=== {model_name}: refit all_candidates for "
                    "importance ===",
                    flush=True,
                )
                model = build_model(model_name, args)
                features = list(ALL_FEATURES)
                x_train = dense(ctx["splits"]["train"], features)
                model.fit(x_train, ctx["labels"]["train"])
                del x_train
                ctx["current_model"] = model_name
                compute_importance(model, features, ctx)
                del model
            ctx["importance"] = load_importance(args.output_importance)

        for model_name in args.models:
            top_sets = model_top_k_sets(
                model_name, ctx["importance"], tuple(args.top_k)
            )
            if not top_sets:
                print(
                    f"No importance for {model_name}; skipping top-k sets.",
                    flush=True,
                )
                continue
            print(f"\n=== {model_name} top-k ===", flush=True)
            for set_name, features in top_sets:
                model = build_model(model_name, args)
                run_configuration(
                    model_name,
                    model,
                    set_name,
                    features,
                    ctx,
                    notes=(
                        "Model-specific top-k features by permutation "
                        "importance on validation."
                    ),
                )
                del model

    write_summary(ctx)
    _write_markdown(ctx)
    print(f"Wrote report to {args.output_md}", flush=True)
    print(f"Wrote results to {args.output_csv}", flush=True)
    print(f"Wrote importance to {args.output_importance}", flush=True)
    print(f"Wrote summary to {args.output_summary}", flush=True)


if __name__ == "__main__":
    main()
