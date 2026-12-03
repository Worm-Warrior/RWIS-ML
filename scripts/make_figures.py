#!/usr/bin/env python3
"""Generate presentation figures from the RWIS result files.

Reads whatever result files are present and writes PNGs to reports/figures/.
Missing inputs are skipped with a message, so this can be run repeatedly as
each stage of the project finishes.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "reports" / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

C_DRY, C_WET, C_ICE = "#4C78A8", "#54A24B", "#E45756"
C_VAL, C_TEST = "#4C78A8", "#F58518"


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------------------


def fig_ablation() -> None:
    df = read_csv(SCRIPTS / "feature_results.csv")
    if df is None:
        return print("skip ablation: no feature_results.csv")
    x = df[(df.stage == "stage1_add_one_in") & (df.status == "ok")].copy()
    x["feature"] = x.config.str.replace("core+", "", regex=False)
    x = x[x.feature != "core"].sort_values("delta_val_acc")

    fig, ax = plt.subplots(figsize=(8, 6))
    ypos = np.arange(len(x))
    ax.barh(ypos - 0.2, x.delta_val_acc * 100, height=0.4, color=C_VAL, label="Validation")
    ax.barh(ypos + 0.2, x.delta_test_acc * 100, height=0.4, color=C_TEST, label="Test")
    ax.set_yticks(ypos)
    ax.set_yticklabels(x.feature)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Accuracy change vs core baseline (percentage points)")
    ax.set_title("Standalone feature impact (added to 7-feature core)")
    ax.legend()
    save(fig, "fig_ablation.png")


def fig_feature_importance() -> None:
    df = read_csv(SCRIPTS / "model_importance.csv")
    if df is None:
        return print("skip importance: no model_importance.csv")
    hgb = df[df.model == "hgb"].sort_values("importance_mean", ascending=False).head(15)
    hgb = hgb.sort_values("importance_mean")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(hgb.feature, hgb.importance_mean, xerr=hgb.importance_std, color=C_VAL)
    ax.set_xlabel("Permutation importance (accuracy drop)")
    ax.set_title("HGB feature reliance (validation sample)")
    save(fig, "fig_feature_importance.png")


def fig_importance_heatmap() -> None:
    df = read_csv(SCRIPTS / "model_importance.csv")
    if df is None:
        return print("skip heatmap: no model_importance.csv")
    models = ["hgb", "mlp", "extra_trees", "sgd_logistic"]
    df = df[df.model.isin(models)]
    top = (
        df.groupby("feature").importance_mean.max().sort_values(ascending=False).head(14)
    )
    pivot = df.pivot_table(index="feature", columns="model", values="importance_mean")
    pivot = pivot.loc[top.index, [m for m in models if m in pivot.columns]]

    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Permutation importance")
    ax.set_title("Feature reliance by model")
    save(fig, "fig_importance_heatmap.png")


def fig_model_metrics() -> None:
    df = read_csv(SCRIPTS / "model_comparison_results.csv")
    if df is None:
        return print("skip model metrics: no model_comparison_results.csv")
    # Best validation-selected fixed set per model.
    fixed = df[df.feature_set.isin(
        ["core", "weather_time", "hgb_simpler", "hgb_selected", "no_pcpn",
         "no_location", "all_candidates"]
    )]
    best = fixed.sort_values("val_acc").groupby("model").tail(1).sort_values("test_acc")
    models = best.model.tolist()
    x = np.arange(len(models))
    w = 0.27

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, best.test_acc * 100, w, label="Test accuracy", color=C_VAL)
    ax.bar(x, best.test_bal_acc * 100, w, label="Test balanced acc.", color="#8CD17D")
    ax.bar(x + w, best.test_ice_recall * 100, w, label="Test Ice/Snow recall", color=C_ICE)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 100)
    ax.set_title("Model comparison (best validation-selected set per model)")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "fig_model_metrics.png")


def fig_recall_compare() -> None:
    df = read_csv(SCRIPTS / "model_comparison_results.csv")
    if df is None:
        return print("skip recall: no model_comparison_results.csv")
    picks = [
        ("hgb", "core", "Baseline (7 feat)"),
        ("hgb", "hgb_simpler", "Recommended (17 feat)"),
        ("mlp", "all_candidates", "MLP (27 feat)"),
    ]
    rows = []
    for model, fset, label in picks:
        r = df[(df.model == model) & (df.feature_set == fset)]
        if len(r):
            r = r.iloc[0]
            rows.append((label, r.test_dry_recall, r.test_wet_recall, r.test_ice_recall))
    if not rows:
        return
    labels = [r[0] for r in rows]
    x = np.arange(len(rows))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, [r[1] * 100 for r in rows], w, label="Dry", color=C_DRY)
    ax.bar(x, [r[2] * 100 for r in rows], w, label="Wet", color=C_WET)
    ax.bar(x + w, [r[3] * 100 for r in rows], w, label="Ice/Snow", color=C_ICE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("2025 test recall (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Per-class recall: baseline vs recommended vs MLP")
    ax.legend(ncol=3, fontsize=9)
    save(fig, "fig_recall_compare.png")


def fig_tuning() -> None:
    df = read_csv(SCRIPTS / "hgb_tuning.csv")
    if df is None:
        return print("skip tuning: no hgb_tuning.csv")
    df = df.dropna(subset=["val_acc", "val_macro_f1"])
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(
        df.val_acc * 100, df.val_macro_f1 * 100,
        c=[C_ICE if str(c) == "balanced" else C_VAL for c in df.class_weight],
        s=60, alpha=0.85, edgecolor="k", linewidth=0.4,
    )
    best = df.loc[df.val_macro_f1.idxmax()]
    ax.scatter([best.val_acc * 100], [best.val_macro_f1 * 100],
               s=200, facecolors="none", edgecolors="k", linewidths=1.5)
    ax.annotate("best macro-F1", (best.val_acc * 100, best.val_macro_f1 * 100),
                textcoords="offset points", xytext=(8, -12))
    ax.set_xlabel("Validation accuracy (%)")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title("HGB tuning: accuracy vs macro-F1 (blue = none, red = balanced)")
    save(fig, "fig_tuning.png")


def _overall_from(path: Path):
    j = read_json(path)
    if not j:
        return None
    return j.get("overall")


def fig_year_compare() -> None:
    y2025 = _overall_from(SCRIPTS / "final_2025_metrics.json")
    y2026 = _overall_from(SCRIPTS / "holdout_2026_metrics.json")
    if not y2025 or not y2026:
        return print("skip year compare: need final_2025_metrics.json and holdout_2026_metrics.json")
    metrics = ["acc", "bal_acc", "macro_f1"]
    names = ["Accuracy", "Balanced acc.", "Macro-F1"]
    recalls = ["dry_recall", "wet_recall", "ice_recall"]
    rnames = ["Dry", "Wet", "Ice/Snow"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(metrics)); w = 0.38
    axes[0].bar(x - w/2, [y2025[m]*100 for m in metrics], w, label="2025", color=C_VAL)
    axes[0].bar(x + w/2, [y2026[m]*100 for m in metrics], w, label="2026", color=C_TEST)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names)
    axes[0].set_ylim(0, 100); axes[0].set_ylabel("Percent")
    axes[0].set_title("Overall metrics"); axes[0].legend()

    x = np.arange(len(recalls)); w = 0.38
    axes[1].bar(x - w/2, [y2025[m]*100 for m in recalls], w, label="2025", color=C_VAL)
    axes[1].bar(x + w/2, [y2026[m]*100 for m in recalls], w, label="2026", color=C_TEST)
    axes[1].set_xticks(x); axes[1].set_xticklabels(rnames)
    axes[1].set_ylim(0, 100); axes[1].set_ylabel("Recall (%)")
    axes[1].set_title("Per-class recall"); axes[1].legend()
    fig.suptitle("Held-out year comparison (same model settings)")
    save(fig, "fig_year_compare.png")


def fig_2026_by_month() -> None:
    j = read_json(SCRIPTS / "holdout_2026_metrics.json")
    if not j or "by_month" not in j:
        return print("skip 2026 by month: no holdout_2026_metrics.json")
    months = sorted((int(k), v) for k, v in j["by_month"].items())
    months = [(m, v) for m, v in months if v.get("n", 0) > 0]
    if not months:
        return
    lab = [m for m, _ in months]
    acc = [v.get("acc", np.nan) * 100 for _, v in months]
    ice = [v.get("ice_recall", np.nan) * 100 for _, v in months]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(lab, acc, "-o", color=C_VAL, label="Accuracy")
    ax.plot(lab, ice, "-o", color=C_ICE, label="Ice/Snow recall")
    ax.set_xticks(lab)
    ax.set_xlabel("Month (2026)")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 100)
    ax.set_title("2026 performance by month")
    ax.legend()
    save(fig, "fig_2026_by_month.png")


def fig_threshold_frontier() -> None:
    df = read_csv(SCRIPTS / "threshold_frontier.csv")
    if df is None:
        return print("skip frontier: no threshold_frontier.csv")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(df.acc * 100, df.macro_f1 * 100, c=df.ice_recall * 100,
                    cmap="viridis", s=55, edgecolor="k", linewidth=0.3)
    best = df.loc[df.macro_f1.idxmax()]
    ax.scatter([best.acc * 100], [best.macro_f1 * 100], s=220, facecolors="none",
               edgecolors="red", linewidths=1.6)
    ax.annotate("best macro-F1", (best.acc * 100, best.macro_f1 * 100),
                textcoords="offset points", xytext=(8, -12), color="red")
    fig.colorbar(sc, ax=ax, label="Ice/Snow recall (%)")
    ax.set_xlabel("2025 accuracy (%)")
    ax.set_ylabel("2025 macro-F1 (%)")
    ax.set_title("Operating-point frontier from probability reweighting (2025)")
    save(fig, "fig_threshold_frontier.png")


def fig_tuned_vs_untuned() -> None:
    tuned = _overall_from(SCRIPTS / "final_2025_metrics.json")
    base = _overall_from(SCRIPTS / "untuned_2025_metrics.json")
    if not tuned or not base:
        return print("skip tuned vs untuned: need final_2025_metrics.json and untuned_2025_metrics.json")
    metrics = ["acc", "macro_f1", "dry_recall", "wet_recall", "ice_recall"]
    names = ["Accuracy", "Macro-F1", "Dry rec.", "Wet rec.", "Ice rec."]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(metrics)); w = 0.38
    ax.bar(x - w/2, [base[m]*100 for m in metrics], w, label="Untuned", color="#B0B0B0")
    ax.bar(x + w/2, [tuned[m]*100 for m in metrics], w, label="Tuned", color=C_VAL)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 100); ax.set_ylabel("2025 test (%)")
    ax.set_title("Tuned vs untuned HGB on the 2025 test set (trained 2015-2024)")
    ax.legend()
    save(fig, "fig_tuned_vs_untuned.png")


def main() -> None:
    fig_ablation()
    fig_feature_importance()
    fig_importance_heatmap()
    fig_model_metrics()
    fig_recall_compare()
    fig_tuning()
    fig_threshold_frontier()
    fig_tuned_vs_untuned()
    fig_year_compare()
    fig_2026_by_month()


if __name__ == "__main__":
    main()
