# RWIS Road Condition Prediction

Predict whether an Iowa road is **Dry**, **Wet**, or **Ice/Snow** from Iowa DOT
RWIS weather and pavement-sensor data (Iowa Environmental Mesonet), and compare
which features and model families actually help.

- **Data:** Iowa DOT RWIS via IEM, 2015–2025 (+ 2026 external test)
- **Task:** 3-class nowcast (predicts the condition at the observation time)
- **Split:** train 2015–2022 · validate 2023–2024 · test 2025 · external 2026
- **Best model:** HistGradientBoostingClassifier, 17 features → **80.4% accuracy
  on 2026**, well above the 68.7% majority-class baseline

---

## Requirements

- **Python 3.8+** with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`
  (see `requirements.txt`).
- **RAM:** ~16 GB is enough to hold the full training split. No GPU required.
- The heavy fits run faster with multiple threads; set `OMP_NUM_THREADS=8`.

Environment options:

```bash
# Option A: Nix (matches the dev environment used here)
nix develop

# Option B: pip
pip install -r requirements.txt
```

All commands below are run **from the repository root**.

---

## Repository layout

```
wrangle_data.py            Clean raw yearly files into modeling-ready CSVs
download_rwis_data.sh      Download a date range from IEM
requirements.txt           Python dependencies

scripts/
  build_training_table.py  Combine cleaned years + build time-based splits
  feature_testing.py       Feature-ablation sweep (resumable)
  model_comparison.py      Cross-model comparison (resumable)
  tune_hgb.py              Random-search tuning + full-data refit
  train_final_model.py     Train and save the frozen model
  evaluate_holdout.py      Score a frozen model on a held-out split
  tune_thresholds.py       Class-prior / operating-point sweep
  make_figures.py          Generate figures from the result files
```

> Note: `dataset/` (~31 GB) and `model_output/` are **included in this folder**
> but **not tracked by git** (see `.gitignore`). The prepared splits and the
> frozen model are already present, so training and evaluation run out of the
> box; the download/clean steps below are only needed to regenerate from scratch.

---

## Approach

- **Baseline:** 7 core features (`tmpf, dwpf, drct, sknt, gust, relh, tfs0`) with
  `HistGradientBoostingClassifier`.
- **Feature selection:** a 5-stage funnel — add one feature, stack the winners,
  remove one at a time, then trim — selected **17 features** on validation accuracy.
- **Models compared:** HGB, extra trees, SGD logistic regression, and an MLP.
  Same rows and same feature sets; only preprocessing differs — HGB uses `NaN`
  directly, the others use median imputation, and the linear/neural models also
  standardize.
- **Tuning:** random search over HGB hyperparameters, selected by validation
  macro-F1, then refit on full data.
- **Splits:** chronological — train 2015–2022, validate 2023–2024, test 2025,
  external 2026. The test years are never used for selection.

---

## Quick start

> **The prepared datasets and the trained model are included in this folder**, so
> the project runs out of the box. To reproduce the reported results, use
> **Steps 7–8**; to score the included frozen model without retraining, run
> `scripts/evaluate_holdout.py` against `dataset/testing_features/test.csv` and
> `dataset/testing_features_2026/rwis_2026_clean.csv`.
>
> Steps 1–3 rebuild the datasets from the raw downloaded files and are
> **optional** — the cleaned splits are already present.

### 1. (Optional) Download the raw data

```bash
# IA_RWIS, one file per calendar year: dataset/rwis_data_YYYY.txt
./download_rwis_data.sh dataset 2015-01-01 2025-12-31
./download_rwis_data.sh dataset 2026-01-01 2026-12-01   # external test year
```

### 2. (Optional) Clean the data

```bash
# Compact modeling columns -> dataset/clean/
python wrangle_data.py

# Full-information columns (keeps tfs1-tfs3, subf, pcpn, vsby, feel, ...)
python wrangle_data.py --dataset-dir dataset \
  --output-dir dataset/testing_features --keep-all-columns

# 2026 only (for the external test)
python wrangle_data.py --dataset-dir dataset \
  --output-dir dataset/testing_features_2026 --keep-all-columns --years 2026
```

### 3. (Optional) Build the time-based splits

```bash
python scripts/build_training_table.py \
  --clean-dir dataset/testing_features \
  --out-dir dataset/testing_features --format csv
```

This writes `train.csv` (2015–2022), `val.csv` (2023–2024), and `test.csv` (2025).

### 4. Feature ablation sweep

```bash
OMP_NUM_THREADS=8 python scripts/feature_testing.py \
  --data-dir dataset/testing_features
```

Writes `scripts/feature_testing.md`, `scripts/feature_results.csv`,
`scripts/feature_coverage.csv`, `scripts/feature_results_summary.json`.

### 5. Cross-model comparison

```bash
OMP_NUM_THREADS=8 python scripts/model_comparison.py \
  --data-dir dataset/testing_features
```

Writes `scripts/model_comparison.md`, `scripts/model_comparison_results.csv`,
`scripts/model_importance.csv`, `scripts/model_comparison_summary.json`.

### 6. Tune the model

```bash
# Random search on a subsample, then refit the top 3 on full data
OMP_NUM_THREADS=8 python scripts/tune_hgb.py search \
  --n-configs 20 --subsample 5000000 --feature-set hgb_simpler
OMP_NUM_THREADS=8 python scripts/tune_hgb.py refit --top 3
```

Writes `scripts/hgb_tuning.csv` and `scripts/hgb_tuning_refit.csv`.

### 7. Train, freeze, and evaluate the final model

```bash
# Train on 2015-2024 with the tuned config
OMP_NUM_THREADS=8 python scripts/train_final_model.py --train-splits train val \
  --learning-rate 0.15 --max-iter 500 --max-leaf-nodes 63 \
  --min-samples-leaf 20 --l2-regularization 1.0 \
  --out model_output/final_hgb.joblib

# Score the held-out years
python scripts/evaluate_holdout.py --model model_output/final_hgb.joblib \
  --data dataset/testing_features/test.csv \
  --out scripts/final_2025_metrics.json
python scripts/evaluate_holdout.py --model model_output/final_hgb.joblib \
  --data dataset/testing_features_2026/rwis_2026_clean.csv \
  --out scripts/holdout_2026_metrics.json

# Operating-point / tradeoff sweep
python scripts/tune_thresholds.py --model model_output/final_hgb.joblib \
  --split test --out scripts/threshold_frontier.csv
```

### 8. (Optional) Generate figures

```bash
python scripts/make_figures.py          # -> reports/figures/*.png
```

---

## Outputs

Each script writes its results where it runs from: result CSVs and JSONs under
`scripts/`, figures under `reports/figures/` (created on first run), and the
frozen model under `model_output/`.

---

## Headline results

| Model | Features | Val acc | Test acc (2025) | Test macro-F1 | Ice/Snow recall |
|---|---|---:|---:|---:|---:|
| Core baseline | 7 | 80.90% | 76.50% | 66.11% | 65.66% |
| Recommended | 17 | 86.60% | 81.02% | 72.49% | 65.17% |
| Tuned (2015–2024) | 17 | — | 86.33% | 80.22% | 70.71% |
| **Tuned, external 2026** | **17** | — | **80.38%** | **73.47%** | **69.42%** |

Baselines on 2026: majority class 68.7%, simple physical rule 65.2%.

---

## Notes and caveats

- **Time-based splits, not random** — neighboring observations from the same
  station are highly correlated, so a random split would overstate accuracy.
- **Nowcast, not a forecast** — the model uses current pavement temperature; a
  one-hour forecast needs lag/rolling features.
- **Missing values** — the `-99` sentinel is converted to `NaN`; histogram
  gradient boosting handles `NaN` natively. Rows are only dropped when the
  **label** is missing.
- **Coverage shifts** — several sensors (`subf`, `vsby`, `tfs2`, `tfs3`) have
  low or zero coverage in recent years, which is why they are excluded.
- **2026 is partial** (Jan 1 – Dec 1) and never used for tuning.

For the exact experiment steps, see the scripts in `scripts/` — each file's
top docstring explains what it does and how to run it.
