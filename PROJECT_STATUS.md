# RWIS Road Condition Prediction — Project Status

**Last updated:** 2026-12-02  
**Repository:** `/home/harry/Programming/RWIS-ML`  
**Branch / commit:** `master` (finalization work on top of `02a1602`)  
**Status:** Finalized. Model tuned and frozen, external 2026 holdout evaluated, report and figures produced.

---

## Finalization update (2026-12-02)

The project was finalized with a tuned model and an external 2026 test. See
`reports/FINAL_RESULTS.md` for the full ledger, `report/RWIS_Report.tex` for the
written report, and `reports/SLIDES.md` for the 8-minute deck.

- **Tuned HGB (17 features):** learning rate 0.15, 500 iterations, 63 leaves,
  min leaf 20, L2 1.0, no class weighting. Selected by validation macro-F1.
- **2025 confirmation (trained 2015-2024):** accuracy 86.33%, macro-F1 80.22%,
  Wet recall 71.9%, Ice/Snow recall 70.7%.
- **2026 external holdout (frozen model):** accuracy 80.38%, macro-F1 73.47%,
  Wet recall 62.2%, Ice/Snow recall 69.4%. Baselines: majority 68.7%, rule 65.2%.
- **Main new finding:** extending the training window to 2015-2024 raises 2025
  test accuracy from 81.0% to 85.7% (untuned), a drift effect; tuning adds ~0.6
  points on top.
- **New scripts:** `train_final_model.py`, `evaluate_holdout.py`, `tune_hgb.py`,
  `tune_thresholds.py`, `make_figures.py`.
- **Figures:** `reports/figures/` (10 charts). **2026 data:** downloaded and
  cleaned into `dataset/testing_features_2026/` (gitignored).

---

## 1. Project overview

The project predicts the road surface condition at Iowa DOT RWIS stations using weather and pavement-sensor observations from the Iowa Environmental Mesonet.

The target is a three-class label:

| Class | Meaning |
|---|---|
| `Dry` | Dry pavement |
| `Wet` | Moist, damp, wet, trace moisture, chemically wet |
| `Ice/Snow` | Frost, ice, snow, and related watch/warning labels |

The current model is a **nowcast / sensor-fusion model**: it predicts the condition at the same observation time using current sensor readings. A one-hour-ahead forecast was considered but is **not required for this project** and is currently out of scope.

### Primary goals

- Measure which raw and engineered features actually improve accuracy.
- Compare model families and determine whether the best feature set changes by model.
- Use full data, not row subsampling, for all reported configurations.
- Keep the work reproducible and mergeable into `master`.
- Evaluate the frozen model on newer, unseen data such as 2026.

---

## 2. Data

### Raw data

Yearly RWIS text files are stored in `dataset/`:

```text
dataset/rwis_data_2015.txt
dataset/rwis_data_2016.txt
...
dataset/rwis_data_2025.txt
```

The raw files contain station metadata, observation time, weather variables, pavement sensor fields, and pavement condition text labels.

### Cleaned data

`wrangle_data.py` is the canonical cleaning pipeline. It:

1. Reads each annual raw RWIS file.
2. Keeps the relevant columns.
3. Removes duplicate station/time rows.
4. Parses `obtime` as UTC timestamps.
5. Replaces numeric `-99` sentinel values with `NaN`.
6. Normalizes label spellings and maps them into the three target classes.
7. Drops rows with invalid or missing labels.
8. Writes per-year cleaned CSVs and summary files.

Cleaned outputs exist in:

- `dataset/clean/` — compact modeling columns.
- `dataset/testing_features/` — full-information feature-engineering columns.

The `testing_features` dataset keeps additional sensor columns such as `tfs1`, `tfs2`, `tfs3`, `subf`, `pcpn`, `vsby`, and `feel`.

### Combined splits

`scripts/build_training_table.py` combines the yearly files and creates time-based splits:

| Split | Years | Rows |
|---|---|---:|
| Train | 2015–2022 | 22,391,042 |
| Validation | 2023–2024 | 6,086,436 |
| Test | 2025 | 2,764,656 |
| **Total** | **2015–2025** | **31,242,134** |

Files:

- `dataset/testing_features/train.csv`
- `dataset/testing_features/val.csv`
- `dataset/testing_features/test.csv`
- `dataset/testing_features/build_manifest.json`

The split is chronological, not random, so adjacent observations from the same station do not leak across train/validation/test.

### Class distribution

| Split | Dry | Wet | Ice/Snow |
|---|---:|---:|---:|
| Train | 75.2% | 16.7% | 8.1% |
| Validation | 69.3% | 23.3% | 7.4% |
| Test (2025) | 68.1% | 23.2% | 8.6% |

The test year has a noticeably different class balance from training, so balanced accuracy, macro-F1, and per-class recall are reported alongside raw accuracy.

---

## 3. Columns and feature candidates

### Excluded by design

The following columns are not used as model inputs:

- `label` — target
- `station` — identity shortcut
- `obtime` — raw timestamp
- `obtime_year` — year shortcut
- `tfs0_text`, `tfs1_text`, `tfs2_text`, `tfs3_text` — raw condition text

### Candidate features

The sweep considered 27 candidate features:

**Core weather / pavement (7):**

```text
tmpf, dwpf, drct, sknt, gust, relh, tfs0
```

**Additional raw sensors:**

```text
tfs1, tfs2, tfs3, subf, pcpn, vsby, feel, latitude, longitude
```

**Time parts:**

```text
obtime_month, obtime_hour, obtime_minute
```

**Engineered features:**

```text
dewpoint_depression, freezing_flag,
hour_sin, hour_cos,
month_sin, month_cos,
doy_sin, doy_cos
```

All raw numeric candidates are sanitized so literal `-99` values become `NaN` before training.

---

## 4. Modeling protocol

The main comparison uses:

- **Training:** 2015–2022, full data.
- **Validation:** 2023–2024, used for feature and model selection.
- **Test:** 2025, held out for confirmation only.
- **Selection rule:** highest validation accuracy, with ties broken by fewer features and then validation macro-F1.
- **Noise threshold:** differences below about **0.10%** validation accuracy are treated as within noise.
- **No row subsampling** for reported fits. Permutation importance uses a stratified 300,000-row validation sample for analysis only.

### Fixed model for the feature sweep

```python
HistGradientBoostingClassifier(
    max_iter=100,
    early_stopping=False,
    random_state=0,
    learning_rate=0.1,
)
```

The model was held fixed so that only the feature set changed.

---

## 5. Feature ablation results

The feature sweep produced **41 configurations** across five stages:

1. Add-one-in against the core baseline.
2. Grouped and all-candidate configurations.
3. Cumulative additions in validation-rank order.
4. Backward elimination from the best cumulative set.
5. Final simplification checks.

### Key results

| Configuration | Features | Val acc | Test acc | Test bal. acc | Test macro-F1 | Test Ice/Snow recall |
|---|---:|---:|---:|---:|---:|---:|
| Core baseline | 7 | 80.90% | 76.50% | 64.15% | 66.11% | 65.66% |
| Validation-selected (`backward_minus_month_cos`) | 18 | 86.75% | 81.10% | 69.50% | 72.31% | 63.87% |
| Simplified (`final_minus_tfs1` / `hgb_simpler`) | 17 | 86.60% | 81.02% | 69.88% | 72.49% | 65.17% |
| All candidates | 27 | 87.18% | 80.82% | 69.73% | 72.31% | 63.79% |

The 17-feature simplified set gives **+4.52 pp test accuracy** and **+6.38 pp test macro-F1** over the core baseline, while Ice/Snow recall stays essentially flat (**−0.49 pp**).

### Recommended feature set (`hgb_simpler`, 17 features)

```text
tmpf
dwpf
drct
sknt
gust
relh
tfs0
longitude
latitude
hour_sin
hour_cos
month_sin
doy_sin
doy_cos
obtime_month
obtime_hour
pcpn
```

This is the 18-feature validation winner with the optional `tfs1` sensor removed.

### Feature verdicts

| Feature | Effect | Verdict |
|---|---|---|
| `longitude` | +3.10% val standalone | Strongest single addition; likely regional/station proxy |
| `latitude` | +2.94% val standalone | Strong single addition; likely regional/station proxy |
| `time_cyclical` group | +0.68% val | Helps standalone and on test |
| `obtime_month` | +0.46% val | Helps |
| `obtime_hour` | +0.27% val | Helps |
| `pcpn` | +0.18% val standalone | Weak alone, but important in combination |
| `tfs1` | +0.04% val, −1.11% test standalone | Optional; dropped from practical set |
| `vsby` | +0.04% val | Neutral, poor 2025 coverage |
| `freezing_flag` | +0.01% val | Neutral |
| `dewpoint_depression` | +0.01% val | Neutral |
| `feel` | −0.01% val | Neutral |
| `obtime_minute` | −0.02% val | Neutral |
| `tfs2` | −0.02% val | Neutral, low coverage |
| `tfs3` | −0.20% val | Not worth including |
| `tfs1 + tfs2 + tfs3` | −0.27% val | Hurts |
| `subf` | No 2025 coverage | Not testable |

Important combination effects:

- Removing `pcpn` from the 18-feature set costs about **−2.06% validation** and **−1.61% test** accuracy.
- Removing both `longitude` and `latitude` drops validation accuracy from **86.75% to 81.86%** and test accuracy from **81.10% to 77.15%**.
- The best backward-elimination variants are effectively tied; the reported winner is not uniquely superior.

### Test reference

The best 2025 test score in the feature sweep was `backward_minus_doy_cos` at **81.20%**, but it was not selected because selection was based on validation. The validation-selected set is the formal choice; the 17-feature simplified set is the practical recommendation.

---

## 6. Model comparison

A second experiment asked whether the best feature set depends on the model family.

### Models tested

| Model | Configuration |
|---|---|
| `hgb` | `HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0)`; handles `NaN` natively |
| `extra_trees` | `ExtraTreesClassifier(n_estimators=100, max_depth=16, min_samples_leaf=200, max_features='sqrt')`; median imputation |
| `sgd_logistic` | `SGDClassifier(loss='log_loss', alpha=0.0001, max_iter=10, tol=None, average=True)`; median imputation + standardization |
| `mlp` | `MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=4096, max_iter=10, early_stopping=False)`; median imputation + standardization |

### Feature sets compared

Seven fixed sets:

- `core` — 7 features
- `weather_time` — 13 features
- `hgb_simpler` — 17 features
- `hgb_selected` — 18 features
- `no_pcpn` — 17 features
- `no_location` — 16 features
- `all_candidates` — 27 features

Plus model-specific top-k sets (`top04`, `top07`, `top10`) built from each model's permutation importance.

Total fits: **40** — 4 models × 7 fixed sets, plus 4 models × 3 top-k sets.

### Best result per model

| Model | Best configuration | Features | Val acc | Test acc | Test macro-F1 | Test Ice/Snow recall |
|---|---|---:|---:|---:|---:|---:|
| `hgb` | `all_candidates` | 27 | 87.18% | 80.82% | 72.31% | 63.79% |
| `mlp` | `all_candidates` | 27 | 86.30% | 79.50% | 70.88% | 68.42% |
| `extra_trees` | `top10` | 17 | 79.36% | 75.02% | 60.09% | 55.86% |
| `sgd_logistic` | `top10` | 17 | 79.72% | 74.60% | 60.30% | 56.12% |

### Main model findings

- **HGB is the strongest overall model.**
- All four model families select `all_candidates` as their best fixed validation set, so the direction is shared.
- The details are model-dependent:
  - The HGB-selected set ranks **3/7** for extra trees and the MLP.
  - It ranks **5/7** for SGD logistic regression.
  - Extra trees and SGD reach their best overall results with model-specific 17-feature top-k sets.
- The MLP has the best Ice/Snow recall (**68.42%**) but lower overall accuracy than HGB.
- **Recommended model for deployment: HGB with the 17-feature `hgb_simpler` set.**
- Re-run model-specific feature selection if switching model family, especially for linear models.

### Permutation importance highlights

Top HGB features:

| Rank | Feature | Mean importance |
|---:|---|---:|
| 1 | `tfs0` | +0.1171 |
| 2 | `latitude` | +0.0600 |
| 3 | `longitude` | +0.0405 |
| 4 | `freezing_flag` | +0.0398 |
| 5 | `dwpf` | +0.0370 |
| 6 | `tmpf` | +0.0339 |
| 7 | `doy_cos` | +0.0212 |
| 8 | `relh` | +0.0194 |

Extra trees, SGD logistic, and the MLP produce different importance rankings, reinforcing that feature selection should be checked per model family.

---

## 7. Current recommendation

Use:

- **Model:** `HistGradientBoostingClassifier`
- **Feature set:** `hgb_simpler` (17 features)
- **Training data:** 2015–2022 for the reported comparison
- **Validation:** 2023–2024
- **Test:** 2025

Reported performance:

| Metric | Value |
|---|---:|
| Validation accuracy | 86.60% |
| Test accuracy | 81.02% |
| Test balanced accuracy | 69.88% |
| Test macro-F1 | 72.49% |
| Test Dry recall | 93.17% |
| Test Wet recall | 51.28% |
| Test Ice/Snow recall | 65.17% |

The 18-feature validation-selected set is the formal alternative:

| Metric | Value |
|---|---:|
| Validation accuracy | 86.75% |
| Test accuracy | 81.10% |
| Test macro-F1 | 72.31% |
| Test Ice/Snow recall | 63.87% |

The difference is within the noise threshold, so the 17-feature set is preferred for its simpler deployment and slightly better test macro-F1 / Ice-Snow recall.

---

## 8. Key caveats and known issues

### Modeling caveats

- **Nowcast, not forecast.** The model uses current `tfs0` pavement temperature and predicts the condition at the same time. It is not a one-hour-ahead forecast.
- **Single test year.** 2025 is the only held-out year. Sensor coverage and class balance shift between years.
- **No hyperparameter tuning.** The sweep isolates feature effects under one fixed HGB configuration.
- **Latitude/longitude may be proxies** for station identity or regional climate. Validate on unseen stations before deployment.
- **Wet recall is only ~51%.** Accuracy is dominated by the Dry class, so class weighting, threshold tuning, or cost-sensitive evaluation is a likely next improvement.
- **UTC time features.** Time encodings use UTC, not Iowa local or solar time.
- **No lag/rolling features yet.** Previous pavement temperature, recent trends, and precipitation accumulation are not in the current sweep and are the most promising next feature work.
- **Do not tune on the test year.** 2025 is already used for confirmation; 2026 should be treated as a new external holdout.

### Data issues

- On-disk `dataset/testing_features/*.csv` still contains literal `-99` values in the 2015 rows for `tfs1`–`tfs3` and `subf`. The modeling loaders sanitize them, but other scripts reading those files directly must replace `-99` with `NaN` or regenerate the files.
- `subf` has 0% coverage in 2025.
- `pcpn` coverage shifts from ~20% in training to ~66% in 2025.
- `tfs3` coverage is very low (~6% in 2025).

### Repository issues

- No saved HGB model artifact yet. `model_output/` currently contains metrics, test predictions, and a logistic-regression joblib.
- `download_rwis_data.sh` is stale: despite its comment, it is hardcoded to download 2015–2017 only.
- `wrangle_data.py` currently reprocesses every raw year; a `--years` option would allow cleaning 2026 alone.
- `report/` is currently untracked.

---

## 9. Repository state

```text
Branch: master
Commit: 02a1602 Compare feature sets across model families
Parent: 254088b Add feature ablation sweep and fix -99 sentinel handling
Remote: 2 commits ahead of origin/master; not pushed
Working tree: clean except untracked report/
```

### Important files

| Path | Purpose |
|---|---|
| `README.md` | Setup, cleaning, split construction, and sweep instructions |
| `wrangle_data.py` | Canonical cleaning pipeline |
| `scripts/build_training_table.py` | Builds combined data and time-based splits |
| `scripts/feature_testing.py` | Resumable feature-ablation harness |
| `scripts/feature_testing.md` | Full feature-ablation protocol and results |
| `scripts/feature_results.csv` | 41 feature-sweep result rows |
| `scripts/feature_results_summary.json` | Winning feature set and core comparison |
| `scripts/feature_coverage.csv` | Per-feature coverage by split |
| `scripts/model_comparison.py` | Resumable model/feature comparison harness |
| `scripts/model_comparison.md` | Cross-model results, consensus, recommendation, and horizon plan |
| `scripts/model_comparison_results.csv` | 40 model/feature-set result rows |
| `scripts/model_importance.csv` | Per-model permutation importance |
| `scripts/model_comparison_summary.json` | Machine-readable model comparison summary |
| `dataset/testing_features/` | Combined train/validation/test inputs |
| `model_output/` | Existing metrics and prediction artifacts |

---

## 10. Reproduction

### Clean and build the full-information dataset

```bash
python wrangle_data.py \
  --dataset-dir dataset \
  --output-dir dataset/testing_features \
  --keep-all-columns

python scripts/build_training_table.py \
  --clean-dir dataset/testing_features \
  --out-dir dataset/testing_features \
  --format csv
```

### Run the feature ablation sweep

```bash
OMP_NUM_THREADS=8 /home/harry/anaconda3/envs/ds3010/bin/python \
  scripts/feature_testing.py \
  --data-dir dataset/testing_features
```

### Run the model comparison

```bash
OMP_NUM_THREADS=8 /home/harry/anaconda3/envs/ds3010/bin/python \
  scripts/model_comparison.py \
  --data-dir dataset/testing_features
```

Both harnesses checkpoint after every fit and resume automatically if interrupted.

---

## 11. Work completed

- Built the cleaning pipeline and time-based train/validation/test splits.
- Established the 7-feature core baseline:
  - Validation 80.90%
  - Test 76.50%
  - Test macro-F1 66.11%
- Ran a 41-configuration feature sweep across five stages.
- Identified location and time features as the largest additions.
- Found `pcpn` weak alone but important in combination.
- Found `tfs1` optional and `tfs2`/`tfs3`/`subf`/`vsby` not worth including.
- Fixed `-99` sentinel handling across all numeric candidate columns.
- Ran a 40-fit cross-model comparison across HGB, extra trees, SGD logistic regression, and MLP.
- Confirmed HGB as the strongest model and selected a practical 17-feature HGB set.
- Documented the full protocol and results in `scripts/feature_testing.md` and `scripts/model_comparison.md`.
- Committed the work and fast-forward merged it into `master`.

---

## 12. Planned next work

### A. 2026 real-time / unseen-year evaluation

1. Parameterize the downloader for a date range and download 2026 data through the latest complete UTC day.
2. Add a `--years` option to `wrangle_data.py` so 2026 can be cleaned without rebuilding 2015–2025.
3. Validate 2026 schema, coverage, station count, and class distribution against 2025.
4. Train and save a final HGB model on **2015–2025** with the chosen feature set and hyperparameters.
5. Evaluate the frozen model once on 2026 and report:
   - accuracy, balanced accuracy, macro-F1,
   - per-class recall and confusion matrix,
   - calibration / log loss,
   - results by month, station, and `tfs0` availability,
   - comparison with 2025 January–November.
6. Treat 2026 as a true holdout. Do not tune on it unless it is split into development and final-test periods.

### B. Optimization experiments

Priority order:

1. **Class weighting / decision-threshold tuning** — improve Wet and Ice/Snow recall without sacrificing too much overall accuracy.
2. **HGB hyperparameter tuning** — learning rate, iterations, leaf size, L2, and early stopping.
3. **Lag and rolling features** — previous `tfs0`, temperature trends, precipitation accumulation, time since precipitation, and previous condition.
4. **Local time and solar features** — replace/augment UTC hour with Iowa local time and solar elevation.
5. **Recency weighting** — test 2018–2025 training windows and time-decay sample weights.
6. **Station-held-out and rolling-origin validation** — test whether latitude/longitude generalize beyond seen stations.
7. **Calibration or HGB + MLP ensemble** — optional, if time remains.

### C. Reporting

- Add 2026 results to the project documentation.
- Include per-class and safety-relevant metrics, not just accuracy.
- Keep a frozen model version and evaluation ledger so future comparisons are reproducible.
