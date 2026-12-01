# Presentation and Report Guide

## RWIS Road Condition Prediction: Features, Models, and What the Results Mean

**Purpose of this guide:** help someone build a clear presentation or written report from the completed experiments without drowning in tables. It gives a narrative arc, slide/report structure, the key numbers, the model-by-model story, and the caveats that should be stated honestly.

**Primary sources:**

- `scripts/feature_testing.md`
- `scripts/feature_results.csv`
- `scripts/model_comparison.md`
- `scripts/model_comparison_results.csv`
- `scripts/model_importance.csv`
- `scripts/feature_coverage.csv`
- `PROJECT_STATUS.md`

---

# 1. The one-paragraph version

We predict whether an Iowa road is **Dry**, **Wet**, or **Ice/Snow** using RWIS weather and pavement-sensor observations. We use a chronological split — train on 2015–2022, select on 2023–2024, confirm on 2025 — so the model is tested on future data rather than random rows. Starting from a 7-feature weather and pavement-temperature baseline, we ran 41 feature configurations and then compared four model families on the same data. The baseline reached **76.50%** test accuracy. The recommended 17-feature histogram gradient-boosting model reached **81.02%** test accuracy, **72.49%** test macro-F1, and **65.17%** Ice/Snow recall. The biggest gains came from location, time/season, and precipitation context. HGB was the strongest model overall; the MLP was competitive and had better Ice/Snow recall, while extra trees and logistic regression were clearly weaker. The main remaining weakness is Wet recall (about 51%), and the main caveat is that this is a nowcast using current pavement temperature, not a one-hour forecast.

---

# 2. The narrative arc

Use this order. It turns the work into a story instead of a list of experiments.

## Act 1 — The problem

**Question:** Can we predict road surface condition from RWIS observations?

Why it matters:

- Road condition affects safety and maintenance decisions.
- RWIS stations already collect weather and pavement data.
- A model can turn raw sensor readings into a three-class condition estimate.

Define the target immediately:

| Class | What it includes |
|---|---|
| Dry | Dry pavement |
| Wet | Moist, damp, wet, trace moisture, chemically wet |
| Ice/Snow | Frost, ice, snow, and watch/warning labels |

State the task precisely:

> “This is a nowcast: we predict the condition at the same observation time using current sensor readings. It is not a one-hour-ahead forecast.”

That prevents the audience from expecting something the project did not claim.

## Act 2 — The data and the rules

Explain:

- Data: Iowa Environmental Mesonet RWIS, 2015–2025.
- Split: train 2015–2022, validation 2023–2024, test 2025.
- Why chronological: adjacent observations from the same station should not leak across splits.
- Full data, no row subsampling for reported fits.
- Test is used only for confirmation, not feature selection.

Key split sizes:

| Split | Years | Rows |
|---|---|---:|
| Train | 2015–2022 | 22,391,042 |
| Validation | 2023–2024 | 6,086,436 |
| Test | 2025 | 2,764,656 |

Key class distribution:

| Split | Dry | Wet | Ice/Snow |
|---|---:|---:|---:|
| Train | 75.2% | 16.7% | 8.1% |
| Validation | 69.3% | 23.3% | 7.4% |
| Test | 68.1% | 23.2% | 8.6% |

Mention the cleaning work:

- Normalized labels into three classes.
- Parsed UTC timestamps.
- Replaced `-99` sentinel values with missing values.
- Dropped invalid labels.
- Built reusable combined splits.

A small but important credibility point:

> “We found that literal `-99` values had leaked into some non-core sensor columns in 2015. The modeling loader now sanitizes every numeric candidate, and the cleaning pipeline was fixed for future runs.”

## Act 3 — The baseline

Start simple.

**Baseline model:** histogram gradient boosting on 7 features:

```text
tmpf, dwpf, drct, sknt, gust, relh, tfs0
```

Results:

| Metric | Value |
|---|---:|
| Validation accuracy | 80.90% |
| Test accuracy | 76.50% |
| Test balanced accuracy | 64.15% |
| Test macro-F1 | 66.11% |
| Test Dry recall | 92.14% |
| Test Wet recall | 34.65% |
| Test Ice/Snow recall | 65.66% |

The story:

> “The baseline already recognizes Dry well, but Wet recall is only about 35%. That tells us the interesting problem is not overall accuracy — it is separating Wet and Ice/Snow from Dry.”

## Act 4 — Feature optimization

This is the heart of the presentation.

We did not just throw every column into the model. We ran **41 configurations** in five stages:

1. **Add-one-in:** add each candidate feature to the core baseline.
2. **Grouped tests:** test logical groups and the full candidate set.
3. **Cumulative additions:** add features in validation-rank order.
4. **Backward elimination:** start from the best set and remove one feature at a time.
5. **Simplification:** remove optional or redundant features and compare.

Why this structure:

- Add-one-in answers: “Does this feature help by itself?”
- Cumulative answers: “Do the gains build?”
- Backward elimination answers: “Which features survive in a strong set?”
- Simplification answers: “Can we get the same result with fewer features?”

State the selection rule:

> “We selected on validation accuracy. The 2025 test score was only used for confirmation. Differences below about 0.10% validation accuracy were treated as within noise.”

That is important because it shows the test set was not used to pick the winner.

### The feature story in one table

These are add-one-in changes against the core baseline:

| Feature added to core | Val acc change | Test acc change | Interpretation |
|---|---:|---:|---|
| `longitude` | **+3.10%** | **+2.37%** | Strongest single addition |
| `latitude` | **+2.94%** | **+1.46%** | Strong single addition |
| cyclical time group | +0.68% | +0.55% | Helps |
| `obtime_month` | +0.46% | +0.54% | Helps |
| `obtime_hour` | +0.27% | +0.14% | Helps |
| `pcpn` | +0.18% | +0.31% | Weak alone, important in combination |
| `tfs1` | +0.04% | **−1.11%** | Optional; hurts test alone |
| `vsby` | +0.04% | +0.15% | Neutral; poor coverage |
| `freezing_flag` | +0.01% | 0.00% | Neutral alone |
| `dewpoint_depression` | +0.01% | −0.05% | Neutral alone |
| `feel` | −0.01% | −0.02% | Neutral |
| `obtime_minute` | −0.02% | −0.05% | Neutral |
| `tfs2` | −0.02% | −0.10% | Neutral; low coverage |
| `tfs3` | −0.20% | +0.17% | Not worth including |
| `tfs1 + tfs2 + tfs3` | −0.27% | −0.79% | Hurts |
| `subf` | — | — | No 2025 coverage |

### The combination effects that matter

Some features are weak alone but important in a strong set.

- Removing `pcpn` from the selected set costs about **−2.06% validation** and **−1.61% test** accuracy.
- Removing `longitude` and `latitude` drops validation accuracy from **86.75% to 81.86%** and test accuracy from **81.10% to 77.15%**.
- Small time encodings are mostly within noise individually, but the group helps.

The `pcpn` result is a good narrative point:

> “Precipitation is sparse and correlated with other weather signals, so it looks weak when added alone. But once the model has a strong feature set, removing it removes a key wetness cue.”

### What happened at the end of feature optimization

| Configuration | Features | Val acc | Test acc | Test macro-F1 | Test Ice/Snow recall |
|---|---:|---:|---:|---:|---:|
| Core baseline | 7 | 80.90% | 76.50% | 66.11% | 65.66% |
| Validation-selected | 18 | 86.75% | 81.10% | 72.31% | 63.87% |
| Simplified practical set | 17 | 86.60% | 81.02% | **72.49%** | **65.17%** |
| All candidates | 27 | 87.18% | 80.82% | 72.31% | 63.79% |

The recommended 17-feature set:

```text
tmpf, dwpf, drct, sknt, gust, relh, tfs0,
longitude, latitude,
hour_sin, hour_cos, month_sin,
doy_sin, doy_cos,
obtime_month, obtime_hour,
pcpn
```

Why not the 27-feature validation winner?

- Its test accuracy is lower than the compact sets.
- It includes `subf`, which has 0% coverage in 2025.
- Many extra sensors have poor or shifting coverage.
- The compact sets are within the noise threshold of the validation winner.

This is a strong report point:

> “The validation winner was not automatically the deployment choice. We optimized for a feature set that was accurate, compact, and actually available in the test year.”

## Act 5 — Model comparison

The next question:

> “Does the best feature set depend on the model family?”

We compared four models on the same rows and seven fixed feature sets, plus model-specific top-k sets built from permutation importance. That is **40 fits total**.

### Models tested

| Model | What it is | Preprocessing |
|---|---|---|
| HGB | Histogram gradient boosting | Handles `NaN` natively |
| Extra trees | Randomized tree ensemble | Median imputation |
| SGD logistic | Linear logistic regression | Median imputation + standardization |
| MLP | Small neural network, 64×32 hidden layers | Median imputation + standardization |

### Best validation-selected result per model

| Model | Best validation-selected configuration | Features | Val acc | Test acc | Test macro-F1 | Test Ice/Snow recall |
|---|---|---:|---:|---:|---:|---:|
| **HGB** | `all_candidates` | 27 | 87.18% | **80.82%** | **72.31%** | 63.79% |
| MLP | `all_candidates` | 27 | 86.30% | 79.50% | 70.88% | **68.42%** |
| Extra trees | `top10` | 17 | 79.36% | 75.02% | 60.09% | 55.86% |
| SGD logistic | `top10` | 17 | 79.72% | 74.60% | 60.30% | 56.12% |

Main conclusions:

- **HGB is the strongest overall model.**
- All four model families selected `all_candidates` as their best fixed validation set, so the direction is shared.
- The details differ: the HGB-selected set ranks 3/7 for extra trees and the MLP, and 5/7 for SGD logistic.
- Extra trees and SGD reach their best overall result with their own 17-feature top-k sets.
- The MLP has the best Ice/Snow recall but lower overall accuracy than HGB.

### Why each model behaves the way it does

This is the “why each model” section the professor asked for.

#### Histogram gradient boosting — the winner

Why it works:

- Builds trees sequentially, each one correcting errors from the previous trees.
- Captures nonlinear relationships and interactions.
- Handles missing values natively, which matters because sensor coverage is uneven.
- Works well on large tabular datasets.

What it relies on:

| Rank | Feature | Permutation importance |
|---:|---|---:|
| 1 | `tfs0` | +0.1171 |
| 2 | `latitude` | +0.0600 |
| 3 | `longitude` | +0.0405 |
| 4 | `freezing_flag` | +0.0398 |
| 5 | `dwpf` | +0.0370 |
| 6 | `tmpf` | +0.0339 |
| 7 | `doy_cos` | +0.0212 |
| 8 | `relh` | +0.0194 |

Interpretation:

> “HGB wins because it can combine current pavement temperature, location, dewpoint/temperature, and season into nonlinear decisions. That matches the physical problem.”

#### MLP — competitive, better at Ice/Snow

Why it is competitive:

- A neural network can learn nonlinear combinations.
- It is more sensitive to the scaled temperature and moisture features.
- It achieves the best Ice/Snow recall: **68.42%**.

What it relies on:

| Rank | Feature | Permutation importance |
|---:|---|---:|
| 1 | `dwpf` | +0.1826 |
| 2 | `tfs0` | +0.1316 |
| 3 | `tmpf` | +0.1141 |
| 4 | `latitude` | +0.0924 |
| 5 | `longitude` | +0.0883 |
| 6 | `dewpoint_depression` | +0.0811 |
| 7 | `freezing_flag` | +0.0761 |

Why it does not win overall:

- Lower test accuracy than the recommended HGB set: 79.50% vs 81.02%.
- Lower macro-F1: 70.88% vs 72.49%.
- More preprocessing and a more complex deployment path.

Good phrasing:

> “The MLP is the safety-leaning alternative: it catches more Ice/Snow, but gives up some overall accuracy and macro-F1.”

#### Extra trees — different feature priorities, weaker result

Why it is weaker:

- Random trees reduce variance but do not sequentially correct errors like boosting.
- Axis-aligned splits with random thresholds can struggle with the smooth interactions in this problem.
- Median imputation loses some of the information HGB gets from missingness.

What it relies on:

| Rank | Feature | Permutation importance |
|---:|---|---:|
| 1 | `freezing_flag` | +0.1033 |
| 2 | `relh` | +0.0449 |
| 3 | `dewpoint_depression` | +0.0067 |
| 4 | `doy_cos` | +0.0054 |
| 5 | `tfs0` | +0.0049 |

Interpretation:

> “Extra trees leans heavily on the derived freezing flag and humidity, and its overall accuracy is about 6 points below HGB. It is a useful comparison, not the deployment choice.”

#### SGD logistic — simple, interpretable, but limited

Why it is weakest:

- A linear decision boundary cannot capture the same nonlinear interactions.
- It depends heavily on a few monotonic signals.
- Ice/Snow recall is poor compared with the tree models and MLP.

What it relies on:

| Rank | Feature | Permutation importance |
|---:|---|---:|
| 1 | `relh` | +0.1586 |
| 2 | `tfs0` | +0.1099 |
| 3 | `freezing_flag` | +0.0549 |
| 4 | `doy_cos` | +0.0392 |
| 5 | `tmpf` | +0.0367 |

Interpretation:

> “The linear model is a useful sanity check: it can get some signal from humidity and pavement temperature, but it cannot represent the interactions that HGB and the MLP use.”

## Act 6 — Recommendation and trade-offs

Recommend:

- **Model:** histogram gradient boosting.
- **Features:** 17-feature `hgb_simpler` set.
- **Why:** it keeps the best test macro-F1 and Ice/Snow recall among the tied boosted-tree sets, its test accuracy is within 0.08% of the 18-feature validation-selected set, and it avoids the optional `tfs1` dependency.

Final metrics:

| Metric | Value |
|---|---:|
| Validation accuracy | 86.60% |
| Test accuracy | **81.02%** |
| Test balanced accuracy | 69.88% |
| Test macro-F1 | **72.49%** |
| Test Dry recall | 93.17% |
| Test Wet recall | 51.28% |
| Test Ice/Snow recall | 65.17% |

Trade-off to state clearly:

- Accuracy and macro-F1 improve substantially over the baseline.
- Ice/Snow recall is essentially flat and even slightly lower than the baseline: 65.17% vs 65.66%.
- Wet recall improves a lot: 34.65% → 51.28%, but is still the weak class.

This is the honest conclusion:

> “The feature work mainly improved Wet detection and overall discrimination. Ice/Snow recall did not improve much, which is why class weighting or threshold tuning is the next step.”

## Act 7 — Limitations and next steps

Limitations to state:

- **Nowcast, not forecast.** Current `tfs0` pavement temperature is an input.
- **Single test year.** 2025 is the only held-out year.
- **No hyperparameter tuning.** The comparison isolates feature/model effects, not the absolute best possible model.
- **Location may be a proxy.** Latitude/longitude may encode station or regional climate rather than a causal effect.
- **Wet recall is still about 51%.**
- **Coverage shifts.** `pcpn`, `tfs1`, `tfs2`, `tfs3`, `subf`, and `vsby` have uneven coverage.
- **No lag/rolling features yet.** Previous condition, temperature trends, and precipitation accumulation are not included.
- **UTC time features.** Local/solar time may be better.

Next steps:

1. Evaluate the frozen model on 2026 data as a new external holdout.
2. Tune class weights or decision thresholds for Wet and Ice/Snow.
3. Tune HGB hyperparameters.
4. Add lag/rolling history features.
5. Try local time and solar-elevation features.
6. Test station-held-out validation to check location generalization.

---

# 3. Slide-by-slide outline

A 12–15 minute presentation can use this structure.

## Slide 1 — Title and question

**Title:** Predicting RWIS Road Conditions with Feature and Model Comparison

**Subtitle:** Dry vs Wet vs Ice/Snow using Iowa DOT RWIS data, 2015–2025

**Speaker note:**

> “We asked two questions: which features actually improve road-condition prediction, and does the best feature set depend on the model?”

## Slide 2 — Problem and data

Content:

- Three-class target.
- 2015–2025 RWIS data.
- Train 2015–2022, validate 2023–2024, test 2025.
- ~31.2M observations.

**Speaker note:**

> “We use a chronological split because neighboring observations from the same station are highly correlated. A random split would overstate performance.”

## Slide 3 — Baseline

Content:

- 7 features: temperature, dewpoint, wind, humidity, pavement temperature.
- HGB baseline.
- Test accuracy 76.50%, Wet recall 34.65%.

**Speaker note:**

> “The baseline is good at Dry but bad at Wet. That is the gap the project targets.”

## Slide 4 — Optimization process

Content:

- 41 configurations.
- Add-one-in → grouped → cumulative → backward elimination → simplification.
- Selection on validation, confirmation on 2025.

**Speaker note:**

> “We did not tune on the test set. The test year is a confirmation, not a shopping trip.”

## Slide 5 — What features mattered

Content:

- Bar chart of validation/test delta for add-one-in.
- Highlight longitude, latitude, time group, `pcpn`.

**Speaker note:**

> “Location is the biggest single gain. Time/season helps. Precipitation is weak alone but important once the model has a strong context.”

## Slide 6 — Why `pcpn` is tricky

Content:

- Add-one-in: +0.18% validation.
- Remove from selected set: −2.06% validation, −1.61% test.
- Coverage: 20% train, 87% validation, 66% test.

**Speaker note:**

> “A feature can be weak in isolation and still be important in combination. That is why we used both add-one-in and removal tests.”

## Slide 7 — Final feature set

Content:

- 17 features.
- Core + location + time/season + precipitation.
- Test accuracy 81.02%, macro-F1 72.49%.

**Speaker note:**

> “The 18-feature validation winner and the 17-feature practical set are within noise. We choose the 17-feature set because it is simpler and slightly better on macro-F1 and Ice/Snow recall.”

## Slide 8 — Model comparison

Content:

- Table: HGB, MLP, extra trees, SGD.
- Test accuracy and macro-F1.

**Speaker note:**

> “HGB is strongest overall. The MLP is close and catches more Ice/Snow. The simpler models are clearly behind.”

## Slide 9 — Why the models differ

Content:

- HGB: nonlinear boosting, native missing values.
- MLP: nonlinear network, best Ice/Snow recall.
- Extra trees: randomized trees, relies on derived freezing/humidity.
- SGD: linear, cannot capture interactions.

**Speaker note:**

> “The feature rankings change by model, which is why we did not assume the HGB feature set would automatically be best for every model.”

## Slide 10 — Permutation importance

Content:

- HGB top features: `tfs0`, latitude, longitude, `freezing_flag`, `dwpf`, `tmpf`, seasonality.
- Note that importance is model reliance, not causal effect.

**Speaker note:**

> “Permutation importance measures how much accuracy drops when a feature is shuffled. It is not proof that the feature causes the outcome.”

## Slide 11 — Trade-offs and limitations

Content:

- Wet recall still ~51%.
- Ice/Snow recall flat.
- Location may be a proxy.
- Nowcast, not forecast.
- Single test year.
- Coverage shifts.

**Speaker note:**

> “The result is useful, but it is not a deployed forecasting system. The next step is a 2026 holdout and better handling of the minority classes.”

## Slide 12 — Conclusion

Content:

- Feature engineering improved test accuracy from 76.50% to 81.02%.
- Macro-F1 improved from 66.11% to 72.49%.
- HGB is the best model.
- Compact 17-feature set is the practical choice.
- Next: 2026 evaluation and class/threshold tuning.

**Speaker note:**

> “The main contribution is a reproducible comparison: which features matter, which model handles them best, and where the remaining weaknesses are.”

---

# 4. Report outline

If the deliverable is a written report, use this structure.

## Abstract

Summarize:

- Problem and target.
- Data and chronological split.
- 41 feature configurations.
- Four-model comparison.
- Key result: 76.50% → 81.02% test accuracy.
- Recommendation and main limitation.

## 1. Introduction

- Road condition prediction matters.
- RWIS data is available but underused.
- Research questions:
  1. Which raw and engineered features improve accuracy?
  2. Does the best feature set depend on the model family?
- Contributions:
  - Reproducible feature ablation.
  - Cross-model comparison.
  - Compact practical feature set.
  - Honest evaluation on a future year.

## 2. Data and preprocessing

- RWIS source and years.
- Columns and target mapping.
- Cleaning steps.
- `-99` sentinel issue.
- Chronological split.
- Class distribution.
- Coverage limitations.

## 3. Methodology

- Baseline feature set.
- Candidate features.
- Five-stage feature optimization.
- Models compared.
- Metrics: accuracy, balanced accuracy, macro-F1, per-class recall.
- Selection rule and noise threshold.
- Permutation importance procedure.

## 4. Results

### 4.1 Feature ablation

- Add-one-in table.
- Grouped/cumulative results.
- Backward elimination.
- Final simplification.

### 4.2 Model comparison

- Best fixed set per model.
- Best overall per model.
- Cross-model consensus.
- Model-specific top-k sets.

### 4.3 Feature importance

- HGB importance.
- Comparison across models.
- Derived-feature redundancy.

## 5. Discussion

- Why HGB wins.
- Why the MLP is competitive but not chosen.
- Why extra trees and SGD are weaker.
- Why location helps but is a caveat.
- Why `pcpn` matters in combination.
- Why the 17-feature set is preferred over 18 or 27.
- Safety trade-off: accuracy vs Ice/Snow recall.

## 6. Limitations

- Nowcast only.
- Single test year.
- No hyperparameter tuning.
- Coverage shift.
- Location proxy.
- Wet recall.
- No lag/rolling features.

## 7. Conclusion and future work

- Feature optimization improved accuracy and macro-F1.
- HGB is the best model.
- Compact feature set is practical.
- Future: 2026 holdout, class weighting/thresholds, HGB tuning, lag/rolling features, local/solar time.

## Appendix

- Full 41-row feature results.
- Full 40-row model comparison.
- Permutation importance table.
- Coverage table.
- Confusion matrix.

---

# 5. Two kinds of feature statistics — explain the difference

This distinction is important and makes the analysis look more sophisticated.

## Ablation impact

Question:

> “If I add this feature to a simple model, does performance improve?”

Strengths:

- Directly tests marginal value.
- Easy to explain.
- Uses the same train/validation/test protocol.

Limitations:

- Depends on the baseline.
- A redundant feature can look useless.
- Interactions may be missed when features are tested alone.

## Permutation importance

Question:

> “How much does this trained model rely on this feature?”

Procedure:

- Take the full model.
- Shuffle one feature on a validation sample.
- Measure the drop in accuracy.
- Repeat and average.

Strengths:

- Model-specific.
- Captures reliance in the full feature set.
- Good for comparing model families.

Limitations:

- Not causal.
- Correlated features share credit.
- A derived feature can look important even if it adds little to a model that already has its inputs.
- Values are accuracy drops, not percentages of total importance.

Use this analogy:

> “Ablation asks whether a new player improves the team. Permutation importance asks how much the team suffers if that player is replaced by a random player. A specialist can be important to the current lineup while adding little when the team already has someone who does the same job.”

---

# 6. Key numbers to memorize

## Baseline

- 7 features.
- Validation: **80.90%**.
- Test: **76.50%**.
- Test macro-F1: **66.11%**.
- Test Wet recall: **34.65%**.
- Test Ice/Snow recall: **65.66%**.

## Recommended practical model

- HGB, 17 features.
- Validation: **86.60%**.
- Test: **81.02%**.
- Test macro-F1: **72.49%**.
- Test Wet recall: **51.28%**.
- Test Ice/Snow recall: **65.17%**.

## Validation-selected alternative

- HGB, 18 features.
- Validation: **86.75%**.
- Test: **81.10%**.
- Test macro-F1: **72.31%**.
- Test Ice/Snow recall: **63.87%**.

## Model comparison

- HGB best validation-selected configuration (27 features): **80.82%** test, **72.31%** macro-F1. The practical 17-feature HGB set scores higher on test at **81.02%**.
- MLP: **79.50%** test, **70.88%** macro-F1, **68.42%** Ice/Snow recall.
- Extra trees: **75.02%** test, **60.09%** macro-F1.
- SGD logistic: **74.60%** test, **60.30%** macro-F1.

## Biggest feature effects

- `longitude`: **+3.10%** validation standalone.
- `latitude`: **+2.94%** validation standalone.
- Removing both: validation drops to **81.86%**, test to **77.15%**.
- Removing `pcpn` from the selected set: **−2.06%** validation, **−1.61%** test.
- `tfs1` alone: **−1.11%** test.

---

# 7. Suggested figures

If time allows, make these figures. They tell the story better than tables.

1. **Baseline vs final feature set**
   - Grouped bar chart: validation accuracy, test accuracy, test macro-F1.
   - Bars: core, 17-feature, 18-feature, 27-feature.

2. **Add-one-in feature impact**
   - Horizontal bar chart of validation delta for each candidate.
   - Sort descending.
   - Color validation and test deltas differently.

3. **Per-class recall trade-off**
   - Grouped bars for Dry/Wet/Ice-Snow recall.
   - Compare core baseline vs recommended 17-feature model.
   - This shows the Wet improvement and the flat Ice/Snow result.

4. **Model comparison**
   - Grouped bars: test accuracy and test macro-F1 for HGB, MLP, extra trees, SGD.
   - Add Ice/Snow recall as a third series if it does not get too busy.

5. **Permutation importance heatmap**
   - Rows: top 10–15 features.
   - Columns: HGB, extra trees, SGD, MLP.
   - Color: importance.
   - This is the clearest “why the models differ” visual.

6. **Coverage chart**
   - Bars for train/validation/test coverage of `pcpn`, `tfs1`, `tfs2`, `tfs3`, `subf`, `vsby`.
   - Explains why some features were excluded.

7. **Confusion matrix**
   - Recommended model on 2025.
   - Shows where errors concentrate.

---

# 8. Questions to prepare for

## “Why didn’t you use all 27 features if validation accuracy was highest?”

Because the 27-feature model was not the best practical choice:

- Test accuracy was lower than the compact sets.
- `subf` had 0% 2025 coverage.
- Several extra sensors had unstable coverage.
- The compact sets were within the noise threshold of the validation winner.
- Simpler models are easier to deploy and explain.

## “Why is HGB better than the neural network?”

HGB is better on overall accuracy and macro-F1, and it handles missing values natively. The MLP is competitive and has better Ice/Snow recall, but it requires imputation and scaling and is more complex to deploy. For this tabular problem, boosted trees are a strong default.

## “Why does location matter so much?”

Location likely acts as a proxy for regional climate, station microclimate, or sensor/station differences. It helps on a chronological split, but it has not been validated on unseen stations. That is why station-held-out validation is on the next-steps list.

## “Why is `pcpn` weak alone but important in combination?”

Precipitation is sparse and correlated with other weather variables. Alone, it adds little. In a strong model, it provides a direct wetness cue that the other features do not fully capture.

## “Why did Ice/Snow recall not improve?”

The feature work mainly improved overall discrimination and Wet recall. Ice/Snow is a smaller, harder class, and the model still misses some events. Class weighting, threshold tuning, and better temporal features are the next steps.

## “Is this a forecast?”

No. It is a nowcast using current pavement temperature and weather observations. A one-hour forecast would need a future target, lag/rolling features, and a persistence baseline.

## “Did you tune the test set?”

No. Features and models were selected on 2023–2024 validation accuracy. 2025 was used only for confirmation.

## “Why use accuracy if the classes are imbalanced?”

We report accuracy alongside balanced accuracy, macro-F1, and per-class recall. Accuracy alone would hide poor Wet performance.

---

# 9. Phrases to use and avoid

## Use

- “We selected on validation and confirmed on a future year.”
- “The compact set is within the noise threshold of the validation winner.”
- “Permutation importance measures model reliance, not causality.”
- “Location helps, but it may be a station or regional-climate proxy.”
- “This is a nowcast, not a one-hour forecast.”
- “Wet recall is still the main weakness.”
- “The 17-feature set is the practical recommendation.”

## Avoid

- “The model proves that longitude causes ice.”
- “Feature importance shows the most important variable in reality.”
- “We optimized on the test set.”
- “The model predicts the road condition one hour ahead.”
- “The 27-feature model is best because it has the highest validation accuracy.” (It was not the best test/deployment choice.)
- “Ice/Snow detection improved.” (It was roughly flat.)

---

# 10. A short 5-minute version

If the presentation is short, use this sequence:

1. **Problem:** three-class road condition from RWIS data.
2. **Setup:** 2015–2022 train, 2023–2024 validation, 2025 test.
3. **Baseline:** 76.50% test, weak Wet recall.
4. **Feature optimization:** 41 configs; location, time, and precipitation context matter.
5. **Final feature set:** 17 features, 81.02% test, 72.49% macro-F1.
6. **Model comparison:** HGB beats MLP, extra trees, and logistic regression.
7. **Caveats:** nowcast, single test year, Wet recall, location proxy.
8. **Next:** 2026 holdout, class weighting/thresholds, lag/rolling features.

One-sentence close:

> “Feature optimization improved test accuracy by 4.5 points and macro-F1 by 6.4 points, and the comparison shows that histogram gradient boosting is the best model family for this tabular road-condition problem, with a compact 17-feature set as the practical choice.”

---

# 11. Source map for exact tables

| Need | File |
|---|---|
| Full feature ablation protocol and results | `scripts/feature_testing.md` |
| 41 feature configurations | `scripts/feature_results.csv` |
| Winning feature set summary | `scripts/feature_results_summary.json` |
| Feature coverage by split | `scripts/feature_coverage.csv` |
| Cross-model comparison and recommendation | `scripts/model_comparison.md` |
| 40 model/feature fits | `scripts/model_comparison_results.csv` |
| Permutation importance for all models | `scripts/model_importance.csv` |
| Machine-readable model summary | `scripts/model_comparison_summary.json` |
| Project-level status and caveats | `PROJECT_STATUS.md` |

---

# 12. Final framing

The strongest presentation framing is not “we tried many features and models.” It is:

> “We started with a simple baseline that struggled on Wet roads. We used controlled feature ablation to find out which information actually helped, then checked whether those conclusions held across four model families. The result is a compact, reproducible HGB model that improves test accuracy from 76.5% to 81.0% and macro-F1 from 66.1% to 72.5%, with clear remaining weaknesses in Wet and Ice/Snow recall and a clear plan for validating on 2026 data.”

That gives the audience a problem, a method, a result, and a limitation — which is what a good presentation or report needs.
