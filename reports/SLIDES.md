# Slide Deck Outline — 8 Minutes + 2 Minutes Q&A

**Target:** ~7 slides, ~5 figures. Roughly 60–90 seconds per content slide.
Anything not listed here becomes a backup slide for Q&A.

Figures live in `reports/figures/`. Regenerate any time with:

```bash
python scripts/make_figures.py
```

---

## Slide 1 — Title (0:00–0:15)

**Predicting Iowa Road Conditions from RWIS Sensors**

Small subtitle: Dry vs Wet vs Ice/Snow · Iowa DOT RWIS 2015–2026

**Say:** "We predict whether a road is dry, wet, or icy from weather and pavement sensors, and we study which features and models actually help."

No figure.

---

## Slide 2 — Data & Protocol (0:15–1:00)

Bullets:
- 31.2M RWIS observations, 2015–2025 (+2026 partial external test)
- Chronological split: train 2015–2022 · validate 2023–2024 · test 2025
- Three classes: Dry / Wet / Ice-Snow
- Selection on validation only; test is confirmation

**Figure:** `fig_ablation.png` is not for this slide. Use a simple class-distribution
bar or the split table. (Optional: a small class-mix table.)

**Say:** "We split by time, not at random, because neighboring readings from the
same station are nearly identical — a random split would overstate accuracy."

---

## Slide 3 — Baseline & the Real Problem (1:00–2:00)

Bullets:
- 7-feature baseline: 76.5% test accuracy
- But Wet recall is only ~35%
- Accuracy is dominated by the Dry class

**Figure:** `fig_recall_compare.png` (per-class recall, baseline vs recommended vs MLP).

**Say:** "The baseline looks fine on accuracy but misses two-thirds of wet roads.
That's the gap the project targets."

---

## Slide 4 — Feature Optimization (2:00–3:30) — headline slide

Bullets:
- 41 configurations: add-one-in → cumulative → backward elimination → simplify
- Location, season, and precipitation context drive the gain
- `pcpn` weak alone but −2% when removed from the strong set

**Figure:** `fig_ablation.png` (feature tornado). This is the money chart.

**Say:** "Location is the single biggest gain. Time and season help. Precipitation
is weak on its own but important once the model has context."

---

## Slide 5 — Model Comparison & Why HGB Wins (3:30–5:00)

Bullets:
- HGB 80.8% test / 72.3% macro-F1 — best overall
- MLP close, best Ice/Snow recall (68.4%)
- Extra trees and logistic clearly behind
- Plates differ: models rely on different features

**Figures:** `fig_model_metrics.png` (primary). If it fits, add
`fig_importance_heatmap.png` as a second small figure.

**Say:** "HGB wins overall because it captures nonlinear interactions and handles
missing data. The MLP is the safety-leaning alternative. Feature reliance differs
by family, so we didn't assume one feature set for all models."

---

## Slide 6 — Tuning & the Safety Tradeoff (5:00–6:00)

Bullets:
- Tuned HGB on validation macro-F1
- Class weighting trades accuracy for Ice/Snow recall
- Small tuned gains on top of feature gains

**Figure:** `fig_tuning.png` (accuracy vs macro-F1, colored by class weighting)
or a tuned-vs-untuned bar.

**Say:** "We tuned for macro-F1, not accuracy, because the classes are imbalanced.
This slides the operating point along a safety-versus-accuracy frontier."

---

## Slide 7 — External 2026 Test & Conclusion (6:00–8:00)

Bullets:
- Frozen model scored once on newly downloaded 2026 data
- 2026: 80.4% accuracy, 73.5% macro-F1, Ice/Snow recall 69.4%
- Beats majority (68.7%) and simple rule (65.2%) baselines
- Limitations: nowcast, single external year, location is a proxy, Wet still hard
- Next: unseen stations, lag/rolling features for a real forecast

**Figures:** `fig_year_compare.png` (2025 vs 2026). Optional second:
`fig_2026_by_month.png`.

**Say:** "The model held up on a brand-new year, with 80.4% accuracy and Ice/Snow
recall essentially unchanged. The remaining weaknesses are Wet recall and the fact
that this is a nowcast, not a forecast."

---

## Backup slides (Q&A only)

| Question likely asked | Figure / slide |
|---|---|
| Which features matter most, ranked? | `fig_feature_importance.png` |
| How do models differ in feature reliance? | `fig_importance_heatmap.png` |
| How does accuracy behave across 2026 months? | `fig_2026_by_month.png` |
| What does the tuning search look like? | `fig_tuning.png` |
| Where exactly does the model make errors? | confusion matrix (from metrics JSON) |
| Why not use all 27 features? | coverage table + subf 0% note |

## Timing tips

- Rehearse to 7:30 to leave buffer.
- Slide 4 and Slide 7 carry the message; protect their time.
- Don't read tables aloud; point at one number per figure.
- Keep 2 minutes for Q&A; the top risks are "is it a forecast?" and
  "why is Wet still hard?" — answers are in `PRESENTATION_REPORT_GUIDE.md`.

---

# Speaker notes — experimental onward

Short, speakable lines. Two numbers to anchor on: baseline **76.5% → final 80.4%**
(2026) test accuracy, and **Ice/Snow recall ~69%**.

## Feature optimization (~90 sec)

- "We started from 7 features and ran 41 configurations in five stages:
  add-one-in, groups, cumulative, backward elimination, trim."
- "**Location was the single biggest gain** — longitude alone added +3.1 points
  of validation accuracy, latitude +2.9."
- "Season and time-of-day helped modestly. Most extra sensors were within noise."
- "The surprise: **precipitation looks weak alone (+0.18) but removing it costs
  ~1.7 points** — it's a context feature."
- "We picked a **17-feature set**: baseline + location + cyclical time + `pcpn`."

## Model comparison (~75 sec)

- "We asked: does the best feature set depend on the model? So we ran
  **4 model families × 7 feature sets + per-model top-k = 40 fits**."
- "**HGB wins overall**: 80.8% test, 72.3% macro-F1."
- "The **MLP is close and best at Ice/Snow** (68.4% recall) — it's the
  safety-leaning option."
- "Extra trees and logistic regression are clearly behind."
- "Feature importance differs by model, so **don't assume one feature set fits
  all**."

## Tuning + tradeoff (~60 sec)

- "We tuned HGB on **validation macro-F1**, not accuracy, because accuracy is
  dominated by Dry."
- "Tuning added about **+0.6 points** — real, but small."
- "Reweighting the probabilities can raise **Ice/Snow recall from 71% to 77% for
  only 0.3 points of accuracy** — that's the safety dial."

## 2026 external test (~75 sec)

- "We froze the model and scored **2026 once** — it never saw that year."
- "Note: adding 2023–24 to training already lifted 2025 from 81% to ~86% —
  that's **data drift**, not tuning."
- "On 2026: **80.4% accuracy, 73.5% macro-F1** — well above the 68.7% majority
  and 65.2% rule baselines."
- "**Ice/Snow recall held steady (~69%), but Wet recall dropped** 72% → 62%."
- "So the model holds up a year out, with the weak spot in Wet."

## Conclusion (~45 sec)

- "Feature choice and model choice were both validated on held-out years, never
  on the test year."
- "HGB with 17 features is our practical model."
- "Next: unseen stations, and lag/rolling features for a true forecast."

---

# Likely questions — short answers

**Is this a forecast?**
No — it's a **nowcast**: predicts the condition *at* the observation using
current sensors, including pavement temperature. A 1-hour forecast needs
lag/rolling features.

**Why HGB?**
Handles **missing values natively**, captures nonlinear interactions, and was the
most accurate of the four families.

**Why not use all 27 features if validation was highest?**
It scored **worse on test**, included `subf` with **0% 2026 coverage**, and cost
more to train. The 17-feature set was within noise of the validation winner.

**Why does location matter so much?**
It's a **proxy for regional climate / station microclimate** — not causal. It's
our biggest caveat; we haven't validated on unseen stations.

**Why is Wet recall the weak class?**
Wet sits **between Dry and Ice/Snow** and is a minority; accuracy alone hides it.
Class weighting pushes recall up at a small accuracy cost.

**Why did 2026 drop vs 2025?**
**Drift** — 2026 is a truly unseen future year, with a gap year (2025) not in
training. Log loss also rose (0.41 → 0.66).

**How do you know it's not overfitting?**
**Chronological split**, separate held-out years, and the test set was **never
used** for feature or model selection.

**Why report macro-F1 and balanced accuracy, not just accuracy?**
Dry is ~68% of the data, so accuracy alone flatters the model. Macro-F1 exposes
the minority classes.

**How did you handle missing sensor values?**
`-99` → `NaN`; HGB handles the rest. Rows are **only dropped when the label is
missing**.

**Did you tune on the test set?**
No. Tuning used **2023–24 validation**; 2025 and 2026 were confirmation only.

**What's next?**
Station-held-out validation, **lag/rolling history** for a real forecast, and
local/solar time.
