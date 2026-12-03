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
- [2026 accuracy / macro-F1 / Ice recall from `holdout_2026_metrics.json`]
- Limitations: nowcast, single external year, location is a proxy, Wet still hard
- Next: unseen stations, lag/rolling features for a real forecast

**Figures:** `fig_year_compare.png` (2025 vs 2026). Optional second:
`fig_2026_by_month.png`.

**Say:** "The model held up on a brand-new year, with [X] accuracy. The remaining
weaknesses are Wet recall and the fact that this is a nowcast, not a forecast."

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
