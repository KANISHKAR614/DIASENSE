# Evidence Notes for the Team (facts and pointers, not report text)

These notes list verifiable facts from the executed pipeline so the team can write its own report.
Check each one against the cited file before using it.

## Dataset facts — `reports/metrics.json → dataset`
- 100,000 rows × 9 columns. 0 missing values. 3,854 exact duplicates (removed → 96,146).
- Positive rate 8.5 % raw. Train 76,916 / test 19,230; both 8.82 % positive after dedupe.
- Gender: 18 "Other". Smoking "No Info": 35.8 %. Age < 18: 17,219 rows. BMI > 60: see `bmi_over_60`.
- HbA1c and glucose take only 18 distinct values each (see `eda_glycemic_positive_rate.png`).
- **Label-rule finding:** the max HbA1c among non-diabetics is 6.6 and the max glucose is 200. All 5,687 records above either value are diabetic.

## Modelling facts — `reports/results.md`
- Selection rule: highest mean 5-fold CV PR-AUC on training data, which picked HistGradientBoosting for both stages.
- Decision threshold: F1-optimal on out-of-fold training predictions (Stage 1 ≈ 0.18, Stage 2 ≈ 0.42).
- At threshold 0.5, Stage 1 models have high accuracy (~0.91) but recall ≤ 0.08. This is a class-imbalance point worth discussing (accuracy is misleading here).
- Isotonic calibration barely changed the Brier score (0.0689 → 0.0688; 0.0234 → 0.0233), so the boosted models were already well calibrated (ECE ≈ 0.002–0.003).
- Stage 1 → Stage 2 reclassification at the chosen thresholds: see `reclassification_stage1_rows_stage2_cols`.
- A pure rule (HbA1c ≥ 6.5 or glucose ≥ 200) gives F1 0.376 on the test set, versus 0.812 for the Stage 2 model.

## Explainability facts — `reports/metrics.json → explainability`
- Stage 1 global importance (mean |SHAP|): age > BMI > smoking ≈ hypertension > gender > heart disease.
- Stage 2: HbA1c dominates, followed by glucose, then age and BMI.
- SHAP method: exact Shapley values over 2ⁿ coalitions, with an interventional background of 50 training rows. The values agree with `shap.ExactExplainer` to 6e-17.

## Things the team should be ready to explain in the viva
- Why duplicates are removed before splitting, and why the scaler sits inside the Pipeline.
- Why PR-AUC (not accuracy) was used for selection with 8.8 % prevalence.
- Why Stage 2 metrics overstate real-world performance (the label-rule finding).
- Why all Stage 1 models perform about the same (limited information in six non-invasive features).
- Limitations: one dataset, likely partly synthetic labels, no external validation, no per-prediction uncertainty intervals.

## Reproduce
`python scripts/train.py` (seed 42) → regenerates every number and figure listed above.
