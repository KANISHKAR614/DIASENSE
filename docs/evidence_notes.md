# Evidence Notes for the Team (facts and pointers, not report text)

These notes list verifiable facts from the executed pipeline so the team can write its own report.
Check each one against the cited file before using it.

## Dataset facts — `reports/metrics.json → dataset`
- 100,000 rows × 9 columns. 0 missing values. 3,854 exact duplicates (removed → 96,146).
- Positive rate 8.5 % raw. Train 76,916 / test 19,230; both 8.82 % positive after dedupe.
- Gender: 18 "Other". Smoking "No Info": 35.8 %. Age < 18: 17,219 rows. BMI > 60: see `bmi_over_60`.
- HbA1c and glucose take only 18 distinct values each (see `eda_glycemic_positive_rate.png`).
- The audit counts above (duplicates, "Other", "No Info", age < 18, BMI > 60) are on the **raw** 100,000 rows; the split counts are after deduplication.

## Target leakage in the lab values — `reports/leakage_evaluation.md` / `.json`
- Each HbA1c / glucose value occurs either with both labels (*shared range*) or with only one label:
  - only on diabetic records: HbA1c 6.8, 7.0, 7.5, 8.2, 8.8, 9.0 %; glucose 220, 240, 260, 280, 300 mg/dL;
  - only on non-diabetic records: HbA1c 3.5, 4.0, 4.5, 4.8, 5.0 %; glucose 80, 85, 90, 100, 158 mg/dL.
- Records holding a diabetic-only value: 5,687 raw → 5,671 after dedupe → 1,150 in the test split (all diabetic).
  Non-diabetic-only: 58,536 raw → 56,087 → 11,050 (none diabetic). Shared range only: 35,777 (2,813 positives) → 34,388 (2,811) → 7,030 (546).
- Within the shared range the diabetes rate stays between 7.1 % and 8.6 % across HbA1c values and between 7.2 % and 8.5 % across glucose values (no dose-response).
- Careful wording: "every record above the highest non-diabetic value is diabetic" is true of *any* dataset by construction. The evidence is the size of the single-label regions on both sides and the flat rate inside the shared range.
- Glucose 158 mg/dL never occurs on a diabetic record, while 155 and 159 do. This looks like an artefact of how the dataset was built, not physiology.
- **The rule reconstructs the labelling scheme:** value sets learned on the training split label every single-label test record correctly (0 exceptions).
- **Why Stage 2 cannot improve on Stage 1 in the shared range:** within each class the lab values are independent of all six Stage-1 inputs and of each other (0 of 26 chi-square tests significant after Bonferroni). The shared values' likelihood ratios are 0.85–1.08. Updating Stage 1 by those ratios gives shared-range ROC-AUC 0.8190 vs 0.8196 for Stage 1 alone. So the labs are informative only through the single-label values. This is a property of the data that retraining cannot change.

## Stage 1 checks — `reports/leakage_evaluation.md` §6
- No implementation leakage found: dedupe before split, preprocessing fitted inside training folds, fixed-cut-off feature engineering, tuning / selection / thresholds on training data only.
- 5,557 test records (28.9 %) share their six Stage-1 inputs with a training record (mostly via the imputed BMI). Stage 1 does worse on them (ROC-AUC 0.8026) than on the rest (0.8302), so the overlap does not inflate it.
- BMI 27.32 is an imputed constant in 25,495 raw records (25.5 %; diabetes rate 6.0 % vs 9.35 %). Stage 1 ROC-AUC is 0.8349 with a recorded BMI vs 0.7891 with the imputed value.

## Modelling facts — `reports/results.md`
- Selection rule: highest mean 5-fold CV PR-AUC on training data, which picked HistGradientBoosting for both stages.
- Decision threshold: F1-optimal on out-of-fold training predictions (Stage 1 ≈ 0.18, Stage 2 ≈ 0.42).
- At threshold 0.5, Stage 1 models have high accuracy (~0.91) but recall ≤ 0.08. This is a class-imbalance point worth discussing (accuracy is misleading here).
- Isotonic calibration barely changed the Brier score (0.0689 → 0.0688; 0.0234 → 0.0233), so the boosted models were already well calibrated (ECE ≈ 0.002–0.003).
- Stage 1 → Stage 2 reclassification at the chosen thresholds: see `reclassification_stage1_rows_stage2_cols`.
- **Stage 1 is the primary result** (test ROC-AUC 0.8280, PR-AUC 0.3197, F1 0.3795). **Stage 2 is exploratory** because of the leakage above.
- The ADA rule (HbA1c ≥ 6.5 or glucose ≥ 200) gives F1 0.3763, but it is a weak baseline: many non-diabetic records sit exactly on those values. The **data-derived rule** (a diabetic-only lab value is present, sets taken from the training split) gives F1 0.8082 with precision 1.0000, against 0.8122 for the Stage 2 model (`reports/leakage_evaluation.md`).
- On the 7,030 shared-range test records Stage 2 is slightly worse than Stage 1: ROC-AUC 0.8136 vs 0.8196, PR-AUC 0.2676 vs 0.2812, F1 0.1375 vs 0.3318. Paired bootstrap 95% CI for Stage 2 − Stage 1: ΔROC-AUC [−0.0093, −0.0025], ΔPR-AUC [−0.0266, −0.0015].
- So the all-record McNemar test and Δ-AUC CIs are correct computations, but they measure the leakage, not clinical refinement.
- Feature-engineering experiment (`reports/feature_experiment.md`, same 5 folds as training, Nadeau–Bengio corrected paired t-test): Logistic Regression gains a small but consistent amount (Stage 1 +0.0041 PR-AUC, 5/5 folds, p = 0.011; Stage 2 +0.0122, p = 0.006 — the Stage 2 flags are built on the leaked lab values). The deployed Gradient Boosting shows **no evidence of a gain** (Stage 1 +0.0005, p = 0.64; Stage 2 +0.0007, p = 0.44), nor does the untuned Decision Tree. (The earlier note that the LR change was "within fold SD" compared against the wrong spread: the per-fold *differences* are very consistent.)
- Stage 1 drop-one ablation (Gradient Boosting, CV): removing age (−0.052 PR-AUC) or BMI (−0.050) hurts most; hypertension −0.012, heart disease −0.011, smoking −0.005, gender −0.003. All six inputs are kept.

## Explainability facts — `reports/metrics.json → explainability`
- Stage 1 global importance (mean |SHAP|): age > BMI > smoking ≈ hypertension > gender > heart disease.
- Stage 2: HbA1c dominates, followed by glucose, then age and BMI.
- SHAP method: exact Shapley values over 2ⁿ coalitions, with an interventional background of 50 training rows. The values agree with `shap.ExactExplainer` to 6e-17.
- In the SHAP summary plots, colour is the feature's value percentile (colour bar). Categorical features (smoking, gender) have no order and are grey.
- Stage 2's dominant HbA1c / glucose SHAP values mostly reflect the single-label values, not a clinical gradient.

## Things the team should be ready to explain in the viva
- Why duplicates are removed before splitting, and why the scaler sits inside the Pipeline.
- Why PR-AUC (not accuracy) was used for selection with 8.8 % prevalence.
- Why Stage 2 metrics overstate real-world performance: the single-label lab values on both sides, the data-derived rule matching Stage 2, and Stage 2 not beating Stage 1 on shared-range records.
- Why all Stage 1 models perform about the same (limited information in six non-invasive features).
- Limitations: one dataset, likely partly synthetic labels, no external validation, no per-patient uncertainty intervals (uncertainty is reported for test metrics and per risk band).

## Uncertainty facts — `reports/uncertainty_evaluation.md`
- The saved models reproduce every test metric and confusion matrix in `metrics.json` exactly.
- Stage 1 bootstrap 95% CIs (1,000 resamples): ROC-AUC 0.828 (0.819–0.837), PR-AUC 0.320 (0.298–0.343), F1 0.380 (0.362–0.397), recall 0.562 (0.538–0.588), specificity 0.865 (0.860–0.870), Brier 0.0689 (0.0663–0.0715).
- Stage 1 is well calibrated per band: Low 2.9 % predicted vs 3.0 % observed (13,270 records), Moderate 18.2 % vs 17.6 % (4,842), Elevated 38.6 % vs 39.9 % (1,099). Only 19 test records reach the High band (observed 57.9 %, CI 36.3–76.9 %), so Stage 1 rarely gives high risk.
- Calibration (isotonic) was fitted with 5-fold CV on the training split; the test set only scores it.

## Reproduce
`python scripts/train.py` (seed 42) → regenerates the training results and figures.
`python scripts/evaluate_leakage.py` → regenerates `reports/leakage_evaluation.*` from the saved models (no training).
`python scripts/make_figures.py` → redraws the glycemic-boundary and SHAP figures from the saved models (no training).
