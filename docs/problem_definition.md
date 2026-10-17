# DiaSense — Problem Definition, Objectives and Scope (Rubric criterion 1)

> Structured project notes for the team. Every factual statement points to a file in this repository or to a
> reference in [`literature_survey.md`](literature_survey.md). The final report must be written by the team in
> their own words (criterion 12 is out of scope here).

## 1. Problem
Most diabetes-prediction projects built on public tabular datasets output a single yes/no label from a mixed bundle of
inputs that includes laboratory tests, report accuracy on an imbalanced dataset, and do not show *why* a prediction
was made or how reliable it is. Two practical gaps follow:

1. **Access.** A first risk appraisal should be possible without a blood test; non-invasive risk scores such as
   FINDRISC [R1] show that this is a recognised need.
2. **Transparency.** A bare label gives no probability, no per-input explanation, no "what if" view and no
   indication of how trustworthy the number is [R5, R7, R8].

A third problem appeared during this project and is now part of its scope: in the chosen Kaggle dataset, many HbA1c and
glucose values occur with only one label (target leakage; `reports/leakage_evaluation.md`). A naive two-stage model
therefore *looks* like laboratory values greatly improve prediction when they mostly reveal the label [R10, R11].

## 2. Motivation
- Diabetes is diagnosed clinically from HbA1c / plasma-glucose thresholds [R2]; a risk tool should not pretend to replace that.
- With 8.8 % positives (`reports/metrics.json → dataset.split`), accuracy is misleading (a model that flags nobody
  scores ~91 %), so evaluation must emphasise PR-AUC, recall, specificity and calibration [R6, R7].
- Explanations and counterfactual-style "what if" views help a user understand a model's output [R8, R9], but they
  explain the *model*, not the disease.

## 3. Target users
- **Students, instructors and reviewers** studying explainable, leakage-aware ML on health data (primary).
- **Non-clinical demonstration users** who want to see how a probability, an explanation and a what-if scenario relate.
- **Not** patients or clinicians making care decisions: DiaSense has no clinical validation (see Limitations).

## 4. Objectives (each mapped to evidence)
| # | Objective | Status / evidence |
|---|---|---|
| O1 | Audit the Kaggle dataset (schema, labels, balance, duplicates, missing/suspicious values) | Done — `diasense/data.py::audit`, `reports/metrics.json → dataset.audit` |
| O2 | Leakage-safe preprocessing and a fixed, shared train/test split | Done — `diasense/data.py`, `diasense/features.py`, `tests/test_pipeline.py` |
| O3 | Compare five model families with CV tuning, select on training data only | Done — `scripts/train.py`, `reports/results.md` |
| O4 | Stage 1: probability from six non-invasive inputs (**primary result**) | Done — test ROC-AUC 0.828 (95 % CI 0.819–0.837), `reports/uncertainty_evaluation.md` |
| O5 | Stage 2: add HbA1c + glucose and test whether it genuinely adds information | Done — it does not on leakage-free records; kept **exploratory** (`reports/leakage_evaluation.md`) |
| O6 | Full evaluation: threshold metrics, ROC/PR-AUC, Brier, calibration, confusion matrices, CIs, McNemar, rule baselines | Done — `reports/metrics.json`, `reports/uncertainty_evaluation.md` |
| O7 | Exact SHAP explanations, global importance, what-if and sensitivity analysis | Done — `diasense/explain.py`, `/api/assess`, `/api/what-if`, `/api/sweep` |
| O8 | A usable, validated web interface with clear limitations | Done — `web/`, browser tests in `tests/test_web_*.py` |

## 5. Scope
**In scope:** the Kaggle `iammustafatz/diabetes-prediction-dataset` (100,000 rows); binary classification of its
`diabetes` label; five scikit-learn model families; two input stages; post-hoc explanation, what-if analysis,
uncertainty reporting on the held-out test set; a local / single-container web app.

**Out of scope:** clinical diagnosis or treatment advice; external or prospective validation; other datasets; real
user accounts and authentication (the sign-in screen is a labelled demo); per-patient confidence intervals.

## 6. Limitations (verified)
- One public dataset with undocumented provenance and labelling; no external or clinical validation.
- Lab values carry target leakage on both sides (single-label values), so Stage 2's high scores are not evidence of diagnostic accuracy.
- BMI 27.32 is an imputed constant for 25.5 % of raw rows; age is top-coded at 80; no patient IDs, so only exact duplicates can be removed.
- Probabilities reflect this dataset's 8.8 % prevalence, not any real population.
- Uncertainty is reported for test metrics and per risk band, not as a per-patient interval.

## 7. Relevance
The project demonstrates, on real data, a complete and reproducible workflow — audit, leakage control, model comparison,
calibration, explanation and honest reporting — and shows concretely how an apparently strong result (Stage 2) can be
an artefact of dataset construction. That is the main lesson of leakage studies in ML-based science [R10, R11].
