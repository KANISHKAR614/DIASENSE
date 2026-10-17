# DiaSense — Two-Stage Explainable Diabetes Risk Estimation

DiaSense estimates diabetes risk in two steps on the same patient record:

- **Stage 1 (non-invasive):** age, gender, BMI, hypertension, heart disease, smoking history
- **Stage 2 (lab-value model, exploratory):** Stage 1 inputs plus HbA1c and blood glucose. In this dataset many lab values occur with only one label (target leakage), so Stage 2's high scores are **not** evidence of clinical refinement; Stage 1 is the primary result.

It reports probabilities (not just a 0/1 label), exact SHAP explanations, a what-if simulator, uncertainty estimates for the test metrics and a full model comparison.

Project notes: [problem definition and scope](docs/problem_definition.md) · [verified literature notes and research gap](docs/literature_survey.md).

> **Educational use only.** DiaSense is trained on a public Kaggle dataset. Its outputs are model estimates, **not medical diagnoses**.

## Dataset (mandatory source)

Kaggle [`iammustafatz/diabetes-prediction-dataset`](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset): 100,000 rows, 9 columns.
The CSV is **not** committed to this repo. To get it:

```bash
# Option A: Kaggle API (requires ~/.kaggle/kaggle.json)
kaggle datasets download -d iammustafatz/diabetes-prediction-dataset -p data/raw --unzip
# Option B: download manually from the Kaggle page and save as:
#   data/raw/diabetes_prediction_dataset.csv
```

Verified file SHA-256: `f233fc470e904201f35310d061cb46ca0a6bc7ca5c3e428b769fb4f87f69929b`

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # Python 3.14 (matches the committed model artifacts)
python scripts/train.py                       # ~5 min on 12 cores; regenerates artifacts/ and reports/
python scripts/evaluate_leakage.py            # read-only: leakage-controlled evaluation of the saved models
python scripts/evaluate_uncertainty.py        # read-only: bootstrap CIs + observed rate per risk band; checks saved models reproduce metrics.json
python scripts/feature_experiment.py          # CV on the training split only: per-fold raw-vs-engineered test + Stage 1 ablation (~1 min)
python scripts/make_figures.py                # read-only: redraws the EDA and SHAP figures from the data and saved models
pytest                                        # see "Tests" below
uvicorn diasense.api:app --reload --port 8000 # open http://localhost:8000
```

You don't need to retrain to run the app: the trained models in `artifacts/` are committed.
You do need to retrain if you change the scikit-learn version, because joblib pickles are version-specific.

## Using the app

Open `http://localhost:8000`. The app is a guided flow; the step bar at the top also lets you jump to any step, and browser Back/Forward work.

1. **Welcome**: what DiaSense does, how the two stages work, and the educational / no-clinical-validation disclaimer. Click **Enter DiaSense**.
2. **Sign in (demo access)**: any well-formed email with any non-empty password, or **Continue as guest (demo mode)**. Both open the same workflow; see *Authentication* below.
3. **Patient information**: the six Stage 1 inputs, validated in the browser and by the API.
4. **Stage 1 estimate** (primary): probability, plain-English interpretation, how often that risk band matched the labels on held-out records, and the Stage 1 SHAP explanation.
5. **Lab-value model** (optional, exploratory): add HbA1c and glucose and compare with Stage 1. The page explains the target leakage first.
6. **What-if**: change BMI, age, smoking, hypertension (and, for the lab-value model, the lab values). These are model simulations, not medical guarantees.
7. **Model performance**: plain-English Stage 1 metrics with 95% confidence intervals and a short Stage 1 vs lab-value comparison. Uncertainty tables, the leakage-controlled comparison, ROC/PR/calibration curves, confusion matrices, global SHAP, all-model tables and statistics are in expandable sections.
8. **Data & method**: dataset, preparation, methodology, evaluation and limitations. Audit, leakage details, the feature-engineering experiment (with significance tests and a Stage 1 ablation) and EDA figures are in expandable sections.

Inputs are kept while you move between steps and survive a page reload. They live only in this browser tab's `sessionStorage` until you click **Exit** or close the tab.

### Authentication
DiaSense has **no user accounts and no authentication**, so the sign-in screen is clearly labelled *"Demo sign-in only. Credentials are not verified, sent or stored. Do not enter a real password."*
- Any syntactically valid email plus any non-empty password opens the app as **demo access**; malformed emails and empty passwords get field messages.
- Credentials are never sent, logged or stored; both fields are cleared on entry. Only the access mode (`demo-signin` or `guest`) is kept in `sessionStorage`. Browser tests check that neither value appears in any request or in storage.
- **Continue as guest (demo mode)** needs no credentials and opens exactly the same workflow.

The demo session is a `sessionStorage` flag, not a security boundary: the API is open to anyone who can reach it. Real sign-in would need:
- a server-side identity provider or user store with salted password hashing (e.g. Argon2/bcrypt), or an external OAuth/OIDC provider;
- HTTPS;
- server-issued, `HttpOnly`/`Secure` session cookies or tokens checked by every API route;
- CSRF protection, rate limiting / lockout, and account recovery;
- a decision on what user data may be stored at all, since the app handles health information.

## Results (held-out test set, 19,230 records, identical for both stages)

Generated by `scripts/train.py` and, for the leakage analysis, `scripts/evaluate_leakage.py` (saved models only, no retraining).
Full tables: [`reports/results.md`](reports/results.md), [`reports/metrics.json`](reports/metrics.json), [`reports/leakage_evaluation.md`](reports/leakage_evaluation.md).
Thresholds were chosen to maximise F1 on **out-of-fold training predictions** and were never tuned on the test set.

### Primary result: Stage 1 (non-invasive inputs only)

| Model (selected by CV PR-AUC) | Records (positives) | ROC-AUC | PR-AUC | F1 | Recall | Specificity | Brier | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|---|
| Gradient Boosting (HistGB) | 19,230 (1,696) | 0.8280 | 0.3197 | 0.3795 | 0.5619 | 0.8646 | 0.0689 | 953 / 2,374 / 743 / 15,160 |

All five Stage 1 model families land within 0.01 ROC-AUC of each other (0.821–0.828). Without lab values, the limit is the available information, not the choice of algorithm.

### Exploratory: Stage 2 (adds HbA1c and glucose) — strongly affected by target leakage

| Model | Records (positives) | ROC-AUC | PR-AUC | F1 | Recall | Specificity | TP / FP / FN / TN |
|---|---|---|---|---|---|---|---|
| Stage 2 Gradient Boosting | all 19,230 (1,696) | 0.9775 | 0.8831 | 0.8122 | 0.7040 | 0.9971 | 1,194 / 50 / 502 / 17,484 |
| Data-derived rule (a diabetic-only lab value is present; no model) | all 19,230 (1,696) | — | — | 0.8082 | 0.6781 | 1.0000 | 1,150 / 0 / 546 / 17,534 |
| Stage 1 model | 7,030 shared-range (546) | 0.8196 | 0.2812 | 0.3318 | 0.5238 | 0.8624 | 286 / 892 / 260 / 5,592 |
| Stage 2 model | 7,030 shared-range (546) | 0.8136 | 0.2676 | 0.1375 | 0.0806 | 0.9923 | 44 / 50 / 502 / 6,434 |
| Stage 1 × lab likelihood ratios | 7,030 shared-range (546) | 0.8190 | 0.2792 | 0.3298 | 0.4817 | 0.8788 | 263 / 786 / 283 / 5,698 |

Stage 2's 1,194 true positives are the 1,150 rule-region records plus 44 of the 546 shared-range positives, and all 50 of its false positives are in the shared range.

- A rule with no model nearly matches Stage 2 (F1 0.8082 vs 0.8122, precision 1.0000).
- On the 7,030 *shared-range* test records (lab values seen with both labels, 546 positives), Stage 2 is **worse** than Stage 1. Stage 2 − Stage 1, paired bootstrap 95% CI: ΔROC-AUC [−0.0093, −0.0025], ΔPR-AUC [−0.0266, −0.0015].
- The all-record Stage 2 − Stage 1 statistics (ΔROC-AUC CI [0.141, 0.158], ΔPR-AUC CI [0.542, 0.583], McNemar χ² = 2156.1) are computed correctly, but they measure the leakage, not clinical refinement.
- The ADA cut-off rule (HbA1c ≥ 6.5 % or glucose ≥ 200 mg/dL, F1 0.3763) is a weak baseline: in the raw CSV, 15,606 non-diabetic records have HbA1c 6.5/6.6 and 6,953 have glucose 200.

### Data caveat: target leakage in the lab values
Each HbA1c / glucose value in this dataset either occurs with both labels (*shared range*) or with only one label:

| | Only on diabetic records | Only on non-diabetic records |
|---|---|---|
| HbA1c (%) | 6.8, 7.0, 7.5, 8.2, 8.8, 9.0 | 3.5, 4.0, 4.5, 4.8, 5.0 |
| Glucose (mg/dL) | 220, 240, 260, 280, 300 | 80, 85, 90, 100, 158 |

| Records with… | Raw CSV | After deduplication | Held-out test |
|---|---|---|---|
| a diabetic-only value (all diabetic) | 5,687 | 5,671 | 1,150 |
| a non-diabetic-only value (none diabetic) | 58,536 | 56,087 | 11,050 |
| shared-range values only | 35,777 (2,813 positives) | 34,388 (2,811) | 7,030 (546) |

- No record holds values from both sides.
- Within the shared range, the diabetes rate stays between 7.1 % and 8.6 % across HbA1c values and between 7.2 % and 8.5 % across glucose values: there is no dose-response.
- "Every record above the highest non-diabetic value is diabetic" would be true of any dataset. The evidence is the size of the single-label regions, on both sides.
- So a single-label lab value fixes the label by itself. Stage 2's high scores reflect how the dataset was built and are **not** evidence of real-world diagnostic accuracy.
- The data-derived rule reconstructs the labelling scheme exactly. Value sets learned on the training split label every single-label test record correctly (0 exceptions), so the rule and the rule + Stage 1 hybrid are diagnostics of the dataset, not clinical baselines.
- **Why no Stage 2 model can do better here:**
  - Within each class, the lab values are independent of every Stage 1 input and of each other (0 of 26 chi-square tests significant after Bonferroni correction).
  - Each shared value is about equally likely under either label: likelihood ratios 0.85–1.08 on the training split.
  - Updating the Stage 1 probability with these ratios gives shared-range ROC-AUC 0.8190, vs 0.8196 for Stage 1 alone.

  So the lab values carry information only through the single-label values. Retraining Stage 2 cannot fix this; it needs a dataset with real laboratory measurements and independently assigned diagnoses.
- Stage 1 never sees the lab values, so it is the primary result.

### Stage 1 checks
- **No implementation leakage found.** Exact duplicates are removed before the split; scaling and encoding are fitted inside training folds; feature engineering uses fixed published cut-offs; tuning, model selection and thresholds use training data only. Every reported metric reproduces from the saved models.
- **Overlap.** 20 test records (0.1 %) share all 8 inputs with a training record. 5,557 (28.9 %) share their six Stage 1 inputs, mostly through the imputed BMI below. Stage 1 does *not* benefit from that overlap: ROC-AUC 0.8026 on those records vs 0.8302 on the rest. There is no patient ID, so deduplication can only be on exact records.
- **Imputed BMI.** BMI is exactly 27.32 in 25,495 raw records (25.5 %), a constant the dataset authors used for missing values; the diabetes rate is 6.0 % there vs 9.35 % elsewhere. Stage 1 performs better on records with a recorded BMI (ROC-AUC 0.8349) than on imputed ones (0.7891), so it does not rely on this artefact, but a user-entered BMI of 27.32 is scored like an imputed one.
- **What Stage 1 does and doesn't show.** It is a defensible demonstration of predicting *this dataset's* diabetes label from six non-invasive inputs. It has no external or clinical validation, and the label's own provenance is unknown.

The API and dashboard mark Stage 2 as exploratory. They warn when a lab value is a single-label value, or one that never occurs in the training data (e.g. HbA1c 6.7 % or glucose 210 mg/dL). Stage 2 is a tree model trained on 18 discrete values per lab, so its output can jump between neighbouring values (HbA1c 6.6 % → 0.09, 6.7 % → > 0.99 for the example patient in `reports/leakage_evaluation.md`).

## Methodology summary

| Step | Implementation |
|---|---|
| Audit | Schema check, missing values (none), 3,854 exact duplicates, rare categories, imputed BMI, two-sided label-leakage audit (`diasense/data.py`, `diasense/leakage.py`) |
| Cleaning | Exact duplicates are dropped **before** the split. Smoking `No Info` (35.8 %) is kept as its own category. Minors and high BMI values are kept because they are plausible |
| Split | One stratified 80/20 split (seed 42), shared by both stages |
| Preprocessing | `StandardScaler` + `OneHotEncoder(handle_unknown="ignore")` inside sklearn `Pipeline`s, so they are fitted on training folds only |
| Feature engineering | Stateless (fixed published cut-offs): WHO BMI class, age×BMI, comorbidity count, adult flag; Stage 2 adds ADA HbA1c/glucose range flags. Per-fold CV test (`scripts/feature_experiment.py`, Nadeau–Bengio corrected t-test): a small but consistent gain for Logistic Regression (Stage 1 +0.0041 PR-AUC, 5/5 folds, p = 0.011; Stage 2 +0.0122, p = 0.006), **no evidence of a gain** for the deployed Gradient Boosting (Stage 1 +0.0005, p = 0.64) or the Decision Tree. Stage 1 drop-one ablation: removing any input lowers mean CV PR-AUC (age −0.052, BMI −0.050, hypertension −0.012, heart disease −0.011, smoking −0.005, gender −0.003) |
| Models | Logistic Regression, Decision Tree, Random Forest, HistGradientBoosting, MLP neural network |
| Tuning | `GridSearchCV` (3-fold, PR-AUC), then 5-fold stratified CV of the best configuration |
| Evaluation | Accuracy, precision, recall, specificity, F1, ROC-AUC, PR-AUC, confusion matrices, Brier score, ECE, calibration curves; isotonic calibration comparison (fitted with 5-fold CV on the training split only). Bootstrap 95% CIs for every test metric and observed diabetes rate per risk band (`scripts/evaluate_uncertainty.py`); the saved models reproduce every metric in `metrics.json` |
| Stage comparison | Same test records; McNemar test, paired bootstrap CIs, reclassification table, ADA-rule baseline. Leakage-controlled comparison (data-derived rule, rule + Stage 1 hybrid, shared-range records) in `scripts/evaluate_leakage.py` |
| Explainability | Exact interventional Shapley values over the raw inputs (all 2ⁿ coalitions), cross-checked against `shap.ExactExplainer` (max abs. difference 6e-17); permutation importance |
| What-if | Re-runs the model on modified inputs, plus a sensitivity sweep across one feature |

## Tests

`pytest` runs 75 tests: pipeline, leakage, statistics and API tests, plus 19 headless-Chromium browser tests of the guided flow
(welcome, demo sign-in validation and credential handling, guest entry, all six steps, What-if regressions, report sections, phone-width layout).
The browser tests skip if no runnable Chromium is found (`sudo apt install libnss3 libasound2t64`, or set `DIASENSE_CHROME`).

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check and loaded models |
| GET | `/api/metadata` | Features, valid ranges, selected models |
| GET | `/api/metrics` | All generated evaluation results |
| GET | `/api/leakage-evaluation` | The leakage-controlled comparison (`reports/leakage_evaluation.json`) |
| GET | `/api/uncertainty-evaluation` | Bootstrap CIs and per-band observed rates (`reports/uncertainty_evaluation.json`) |
| GET | `/api/feature-experiment` | Per-fold feature-engineering test and Stage 1 ablation (`reports/feature_experiment.json`) |
| POST | `/api/assess` | Stage 1, plus Stage 2 if lab values are given, with explanations |
| POST | `/api/predict` | `{stage, inputs, explain}` |
| POST | `/api/what-if` | `{stage, inputs, changes}` returns the original vs new probability |
| POST | `/api/sweep` | Risk curve across one numeric feature; for a lab feature also the probabilities at the 18 training values |

Interactive docs are at `/docs`. Invalid input (including `NaN` / `Infinity`) returns HTTP 422 with field-level messages. A missing report returns HTTP 503 naming the script that generates it.
Every prediction carries `exploratory` (true for Stage 2) and `warnings`: one entry per lab value that never occurs in the training data (`out_of_training_distribution`) or occurs with only one label (`single_label_value`). `/api/what-if` returns the same fields for the modified record.

## Project layout

```
diasense/      config, data, features, evaluation, explain, leakage, inference, eda, plots, api
scripts/       train.py (the full reproducible pipeline); evaluate_leakage.py, evaluate_uncertainty.py, make_figures.py (read-only, saved models); feature_experiment.py (training-split CV only)
web/           index.html, styles.css, app.js (vanilla JS + Chart.js; welcome → demo sign-in → six-step flow)
artifacts/     trained Stage 1/2 models, SHAP background, deployment.json
reports/       metrics.json, results.md, train_log.txt, figures/; leakage_evaluation, uncertainty_evaluation, feature_experiment (.json + .md)
tests/         pipeline, leakage and API tests; headless-Chromium browser tests (web_helpers.py, conftest.py)
docs/          problem definition, verified literature notes, rubric compliance matrix, evidence notes for the team
```

## Deployment

The app is a single Docker container (`Dockerfile`) that serves both the API and the static UI.

**Render (Blueprint):** push to GitHub, then in Render choose New → Blueprint, pick the repo, and it reads `render.yaml`. The health check path is `/api/health`.
**Any Docker host:** `docker build -t diasense . && docker run -p 8000:8000 diasense`.

## Academic integrity note
The code, tests and generated results were produced with AI assistance (Claude Code). The project report, literature review and presentation text must be written by the student team. `docs/evidence_notes.md` lists verifiable facts and file references to support that writing; it is not report text.
