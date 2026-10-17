# DiaSense: Project Execution Progress & Verification Log

**Lead Architect:** Gemini 3.8 Flash  
**Implementation Agent:** Claude Code (CLI)  
**Target Milestone:** Review III (22 October 2026)  
**Last Updated:** 2026-10-17 (rubric 1–11 improvements; see section 4)

---

## 1. Rubric Scorecard & Status (100 Marks Total)

| Criterion # | Rubric Criteria | Marks | Review Target | Status | Responsible | Verification Evidence |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | Problem Definition & Objectives | 5 | Review I | 🟡 Documented | Team / Gemini | Problem framing & 2-stage scope outlined in `PROJECT_PLAN.md` & PPT. |
| **2** | Literature Survey & Research Gap | 8 | Review I | 🟡 Documented | Team | Research gap (progressive assessment + XAI) defined in slide deck & plan. |
| **3** | Dataset & Data Understanding | 8 | Review I | 🟢 Implemented | Claude / Gemini | Real CSV audited (SHA-256 recorded); `reports/metrics.json → dataset.audit`; two-sided label-leakage analysis in `reports/leakage_evaluation.md`. |
| **4** | Data Preprocessing | 5 | Review I | 🟢 Implemented | Claude Code | Pipeline with leakage prevention, imputers, scalers, encoders. |
| **5** | Exploratory Data Analysis | 7 | Review I | 🟢 Implemented | Claude Code | Automated plots, distribution checks, correlation matrix in `reports/figures/eda_*.png` (script, not notebook). |
| **6** | Feature Engineering & Selection | 7 | Review I | 🟢 Implemented | Claude Code | BMI categories, Age-BMI interactions, experimental validation. |
| **7** | Implementation (LR, DT, RF, GB, ANN) | 10 | Review II | 🟢 Implemented | Claude Code | 5 model families, stratified $K$-fold CV, hyperparameter search. |
| **8** | Novelty / Proposed Framework | 10 | Review II | 🟢 Implemented | Claude Code | Two-stage pipeline on identical held-out records, calibration, what-if. |
| **9** | Model Evaluation & Analysis | 8 | Review II | 🟢 Implemented | Claude Code | Acc, Prec, Rec, F1, Spec, ROC-AUC, PR-AUC, Brier score, McNemar test. |
| **10** | Explainability & Interpretation | 8 | Review II | 🟢 Implemented | Claude Code | Exact SHAP local bars (UI/API), global mean|SHAP|, summary plots, permutation importance. |
| **11** | Application / User Interface | 4 | Review II | 🟢 Implemented | Claude Code | Interactive web dashboard with risk gauge, comparison, what-if sliders. |
| **12** | Documentation & Presentation | 15 | Review III | 🟡 In Progress | Student Authors | `PROJECT_PLAN.md` created; student report drafting to ensure 0% AI content. |
| **13** | Viva & Individual Contribution | 5 | Review III | ⚪ Pending | Kishor, Ramsundar, Kanishkar | Viva prep guide, individualized role ownership, mock defense. |

*Status Legend: ⚪ Not Started | 🟡 In Progress / Documented | 🟢 Verified & Complete*

---

## 2. Micro-Task Execution Log

| Task ID | Phase | Description | Assigned Agent | Status | Gemini Architect Review | Test/Artifact Link |
| :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **T0.1** | 0 | Initialize Git repository, create `.gitignore`, configure branch | Claude Code | 🟢 Done | Repo initialised on `main` | `git status` |
| **T0.2** | 0 | Setup dedicated Python virtual environment (`.venv`) & `requirements.txt` | Claude Code | 🟢 Done | Verify python version & no bloat | `pip check` |
| **T0.3** | 0 | Place Kaggle dataset in `data/raw/` & run schema validation script | Claude Code | 🟢 Done | Validate 9 columns, 100k rows, zero target leakage | `tests/test_pipeline.py` |
| **T1.1** | 1 | Create stratified 80/20 train-test split module with frozen seed | Claude Code | 🟢 Done | Verify identical held-out test set for Stage 1 & 2 | `diasense/data.py` |
| **T1.2** | 1 | Build leakage-free `scikit-learn` preprocessing pipelines | Claude Code | 🟢 Done | Verify `fit` only on train fold | `diasense/features.py` |
| **T1.3** | 1 | Generate automated EDA visual report and distribution figures | Claude Code | 🟢 Done | Verify high-res plots for Review III report | `diasense/eda.py`, `reports/figures/eda_*.png` |
| **T1.4** | 1 | Implement & benchmark clinical feature engineering combinations | Claude Code | 🟢 Done | Compare baseline vs engineered features | `diasense/features.py` |
| **T2.1** | 2 | Train & cross-validate Stage 1 models (LR, DT, RF, GB, ANN) | Claude Code | 🟢 Done | Stratified 5-fold CV, PR-AUC, Sensitivity | `scripts/train.py` |
| **T2.2** | 2 | Train & cross-validate Stage 2 models (identical candidate set) | Claude Code | 🟢 Done | Stratified 5-fold CV, incremental gain | `scripts/train.py` |
| **T2.3** | 2 | Run hyperparameter tuning for top performing models | Claude Code | 🟢 Done | Verify no overfit on validation folds | `scripts/train.py` |
| **T3.1** | 3 | Run fair comparative evaluation on identical held-out test set | Claude Code | 🟢 Done | Verify exact same records used for Stage 1 & 2 | `diasense/evaluation.py` |
| **T3.2** | 3 | Implement probability calibration (Platt/Isotonic) & Brier score | Claude Code | 🟢 Done | Calibration curve & ECE verification | `scripts/train.py` (calibration) |
| **T4.1** | 4 | Integrate SHAP explainability engine (TreeExplainer / Linear) | Claude Code | 🟢 Done | Verify local waterfall & global summary | `diasense/explain.py`|
| **T4.2** | 4 | Build What-If counterfactual simulation engine | Claude Code | 🟢 Done | Verify plausible physiological ranges | `diasense/explain.py` |
| **T5.1** | 5 | Develop FastAPI backend endpoints for Stage 1, Stage 2, XAI, What-If | Claude Code | 🟢 Done | API contracts, input validation, schemas | `diasense/api.py` |
| **T5.2** | 5 | Develop modern, responsive web UI with risk gauge & what-if slider | Claude Code | 🟢 Done | Usability, aesthetics, responsive cards | `web/index.html` |
| **T6.1** | 6 | Generate reproducible metric tables, confusion matrices & curves | Claude Code | 🟢 Done | Zero synthetic/hallucinated figures | `reports/` |
| **T6.2** | 6 | Draft academic report structure & student viva preparation guide | Lead Architect | ⚪ Pending | Ensure compliance with 0% AI policy | `docs/viva_prep.md` |

---

## 3. Verified Benchmark & Results Registry

*Populated from `reports/metrics.json`, generated by `scripts/train.py` on the real Kaggle CSV (SHA-256 `f233fc470e904201…`) on 2026-10-16 14:56:20. Held-out test set: 19,230 records, identical for both stages. Threshold = F1-optimal on out-of-fold training predictions.*

| Model Name | Stage | Accuracy | Precision | Recall (Sens.) | Specificity | F1-Score | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 1 | 0.8536 | 0.3014 | 0.5006 | 0.8878 | 0.3762 | 0.8261 | 0.3131 | 0.0693 |
| Decision Tree | 1 | 0.8515 | 0.2969 | 0.5000 | 0.8855 | 0.3726 | 0.8212 | 0.3016 | 0.0698 |
| Random Forest | 1 | 0.8244 | 0.2732 | 0.5967 | 0.8465 | 0.3748 | 0.8282 | 0.3200 | 0.0689 |
| Gradient Boosting | 1 | 0.8379 | 0.2864 | 0.5619 | 0.8646 | 0.3795 | 0.8280 | 0.3197 | 0.0689 |
| Neural Network (MLP) | 1 | 0.8583 | 0.3076 | 0.4847 | 0.8945 | 0.3764 | 0.8270 | 0.3165 | 0.0692 |
| Logistic Regression | 2 | 0.9604 | 0.8533 | 0.6651 | 0.9889 | 0.7475 | 0.9633 | 0.8297 | 0.0311 |
| Decision Tree | 2 | 0.9719 | 0.9817 | 0.6946 | 0.9987 | 0.8135 | 0.9725 | 0.8682 | 0.0243 |
| Random Forest | 2 | 0.9708 | 0.9573 | 0.6999 | 0.9970 | 0.8086 | 0.9721 | 0.8731 | 0.0243 |
| Gradient Boosting | 2 | 0.9713 | 0.9598 | 0.7040 | 0.9971 | 0.8122 | 0.9775 | 0.8831 | 0.0234 |
| Neural Network (MLP) | 2 | 0.9695 | 0.9512 | 0.6899 | 0.9966 | 0.7997 | 0.9727 | 0.8687 | 0.0251 |

Selected for deployment (by CV PR-AUC): Stage 1 = Gradient Boosting, Stage 2 = Gradient Boosting.
**Stage 1 rows are the primary result. Stage 2 rows are exploratory**, because the lab values leak the label:
- HbA1c ≥ 6.8 / glucose ≥ 220 occur only on diabetic records (5,687 raw, 1,150 test records);
- HbA1c ≤ 5.0 / glucose 80, 85, 90, 100, 158 occur only on non-diabetic records (58,536 raw, 11,050 test records).

On the 7,030 shared-range test records, Stage 2 is no better than Stage 1 (ROC-AUC 0.8136 vs 0.8196), and a data-derived rule nearly matches Stage 2 overall (F1 0.8082 vs 0.8122). See `reports/leakage_evaluation.md`.

---

## 4. Current Blocker / Next Action Item
- **2026-10-17 (rubric 1–11 pass, no retraining, nothing committed):**
  - Added `docs/problem_definition.md` and `docs/literature_survey.md` (16 references, each verified online).
  - EDA figures corrected and redrawn.
  - New `scripts/evaluate_uncertainty.py`: the saved models reproduce `metrics.json` exactly; it adds bootstrap CIs and per-band observed rates.
  - New `scripts/feature_experiment.py`: per-fold corrected t-test and a Stage 1 ablation. It corrects the earlier "within fold variation" claim for LR.
  - New API endpoints and UI sections for both reports.
  - Demo sign-in now enters the app with any valid email and non-empty password (nothing verified, sent or stored).
  - Fixed: NaN/Infinity in requests caused HTTP 500 (now 422).
  - Tests: 75 passed with Chromium; 56 passed and 19 browser tests skipped without it.
- **Done (2026-10-16):** T0.1–T5.2 and T6.1 implemented and executed; 29/29 automated tests passing; UI verified in headless Chromium (desktop + 390 px mobile, no console errors).
- **Re-verification (2026-10-16, session 2):** artifacts reproduce the reported held-out metrics from the official CSV (max diff < 1e-4); live API probabilities on 30 real test records equal direct model output exactly; SHAP additivity error ≤ 4.4e-16. Fixed a bug where `deployment.json` stored a 4-decimal-rounded threshold (changed one Stage 2 TP and the McNemar counts by one record); pipeline re-run, regression test added.
- **Deployment:** Docker + `render.yaml` ready. The only blocker is a hosting-platform login (Render / Hugging Face), which only the account owner can provide.
- **Team actions:** write the report, literature survey and slides in your own words (rubric 0 % AI content); update the PPT with the real results; prepare individual contribution records. See `docs/rubric_compliance_matrix.md` and `docs/evidence_notes.md`.
