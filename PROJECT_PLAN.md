# DiaSense: Lead Architect Project Plan & Rubric Alignment

**Project Title:** DiaSense: A Personalized Multi-Level Diabetes Risk Assessment and Explainable Prediction Framework  
**Academic Institution:** SRM Institute of Science and Technology, Tiruchirappalli  
**Course Context:** Artificial Neural Networks / Machine Learning Project  
**Review Target:** Review III — Final Review & Viva (22 October 2026)  
**Roles & Governance:**
- **Lead ML Architect & Quality Gatekeeper:** Gemini 3.8 Flash (Antigravity)
- **Implementation Agent:** Claude Code (CLI)
- **Student Researchers & Presenters:** Kishor R (RA2411026050173), Ramsundar S (RA2411026050178), Kanishkar S (RA2411026050169)
- **Faculty Coordinator:** Dr. N.G. Bhuvaneshwari Amma

---

## 1. Executive Summary & Clinical/System Scope

DiaSense addresses a fundamental limitation in conventional diabetes machine learning classifiers: most existing systems output a simple binary label ($0$ or $1$) from an arbitrary bundle of laboratory and non-laboratory measurements. This creates two clinical barriers:
1. **Accessibility Barrier:** Individuals without immediate access to blood laboratory tests cannot obtain an initial health risk appraisal.
2. **Opacity Barrier:** A binary score does not show risk trajectory, biomarker impact, confidence/uncertainty, or actionable lifestyle levers.

**The DiaSense Solution:** A progressive two-stage risk assessment framework:
- **Stage 1 (Non-Invasive Community Screening):** Uses demographic, anthropometric, and lifestyle features (Age, Gender, BMI, Hypertension, Heart Disease, Smoking History) to compute an initial risk probability.
- **Stage 2 (Lab-value model, exploratory — originally planned as "Clinical Diagnostic Refinement"; see §10 for why it is exploratory):** Incorporates clinical glycemic laboratory measurements ($\text{HbA1c}$ level and random/fasting blood glucose level) on the **exact same held-out patient records** to refine risk estimation.
- **Explainability & Actionability:** Generates local SHAP feature attributions, calibration curves (Brier score), uncertainty intervals, and a dynamic "What-If" sensitivity engine allowing individuals to simulate risk changes from targeted lifestyle interventions.

> [!IMPORTANT]
> **Educational & Research Boundary:** DiaSense is designed as an educational and research framework for risk stratification and sensitivity analysis. It is explicitly not a certified medical diagnostic device and does not dispense medical advice.

---

## 2. Evaluation Rubric Mapping (13 Criteria / 100 Marks)

| S.No | Rubric Component | Marks | Review Target | DiaSense Technical Implementation & Deliverable |
| :--- | :--- | :---: | :---: | :--- |
| **1** | **Problem Definition & Objectives** | 5 | Review I (8/10) | Formal problem formulation: progressive 2-stage stratification vs binary black-box labels. Explicit mathematical statement of Stage 1 vs Stage 2 probabilities. |
| **2** | **Literature Survey & Research Gap** | 8 | Review I (8/10) | Comparative review of standard Pima/NHANES/Kaggle diabetes studies; identification of gaps: lack of sequential assessment, absence of probability calibration, opaque decision boundaries. |
| **3** | **Dataset & Data Understanding** | 8 | Review I (8/10) | Kaggle `iammustafatz/diabetes-prediction-dataset` (100k records, 9 columns). Feature profiling, provenance analysis, schema definition, class imbalance quantification, target leakage audit. |
| **4** | **Data Preprocessing** | 5 | Review I (8/10) | Leakage-free preprocessing pipelines: train/test split prior to transformer fitting; missing/unknown handling (`smoking_history` 'No Info'); duplicate policy; categorical encoding; robust numerical scaling. |
| **5** | **Exploratory Data Analysis (EDA)** | 7 | Review I (8/10) | Automated & notebook-based visual distributions: class imbalance, age/BMI density plots, glucose/HbA1c risk thresholds, correlation heatmaps, clinical boundary visualizations. |
| **6** | **Feature Engineering & Selection** | 7 | Review I (8/10) | Clinically justified feature engineering: BMI categories (WHO criteria), Age $\times$ BMI interaction, Hypertension $\times$ Heart Disease co-morbidity index, glycemic risk flags. Experimental validation of engineered vs raw features. |
| **7** | **Implementation** | 10 | Review II (15/10) | Clean modular implementation of 5 distinct model families: Logistic Regression (LR), Decision Tree (DT), Random Forest (RF), Gradient Boosting (HistGradientBoosting / LightGBM), and Artificial Neural Network (MLP / PyTorch). Stratified $K$-fold cross-validation & hyperparameter optimization. |
| **8** | **Novelty / Proposed Framework** | 10 | Review II (15/10) | Two-stage sequential risk framework evaluated on identical held-out test splits; probability calibration (Platt scaling / Isotonic regression); uncertainty estimation; ensemble integration; what-if simulation engine. |
| **9** | **Model Evaluation & Analysis** | 8 | Review II (15/10) | Comprehensive metrics: Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, ROC-AUC, PR-AUC, Confusion Matrices, Brier Score, and paired statistical comparison (McNemar test) between Stage 1 and Stage 2. |
| **10** | **Explainability & Interpretation** | 8 | Review II (15/10) | SHAP (SHapley Additive exPlanations) for both global feature importance and local instance-level force/waterfall plots. Clinical interpretation of risk drivers across Stage 1 and Stage 2. |
| **11** | **Application / User Interface** | 4 | Review II (15/10) | Fully responsive web interface: dual-stage input forms, live risk probability gauges, Stage 1 vs Stage 2 comparison panel, dynamic what-if parameter sliders, and interactive SHAP visualization cards. |
| **12** | **Documentation & Presentation** | 15 | Review III (22/10) | Complete project report adhering to academic formatting, architecture schematics, reproducible experiment logs, and verified slide deck. **Strict compliance: 0% AI content in submitted documentation, plagiarism < 10%.** |
| **13** | **Viva & Individual Contribution** | 5 | Review III (22/10) | Conceptual mastery, model architecture justification, hyperparameter trade-offs, troubleshooting narratives, and distinct contribution records for Kishor R, Ramsundar S, and Kanishkar S. |

---

## 3. Dataset Audit, Provenance & Target Leakage Analysis

### 3.1 Dataset Identity & Provenance
- **Dataset:** Diabetes Prediction Dataset (`iammustafatz/diabetes-prediction-dataset`)
- **Size:** 100,000 patient records; 9 attributes (8 predictors + 1 binary target).
- **Provenance:** Curated public electronic health record dataset representing adult outpatient encounters.
- **Target Variable:** `diabetes` $\in \{0, 1\}$ (Class imbalance: $\approx 91.5\%$ negative, $\approx 8.5\%$ positive).

### 3.2 Schema & Feature Partitioning

| Feature Name | Data Type | Stage Assignment | Semantic Meaning & Range | Quality / Preprocessing Considerations |
| :--- | :--- | :---: | :--- | :--- |
| `gender` | Categorical | **Stage 1** | Female, Male, Other ($\approx 18$ records) | One-hot or binary encoding; handle rare 'Other' category gracefully. |
| `age` | Numeric | **Stage 1** | $0.08$ to $80.0$ years | Pediatric fractional ages exist; evaluate adult cohort filtration vs continuous scaling. |
| `hypertension` | Binary | **Stage 1** | $0$ (No), $1$ (Yes) | Co-morbidity indicator; verify data cleanliness. |
| `heart_disease` | Binary | **Stage 1** | $0$ (No), $1$ (Yes) | Vascular health flag. |
| `smoking_history` | Categorical | **Stage 1** | `never`, `current`, `former`, `ever`, `not current`, `No Info` | $\approx 35.8\%$ records are `No Info`. Must be modeled as an explicit missingness state or imputed without data snooping. |
| `bmi` | Numeric | **Stage 1** | $10.01$ to $95.69$ $\text{kg/m}^2$ | Extreme values ($>60$) require outlier analysis (Winsorization vs robust scaling). |
| `HbA1c_level` | Numeric | **Stage 2** | $3.5$ to $9.0\%$ | Key glycated hemoglobin marker; diagnostic cutoff $\ge 6.5\%$. |
| `blood_glucose_level` | Numeric | **Stage 2** | $80$ to $300$ $\text{mg/dL}$ | Serum glucose; diagnostic cutoff $\ge 200$ (random) / $126$ (fasting). |
| `diabetes` | Binary | **Target** | $0$ (Non-diabetic), $1$ (Diabetic) | Ground truth diagnostic label. Severe class imbalance ($1:10.7$). |

### 3.3 Target Leakage & Scientific Integrity Safeguards
1. **Clinical Diagnostic Leakage:** In clinical medicine (ADA standards), $\text{HbA1c} \ge 6.5\%$ or fasting glucose $\ge 126$ are definitionally diagnostic of diabetes. If a model has unrestricted access to both without separation, Stage 2 can achieve trivial accuracy ($>97\%$) while failing to learn non-invasive lifestyle determinants.
   - *Safeguard:* DiaSense isolates Stage 1 entirely from lab biomarkers. We measure and report both Stage 1 performance (pure lifestyle/demographic screening) and Stage 2 refinement (incremental clinical gain), demonstrating where laboratory tests add discriminative power.
2. **Preprocessing Snooping / Information Leakage:** Fitting scalers, encoders, or imputers across the entire 100k dataset prior to splitting leaks test distribution parameters into training folds.
   - *Safeguard:* Strict `scikit-learn` `Pipeline` architectures where all transformations are fit strictly on training folds inside cross-validation. A frozen $20\%$ held-out test split ($N=20,000$, stratified by target) is set aside before any modeling and evaluated only during final benchmarking.

---

## 4. Current State Audit: Existing vs Missing vs Proposed

| Category | Status | Details & Observations |
| :--- | :---: | :--- |
| **Repository Structure** | Missing | Workspace `/home/kanishkar/DIASENSE` is uninitialized; no git repo, no directories. |
| **Version Control** | Missing | Git not initialized; needs `git init`, `.gitignore`, and initial commit. |
| **Python Environment** | Missing | System Python 3.14.4 active; no virtual environment (`.venv`) or locked dependencies. |
| **Raw Dataset File** | Missing | `diabetes_prediction_dataset.csv` not yet downloaded into repository. |
| **Slide Deck** | Present | `Diasense_final_restyled.pptx` available in workspace; contains 12 structured slides. |
| **Evaluation Rubric** | Present | Fully digitized from `ev rubrics(2).pdf`; 13 criteria clearly outlined. |
| **Data Pipelines** | Proposed | Reusable scikit-learn transformers, stratified splitter, feature generators. |
| **Models (LR, DT, RF, GB, ANN)** | Proposed | Multi-model training harness with cross-validation and hyperparameter tuning. |
| **Novelty Framework** | Proposed | Paired Stage 1 vs Stage 2 comparison on identical test set + calibration + Brier score. |
| **Explainability (SHAP)** | Proposed | TreeExplainer & LinearExplainer pipelines with localized waterfall & summary plots. |
| **What-If Engine** | Proposed | Counterfactual sensitivity evaluator for non-invasive input alterations. |
| **Interactive Web UI** | Proposed | Modern, responsive dashboard (FastAPI backend + Glassmorphic frontend). |
| **Academic Documentation** | In Progress | `PROJECT_PLAN.md` and `PROGRESS.md` created; formal report drafts pending student authorship. |

---

## 5. Recommended Architecture & Technology Stack

```
DiaSense Architecture
─────────────────────────────────────────────────────────────────────────────
[Raw CSV Dataset] ──► [Stratified Split (80% Train / 20% Held-Out Test)]
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
      [Stage 1 Pipeline]          [Stage 2 Pipeline]
   (Age, Gender, BMI, History)  (Stage 1 + HbA1c + Glucose)
              │                           │
              ├─ OneHotEncoder            ├─ Stage 1 Transforms
              ├─ RobustScaler             ├─ Glycemic Scalers
              └─ Feature Engineering      └─ Glycemic Interaction
              │                           │
              ▼                           ▼
      [5 Candidate Models]        [5 Candidate Models]
      (LR, DT, RF, GB, ANN)       (LR, DT, RF, GB, ANN)
              │                           │
              └─────────────┬─────────────┘
                            ▼
              [Calibration & Evaluation Gate]
              - Platt Scaling / Isotonic
              - Brier Score & Expected Calibration Error (ECE)
              - PR-AUC, ROC-AUC, Sensitivity, Specificity
              - McNemar Statistical Comparison Test
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
      [SHAP Explainability]      [What-If Sensitivity Engine]
      - Local Waterfall Plots     - Counterfactual Simulation
      - Global Impact Ranking     - Delta Risk Calculation
              │                           │
              └─────────────┬─────────────┘
                            ▼
              [FastAPI REST API Service]
                            ▼
      [Modern Web Dashboard (Responsive / Vanilla JS & CSS)]
      - Stage 1 Screening Form ──► Stage 2 Clinical Refinement
      - Risk Gauges & Comparison Cards
      - Interactive What-If Sliders & SHAP Explanations
```

### Technology Stack Choices
- **Language & Runtime:** Python 3 (isolated `.venv`), Node.js v24 (build/tooling).
- **Core ML Framework:** `scikit-learn` (Pipelines, LR, DT, RF, HistGradientBoosting, MLPClassifier, Metrics, Calibration).
- **Gradient Boosting Library:** `lightgbm` or `scikit-learn` `HistGradientBoostingClassifier` (leakage-safe, fast native missing value handling).
- **Explainability:** `shap` (SHapley Additive exPlanations).
- **Probability Calibration:** `sklearn.calibration.CalibratedClassifierCV` (Brier score & calibration curves).
- **API Backend:** `FastAPI` + `uvicorn` (high performance, asynchronous, automatic OpenAPI documentation).
- **Frontend Dashboard:** Modern semantic HTML5 + Vanilla CSS (Glassmorphic dark/light design system, SVG animated risk gauge, zero clunky bundle dependencies).

---

## 6. Project Directory Structure

```
DIASENSE/
├── .gitignore
├── README.md
├── PROJECT_PLAN.md
├── PROGRESS.md
├── requirements.txt
├── Diasense_final_restyled.pptx
├── data/
│   ├── raw/
│   │   └── diabetes_prediction_dataset.csv
│   └── processed/
│       ├── train.parquet
│       └── test_heldout.parquet
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── splitter.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── preprocessor.py
│   │   └── engineering.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── calibrate.py
│   │   └── registry.py
│   ├── explainability/
│   │   ├── __init__.py
│   │   ├── explainer.py
│   │   └── what_if.py
│   └── api/
│       ├── __init__.py
│       ├── app.py
│       └── schemas.py
├── web/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_feature_engineering_experiments.ipynb
│   └── 03_stage_comparison_and_shap.ipynb
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_models.py
│   ├── test_calibration.py
│   └── test_api.py
└── docs/
    ├── literature_review.md
    ├── rubric_compliance_matrix.md
    └── viva_preparation_guide.md
```

---

## 7. Implementation Roadmap & Review III Deadlines

```mermaid
gantt
    title DiaSense Milestone Schedule (Leading to Review III: 22 Oct 2026)
    dateFormat  YYYY-MM-DD
    section Phase 0: Setup & Foundation
    Git init, .venv, data fetch, audit: 2026-10-16, 1d
    section Phase 1: Pipelines & EDA
    Leakage-safe preprocessors, EDA notebook, features: 2026-10-17, 1d
    section Phase 2: Models & Tuning
    Train LR, DT, RF, GB, ANN with CV & tuning: 2026-10-18, 1d
    section Phase 3: Novelty & Comparison
    Stage 1 vs Stage 2 held-out eval, calibration & Brier: 2026-10-19, 1d
    section Phase 4: XAI & What-If
    SHAP explainer, waterfall charts, what-if engine: 2026-10-19, 1d
    section Phase 5: Web Application
    FastAPI service + responsive web UI & risk gauges: 2026-10-20, 1d
    section Phase 6: Review III Polish
    Report documentation, 0% AI check, viva defense prep: 2026-10-21, 2d
```

### Milestone Deliverables:
- **Phase 0 (16 Oct):** Verified repository, locked dependencies, acquired dataset, data schema tests.
- **Phase 1 (17 Oct):** Leakage-free split, preprocessing pipeline, EDA notebook with high-res figures.
- **Phase 2 (18 Oct):** Models trained and cross-validated across both stages.
- **Phase 3 (19 Oct):** Fair Stage 1 vs Stage 2 comparison table on held-out records, Brier scores, calibration curves.
- **Phase 4 (19-20 Oct):** Local & global SHAP explainers + counterfactual simulation logic.
- **Phase 5 (20-21 Oct):** Interactive web dashboard running locally with live prediction & what-if simulator.
- **Phase 6 (21-22 Oct):** Authentic academic documentation, slide deck refinement, viva Q&A drill.

---

## 8. Academic Integrity & AI-Content Policy Protocol

> [!CAUTION]
> **Rubric Criterion 12 Non-Negotiable Requirement:**
> - Report quality, architecture, methodology, results, references, presentation.
> - **"0% AI content and plagiarism must be <10%"**

To strictly comply with this requirement:
1. **AI Role Boundary:** Gemini and Claude Code operate strictly as ML architects, software engineers, and code validators. All generated source code, automated scripts, and test suites are software engineering deliverables.
2. **Student Authorship Boundary:** The final project report, research paper, literature review synthesis, and presentation defense text must be authored directly by the student team (Kishor R, Ramsundar S, Kanishkar S).
3. **No Fabricated References or Metrics:** All experimental results, confusion matrices, ROC-AUC numbers, and Brier scores must originate from executing the actual training pipeline on the verified dataset. Zero phantom citations or hallucinated benchmark tables.

---

## 9. Claude Code Task Delegation & Review Gate Protocol

### Principles for Claude Code Collaboration:
1. **Micro-Tasks Only:** Claude Code will be assigned atomic, testable tasks with defined inputs, outputs, and acceptance criteria.
2. **No Monolithic Edits:** Never combine data engineering, model training, and API creation into a single step.
3. **Automated Verification:** Every task must pass unit/integration tests before Gemini sign-off.
4. **Architect Review Gate:** After each task completion, Gemini reviews:
   - Data leakage risks (fit/transform violations).
   - Code style, modularity, and error handling.
   - Test execution logs.
   - Up-to-date entries in `PROGRESS.md`.

---

## 10. Implementation Status Addendum (2026-10-16, Claude Code)

The plan above was implemented. Where the build differs from the proposal:

| Planned | Built | Reason |
| :--- | :--- | :--- |
| `src/` package tree | Flat `diasense/` package (`config, data, features, evaluation, explain, inference, eda, api`) + `scripts/train.py` | Simpler imports and deployment. Same responsibilities |
| Jupyter notebooks | Script-generated EDA figures (`reports/figures/`) + `reports/eda_summary.json` | Reproducible in one command. Notebooks can be added by the team |
| ANN in PyTorch | scikit-learn `MLPClassifier` | No extra heavy dependency. Fits the 5-family comparison |
| Gradient Boosting (LightGBM) | scikit-learn `HistGradientBoostingClassifier` | Fast, no extra dependency |
| SHAP TreeExplainer | Exact interventional Shapley values over the raw inputs (2ⁿ coalitions), verified against `shap.ExactExplainer` | Works for every model family and explains the user-facing inputs directly |
| Uncertainty intervals, ensemble integration | Test-metric bootstrap CIs and per-risk-band observed rates (`scripts/evaluate_uncertainty.py`, 2026-10-17); tree ensembles (RF, gradient boosting). No per-patient interval, no stacking/voting ensemble | Both missing pieces would need new training. Flagged as Partial in the rubric matrix |

New finding not anticipated in §3.3: each HbA1c / glucose value occurs either with both labels or with only one. HbA1c ≥ 6.8 / glucose ≥ 220 appear only on diabetic records; HbA1c ≤ 5.0 / glucose 80, 85, 90, 100, 158 only on non-diabetic records. Within each class the lab values are independent of the Stage 1 inputs. Stage 2 is therefore exploratory and Stage 1 is the primary result; no Stage 2 model can improve on Stage 1 for records in the shared range with this dataset. See `reports/leakage_evaluation.md` (generated from the saved models by `scripts/evaluate_leakage.py`).
