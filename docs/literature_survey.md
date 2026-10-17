# DiaSense — Literature Notes and Research Gap (Rubric criterion 2)

> Annotated reference list for the team. **Every reference below was checked on 2026-10-17** against a publisher,
> PubMed/PMC, arXiv, DOI or an indexing record; the annotation states only what that record shows. Read each paper
> before citing it, and write the survey in your own words (criterion 12). Add papers only after you have checked them.
> Nothing here claims that DiaSense outperforms any published method: the datasets differ, so no such comparison is valid.

## Verified references

| ID | Reference | Identifier | What it contributes to this project |
|---|---|---|---|
| R1 | Lindström J, Tuomilehto J. The Diabetes Risk Score: a practical tool to predict type 2 diabetes risk. *Diabetes Care* 2003;26(3):725–731. | doi:10.2337/diacare.26.3.725 · PMID 12610029 | Non-invasive risk score (FINDRISC) from age, BMI, waist, antihypertensive drugs, history of high glucose, activity and diet, derived on Finnish cohorts. Precedent for Stage 1's "no blood test" idea. |
| R2 | American Diabetes Association Professional Practice Committee. 2. Diagnosis and Classification of Diabetes: Standards of Care in Diabetes—2024. *Diabetes Care* 2024;47(Suppl 1):S20–S42. | doi:10.2337/dc24-S002 · PMID 38078589 | Diagnostic thresholds (e.g. HbA1c ≥ 6.5 %, 2-h OGTT ≥ 200 mg/dL). Source of the ADA cut-offs used for the engineered Stage 2 flags and the weak "ADA rule" baseline. (A 2025 edition exists: doi:10.2337/dc25-S002.) |
| R3 | Smith JW, Everhart JE, Dickson WC, Knowler WC, Johannes RS. Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc Annu Symp Comput Appl Med Care* 1988:261–265. | PMC2245318 | Origin of the Pima Indians diabetes data (768 records) widely used in ML; early neural-network forecasting evaluated by sensitivity/specificity. |
| R4 | Kavakiotis I, et al. Machine Learning and Data Mining Methods in Diabetes Research. *Comput Struct Biotechnol J* 2017;15:104–116. | doi:10.1016/j.csbj.2016.12.005 · PMC5257026 | Systematic review: prediction and diagnosis is the most common ML application in diabetes research. Context for "many existing approaches". |
| R5 | Zou Q, Qu K, Luo Y, Yin D, Ju Y, Tang H. Predicting Diabetes Mellitus With Machine Learning Techniques. *Front Genet* 2018;9:515. | doi:10.3389/fgene.2018.00515 · PMC6232260 | Decision tree, random forest and neural network on hospital physical-examination data (14 attributes), five-fold CV. Typical "compare classifiers, report accuracy" design. |
| R6 | Dinh A, Miertschin S, Young A, Mohanty SD. A data-driven approach to predicting diabetes and cardiovascular disease with machine learning. *BMC Med Inform Decis Mak* 2019;19:211. | doi:10.1186/s12911-019-0918-5 · PMC6836338 | NHANES survey + laboratory data; logistic regression, SVM, random forest, gradient boosting and a weighted ensemble; tree-based feature importance. |
| R7 | Saito T, Rehmsmeier M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE* 2015;10(3):e0118432. | doi:10.1371/journal.pone.0118432 | Justifies PR-AUC as the selection metric at 8.8 % prevalence. |
| R8 | Lundberg SM, Lee S-I. A Unified Approach to Interpreting Model Predictions. NeurIPS (NIPS) 2017. | arXiv:1705.07874 | SHAP: additive per-feature attributions based on Shapley values. DiaSense computes these exactly (2ⁿ coalitions). |
| R9 | Wachter S, Mittelstadt B, Russell C. Counterfactual Explanations without Opening the Black Box: Automated Decisions and the GDPR. *Harv J Law Technol* 2018;31(2). | arXiv:1711.00399 | Counterfactual explanations ("what would need to change"). Conceptual basis for the What-if view, which is a manual counterfactual probe, not an optimised counterfactual search. |
| R10 | Kaufman S, Rosset S, Perlich C, Stitelman O. Leakage in data mining: Formulation, detection, and avoidance. *ACM TKDD* 2012;6(4):15. | doi:10.1145/2382577.2382579 | Defines leakage as target information not legitimately available at prediction time; learn–predict separation. |
| R11 | Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 2023;4(9):100804. | doi:10.1016/j.patter.2023.100804 | Leakage found in 17 fields / 294 papers; eight-type taxonomy and model info sheets. Frames the Stage 2 finding. |
| R12 | Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Med* 2019;17:230. | doi:10.1186/s12916-019-1466-7 | Why calibration (not only discrimination) must be reported. Supports Brier/ECE, reliability curves and the per-band observed rates. |
| R13 | Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning. ICML 2005:625–632. | doi:10.1145/1102351.1102430 | Calibration of different learners; Platt scaling and isotonic regression. Basis for the isotonic-calibration comparison. |
| R14 | Collins GS, Reitsma JB, Altman DG, Moons KGM. Transparent reporting of a multivariable prediction model for individual prognosis or diagnosis (TRIPOD). *BMJ* 2015;350:g7594. | doi:10.1136/bmj.g7594 | Reporting checklist for prediction models (TRIPOD+AI 2024 update: BMJ 2024;385:e078378). Useful structure for the report. |
| R15 | Dietterich TG. Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Comput* 1998;10(7):1895–1924. | doi:10.1162/089976698300017197 | Recommends McNemar's test when algorithms can be run once — used for the paired Stage 1 vs Stage 2 comparison. |
| R16 | Nadeau C, Bengio Y. Inference for the Generalization Error. *Mach Learn* 2003;52:239–281. | doi:10.1023/A:1024068626366 | Corrected resampled t-test for CV fold differences — used in `scripts/feature_experiment.py`. |

Dataset: Kaggle user `iammustafatz`, *Diabetes prediction dataset* (author name not verified here; cite as the Kaggle page shows it). https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset
(the Kaggle page does not document how records or labels were produced; SHA-256 of the file used is in `README.md`).

## Existing approaches (summary for the team to expand)
1. **Clinical / statistical risk scores** (R1): points-based, non-invasive, validated in specific cohorts, transparent but coarse.
2. **ML classifier comparisons on public tabular data** (R3–R6): many algorithms compared, often by accuracy and
   sometimes AUC; explanation, calibration and leakage checks are reported less consistently (verify per paper before stating this for any specific paper).
3. **Post-hoc explanation** (R8, R9): SHAP attributions and counterfactuals applied on top of a fitted model.
4. **Methodological guidance** (R7, R10–R16): imbalanced-data metrics, calibration, leakage, reporting and statistical comparison.

## Research gap addressed (stated without novelty claims)
DiaSense does **not** propose a new algorithm. Its contribution is an *integrated, reproducible and leakage-audited*
workflow on one public dataset:
- a non-invasive Stage 1 and an optional lab-value Stage 2 evaluated on the **same** held-out records;
- a two-sided label-leakage audit and leakage-controlled comparison (shared-range subset, data-derived rule,
  likelihood-ratio update) showing that Stage 2's apparent gain is an artefact of dataset construction;
- calibration, bootstrap CIs, McNemar and corrected CV tests rather than accuracy alone;
- exact SHAP explanations, what-if analysis and an interface that labels primary vs exploratory results.
The gap is therefore one of **evaluation practice and transparency**, demonstrated on this dataset; whether it holds
for other published work must be argued from papers the team has read, not assumed.
