# DiaSense — Leakage-controlled evaluation

Generated at 2026-10-17 11:59:44 from the models stage1|Gradient Boosting and stage2|Gradient Boosting (scripts/evaluate_leakage.py uses the saved models; no model is trained). Do not edit by hand.

Dataset SHA-256: `f233fc470e904201f35310d061cb46ca0a6bc7ca5c3e428b769fb4f87f69929b`

## 1. Single-label lab values

| Feature | Diabetic-only values | Non-diabetic-only values |
|---|---|---|
| HbA1c_level | 6.8, 7.0, 7.5, 8.2, 8.8, 9.0 | 3.5, 4.0, 4.5, 4.8, 5.0 |
| blood_glucose_level | 220, 240, 260, 280, 300 | 80, 85, 90, 100, 158 |

Value sets derived from the training split equal those from the full data: **True**.

| Data | Records | Positives | Diabetic-only region (records / positives) | Non-diabetic-only region (records / positives) | Shared range (records / positives) |
|---|---|---|---|---|---|
| Raw CSV | 100,000 | 8,500 | 5,687 / 5,687 | 58,536 / 0 | 35,777 / 2,813 |
| After deduplication | 96,146 | 8,482 | 5,671 / 5,671 | 56,087 / 0 | 34,388 / 2,811 |
| Train split | 76,916 | 6,786 | 4,521 / 4,521 | 45,037 / 0 | 27,358 / 2,265 |
| Test split | 19,230 | 1,696 | 1,150 / 1,150 | 11,050 / 0 | 7,030 / 546 |

On the test split, the value sets learned from the training split reconstruct the label in every single-label record: exceptions = **0**. The data-derived rule therefore reproduces the dataset's labelling scheme; it is not an independent clinical baseline.

## 2. Why the lab values cannot refine Stage 1 inside the shared range

- Within each class, lab values vs every Stage-1 feature and vs each other: 26 chi-square tests, 2 with p < 0.05 uncorrected, **0** after Bonferroni (α = 0.00192). The lab values carry no detectable information beyond the label.
- Likelihood ratios P(value | diabetic) / P(value | non-diabetic) of the shared values (training split):

```
{
  "HbA1c_level": {
    "5.7": 0.987,
    "5.8": 0.9353,
    "6.0": 0.9124,
    "6.1": 0.9326,
    "6.2": 0.9512,
    "6.5": 0.851,
    "6.6": 0.9595
  },
  "blood_glucose_level": {
    "126": 0.9944,
    "130": 1.0815,
    "140": 0.9438,
    "145": 1.002,
    "155": 0.9094,
    "159": 0.9982,
    "160": 1.0794,
    "200": 1.0377
  }
}
```
- Shared-range diabetes rate by lab value (raw data):

```
{
  "HbA1c_level": {
    "5.7": 0.0855,
    "5.8": 0.0764,
    "6.0": 0.0798,
    "6.1": 0.0801,
    "6.2": 0.078,
    "6.5": 0.071,
    "6.6": 0.0794
  },
  "blood_glucose_level": {
    "126": 0.0768,
    "130": 0.0807,
    "140": 0.0745,
    "145": 0.0838,
    "155": 0.072,
    "159": 0.0805,
    "160": 0.0849,
    "200": 0.0756
  }
}
```

## 3. Held-out test set: all records

| Method | n | positives | roc_auc | pr_auc | f1 | precision | recall | specificity | threshold | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 1 model (primary) | 19,230 | 1,696 | 0.8280 | 0.3197 | 0.3795 | 0.2864 | 0.5619 | 0.8646 | 0.1839 | 953 | 2,374 | 743 | 15,160 |
| Stage 2 model (exploratory) | 19,230 | 1,696 | 0.9775 | 0.8831 | 0.8122 | 0.9598 | 0.7040 | 0.9971 | 0.4216 | 1,194 | 50 | 502 | 17,484 |
| Data-derived rule (diabetic-only lab value present) | 19,230 | 1,696 | 0.8390 | 0.7065 | 0.8082 | 1.0000 | 0.6781 | 1.0000 | 0.5000 | 1,150 | 0 | 546 | 17,534 |
| Rule + Stage 1 hybrid | 19,230 | 1,696 | 0.9785 | 0.8859 | 0.7137 | 0.6168 | 0.8467 | 0.9491 | 0.1839 | 1,436 | 892 | 260 | 16,642 |
| ADA cut-off rule (HbA1c >= 6.5 or glucose >= 200) | 19,230 | 1,696 | 0.7787 | 0.2137 | 0.3763 | 0.2469 | 0.7907 | 0.7667 | 0.5000 | 1,341 | 4,091 | 355 | 13,443 |

Rules output 0/1, so their ROC-AUC / PR-AUC describe a single operating point. The rule and the hybrid are diagnostics of the labelling scheme and must not be read as clinical validity.

## 4. Held-out test set: shared-range records only

| Method | n | positives | roc_auc | pr_auc | f1 | precision | recall | specificity | threshold | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stage 1 model (primary) | 7,030 | 546 | 0.8196 | 0.2812 | 0.3318 | 0.2428 | 0.5238 | 0.8624 | 0.1839 | 286 | 892 | 260 | 5,592 |
| Stage 2 model (exploratory) | 7,030 | 546 | 0.8136 | 0.2676 | 0.1375 | 0.4681 | 0.0806 | 0.9923 | 0.4216 | 44 | 50 | 502 | 6,434 |
| Stage 1 x lab likelihood ratios (Bayes update) | 7,030 | 546 | 0.8190 | 0.2792 | 0.3298 | 0.2507 | 0.4817 | 0.8788 | 0.1839 | 263 | 786 | 283 | 5,698 |

Stage 2 minus Stage 1 on shared-range records, paired bootstrap (1000 resamples) 95% CI: ΔROC-AUC [-0.0093, -0.0025], ΔPR-AUC [-0.0266, -0.0015].

## 5. Held-out test set: single-label regions

```
{
  "diabetic_only": {
    "records": 1150,
    "positives": 1150,
    "stage1_flagged": 667,
    "stage2_flagged": 1150,
    "stage1_accuracy": 0.58,
    "stage2_accuracy": 1.0
  },
  "non_diabetic_only": {
    "records": 11050,
    "positives": 0,
    "stage1_flagged": 1482,
    "stage2_flagged": 0,
    "stage1_accuracy": 0.8659,
    "stage2_accuracy": 1.0
  }
}
```

## 6. Stage 1 robustness (held-out test set)

| Subset | Records | Positives | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| stage1_inputs_also_in_train | 5,557 | 335 | 0.8026 | 0.1886 |
| stage1_inputs_not_in_train | 13,673 | 1,361 | 0.8302 | 0.3454 |
| bmi_27.32_imputed | 4,314 | 299 | 0.7891 | 0.1986 |
| bmi_recorded | 14,916 | 1,397 | 0.8349 | 0.3405 |

BMI 27.32 appears in 25,495 raw records (25.5%); diabetes rate 0.0601 there vs 0.0935 elsewhere.

## 7. Stage 2 response to individual lab values (example patient, other inputs fixed)

| Feature | Value | In training data | Stage 2 probability |
|---|---|---|---|
| HbA1c_level | 5.0 | yes | 0.0000 |
| HbA1c_level | 5.3 | **no** | 0.0000 |
| HbA1c_level | 5.6 | **no** | 0.0864 |
| HbA1c_level | 5.7 | yes | 0.0864 |
| HbA1c_level | 6.0 | yes | 0.0895 |
| HbA1c_level | 6.3 | **no** | 0.0895 |
| HbA1c_level | 6.5 | yes | 0.0895 |
| HbA1c_level | 6.6 | yes | 0.0895 |
| HbA1c_level | 6.7 | **no** | 0.9997 |
| HbA1c_level | 6.8 | yes | 0.9997 |
| blood_glucose_level | 100 | yes | 0.0000 |
| blood_glucose_level | 126 | yes | 0.0973 |
| blood_glucose_level | 145 | yes | 0.0895 |
| blood_glucose_level | 150 | **no** | 0.0809 |
| blood_glucose_level | 155 | yes | 0.0809 |
| blood_glucose_level | 157 | **no** | 0.0108 |
| blood_glucose_level | 158 | yes | 0.0108 |
| blood_glucose_level | 159 | yes | 0.0872 |
| blood_glucose_level | 160 | yes | 0.0911 |
| blood_glucose_level | 180 | **no** | 0.0911 |
| blood_glucose_level | 200 | yes | 0.0911 |
| blood_glucose_level | 210 | **no** | 0.0911 |
| blood_glucose_level | 220 | yes | 0.9996 |
