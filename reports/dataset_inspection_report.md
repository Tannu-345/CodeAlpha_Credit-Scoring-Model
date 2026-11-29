# Dataset Inspection Report: UCI Statlog German Credit Data

**Date of Inspection:** November 26, 2026  
**Primary Specification Reference:** Credit Scoring ML Project Brief for Antigravity (Sections 3, 4, 11)  
**Workspace Location:** `C:\Users\snowd\creditScoring`  
**Raw Files Path:** `data/raw/`  

---

## 1. Dataset Provenance & Acquired Files

The official dataset was retrieved from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) and extracted into `data/raw/`:

| File Name | Size (Bytes) | Role / Purpose |
| :--- | :--- | :--- |
| `statlog_german_credit_data.zip` | 29,607 | Original compressed archive downloaded from official UCI repository URL |
| `german.data` | 79,793 | Primary raw dataset with 1,000 records containing 20 categorical/numerical attributes and target |
| `german.doc` | 4,639 | Official dataset documentation, attribute definitions, and cost matrix by Prof. Dr. Hans Hofmann |
| `german.data-numeric` | 89,888 | Secondary numeric-encoded variant created by Strathclyde University (preserved unmodified) |
| `Index` | 134 | Metadata descriptor from repository maintainers |

---

## 2. Dataset Structure & Schema Verification

Using the project virtual environment (`.venv\Scripts\python.exe` with Pandas 3.1.1 and NumPy 2.5.5):

- **Number of Observations (Rows):** 1,000
- **Total Columns:** 21 (20 predictor attributes + 1 target label)
- **Missing Values:** **0** across all 21 columns (complete dataset)
- **Categorical Features:** 13 columns (coded with alphanumeric symbols `A11` through `A202`)
- **Numerical Features:** 7 columns (integer metrics: duration, credit amount, installment rate, residence, age, existing credits, people liable)

### Numerical Attributes Distribution Summary

| Feature Name | Min | Median (50%) | Mean | Max | Std Dev |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `duration_months` | 4.0 | 18.0 | 20.90 | 72.0 | 12.06 |
| `credit_amount` | 250.0 | 2,319.5 | 3,271.26 | 18,424.0 | 2,822.74 |
| `installment_rate` | 1.0 | 3.0 | 2.97 | 4.0 | 1.12 |
| `residence_since` | 1.0 | 3.0 | 2.85 | 4.0 | 1.10 |
| `age_years` | 19.0 | 33.0 | 35.55 | 75.0 | 11.38 |
| `existing_credits` | 1.0 | 1.0 | 1.41 | 4.0 | 0.58 |
| `people_liable` | 1.0 | 1.0 | 1.16 | 2.0 | 0.36 |

---

## 3. Target Variable & Class Balance Analysis

- **Target Column Name:** `credit_risk`
- **Class Breakdown:**
  - `1` (Good Credit Risk): **700 instances (70.0%)**
  - `2` (Bad Credit Risk): **300 instances (30.0%)**
- **Imbalance Ratio:** `7:3` (~2.33 to 1).
- **Evaluation Implications:**
  - Standard accuracy is deceptive; a naive model predicting all applicants as "Good" would score 70% accuracy while missing 100% of defaults.
  - Per `german.doc`, the commercial cost of misclassifying a Bad applicant as Good is **5x** more severe than misclassifying a Good applicant as Bad.
  - Metrics required for Phase 6 evaluation must focus on Precision, Recall, F1-Score, and ROC-AUC for the high-risk class.

---

## 4. Key Limitations & Academic Prototype Notice

1. **Demonstration Only:** Historical dataset compiled in 1994 in Germany (Deutsche Mark). It must not be used for modern real-world lending decisions.
2. **Small Scale:** 1,000 cases is educational, not production-grade.
3. **Protected Attributes:** Includes gender/personal status (`personal_status_sex`), age (`age_years`), and nationality (`foreign_worker`). Modern lending regulations (ECOA, FCRA, EU AI Act, GDPR) restrict or prohibit direct decisioning on such attributes.

---

## 5. Verification Checklist

- [x] Official dataset downloaded directly from UCI repository.
- [x] Raw data files preserved intact in `data/raw/` without modification.
- [x] Schema, missing values, data types, and class balance verified via Python script.
- [x] Official `german.doc` attribute descriptions mapped to `data/data_dictionary.md`.
- [x] No EDA, preprocessing, or training executed in Phase 2.
