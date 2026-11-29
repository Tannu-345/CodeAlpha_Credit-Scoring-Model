# Exploratory Data Analysis (EDA) Report

**Date:** November 26, 2026  
**Primary Specification Reference:** Credit Scoring ML Project Brief for Antigravity (Section 5.2, Section 7, Section 11)  
**Notebook Reference:** [`notebooks/01_eda_and_experiments.ipynb`](file:///C:/Users/snowd/creditScoring/notebooks/01_eda_and_experiments.ipynb)  
**Figures Location:** [`reports/figures/`](file:///C:/Users/snowd/creditScoring/reports/figures)  

---

## 1. Overview and Analysis Approach

This report documents the Exploratory Data Analysis conducted on the **UCI Statlog German Credit Dataset** (1,000 instances, 20 predictors, 1 binary target).

### Methodological Safeguards Followed:
1. **Strict Type Separation:** Categorical codes (`A11` to `A202`) were treated strictly as discrete categorical categories, **never as numerical scales**. No misleading Pearson correlations were computed on categorical variables.
2. **Leakage-Free Inspection:** No data transformations or scalers were fit on the full dataset. All analyses reflect empirical baseline distributions.
3. **No Causality Claims:** All observed relationships are reported as empirical associations in historical data, not causal drivers.

---

## 2. Key Findings by Analytical Section

### 2.1 Target Distribution & Class Imbalance
- **Figure:** `reports/figures/01_target_distribution.png`
- **Class Counts:**
  - `Good Risk (1)`: 700 applicants (**70.0%**)
  - `Bad Risk (2)`: 300 applicants (**30.0%**)
- **Imbalance Ratio:** `7:3` (~2.33 to 1).
- **Core Observation:** A baseline model predicting "Good" for every single applicant achieves **70% accuracy** while capturing **0% recall for the Bad-risk class** (0 of 300 Bad-risk loans identified).
- **Asymmetric Cost Matrix Note:** The official dataset documentation specifies that misclassifying a bad credit risk as good has a penalty weight of **5** (False Negative), whereas misclassifying a good credit risk as bad has a weight of **1** (False Positive). Note that setting `class_weight='balanced'` in estimators adjusts inverse class frequencies (~7:3 ratio) and is **not equivalent** to the official 5:1 asymmetric misclassification cost matrix. In downstream evaluation, the total financial/operational penalty must eventually be calculated explicitly as:
  $$\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$$
  Therefore, evaluation must focus on **Precision, Recall, F1-Score, ROC-AUC, and Explicit Cost for the high-risk class (Bad)**.

---

### 2.2 Numerical Attributes & Distribution Characteristics
- **Figure:** `reports/figures/02_numerical_distributions.png`
- **Continuous Metrics Analyzed:**
  - `duration_months`: Heavily right-skewed (median: 18 months, mean: 20.9 months, max: 72 months). Common values cluster around annual intervals (12, 18, 24, 36, 48 months).
  - `credit_amount`: Highly right-skewed (median: 2,319.5 DM, mean: 3,271.3 DM, max: 18,424 DM, skewness: ~1.95).
  - `age_years`: Right-skewed (median: 33 years, mean: 35.5 years, range: 19 to 75 years).
  - `installment_rate`: Discrete ordinal values (1, 2, 3, 4% of disposable income), with 4% being the most frequent.

---

### 2.3 Numerical Bivariate Comparison by Risk Group
- **Figure:** `reports/figures/03_numerical_by_risk_boxplot.png`
- **Summary Metrics:**

| Feature | Good Risk (1) Mean | Bad Risk (2) Mean | Good Risk (1) Median | Bad Risk (2) Median |
| :--- | :--- | :--- | :--- | :--- |
| `duration_months` | 19.20 months | **24.86 months** | 18.0 months | **24.0 months** |
| `credit_amount` | 2,985.46 DM | **3,938.13 DM** | 2,244.0 DM | **2,574.5 DM** |
| `age_years` | 36.22 years | **33.96 years** | 34.0 years | **31.0 years** |
| `installment_rate` | 2.92 | **3.10** | 3.0 | **3.0** |

- **Observation:** Bad credit risks are systematically associated with **longer loan durations** (median 24 months vs. 18 months) and **higher credit amounts**. Younger applicants (median age 31) exhibit a slightly higher empirical risk proportion than older applicants (median age 34).

---

### 2.4 Correlation Analysis Among Genuine Numerical Features
- **Figure:** `reports/figures/04_numerical_correlation_matrix.png`
- **Correlation Findings:**
  - Strongest positive correlation: `duration_months` and `credit_amount` ($r \approx +0.62$). Larger loan amounts require longer repayment periods.
  - Mild negative correlation: `age_years` and `duration_months` ($r \approx -0.04$), `age_years` and `residence_since` ($r \approx +0.27$, older applicants tend to stay longer at their residence).
  - No severe multicollinearity was found among numerical predictors ($r < 0.70$).

---

### 2.5 Categorical Features & Observed Bad-Risk Proportions
- **Figure:** `reports/figures/05_categorical_default_rates.png`
- **Observed Bad-Risk Proportions Across Core Categories:**

| Category Feature | Specific Code / Definition | Proportion of Total | Observed Bad-Risk Proportion (%) |
| :--- | :--- | :--- | :--- |
| **Checking Status** | `A11` (`< 0 DM` / negative balance) | 27.4% | **49.3%** |
| | `A12` (`0 <= ... < 200 DM`) | 26.9% | **39.0%** |
| | `A13` (`>= 200 DM` / salary assignment) | 6.3% | **22.2%** |
| | `A14` (No checking account) | 39.4% | **11.7%** |
| **Credit History** | `A30` (No credits / all paid duly) | 4.0% | **62.5%** (sparse sample) |
| | `A31` (All credits at this bank paid duly) | 4.9% | **57.1%** |
| | `A32` (Existing credits paid duly till now) | 53.0% | **31.9%** |
| | `A33` (Past payment delays) | 8.8% | **31.8%** |
| | `A34` (Critical account / other credits) | 29.3% | **17.1%** |
| **Savings Balance** | `A61` (`< 100 DM`) | 60.3% | **36.0%** |
| | `A62` (`100 <= ... < 500 DM`) | 10.3% | **33.0%** |
| | `A63` (`500 <= ... < 1000 DM`) | 6.3% | **17.5%** |
| | `A64` (`>= 1000 DM`) | 4.8% | **12.5%** |
| | `A65` (Unknown / no savings account) | 18.3% | **17.5%** |
| **Employment** | `A71` (Unemployed) | 6.2% | **37.1%** |
| | `A72` (`< 1 year`) | 17.2% | **40.7%** |
| | `A73` (`1 <= ... < 4 years`) | 33.9% | **30.7%** |
| | `A74` (`4 <= ... < 7 years`) | 17.4% | **22.4%** |
| | `A75` (`>= 7 years`) | 25.3% | **25.3%** |

- **Observations:**
  - Checking account status is a potent predictor: applicants with negative checking balance (`A11`) show an observed Bad-risk proportion of nearly **49.3%**, compared to **11.7%** for those with no checking account (`A14`).
  - Higher savings buffers ($\ge 1,000$ DM) correspond to lower observed Bad-risk rates (~12.5%).
  - Longer employment tenure ($\ge 4$ years) is associated with lower Bad-risk proportions compared to short tenure (< 1 year).

---

## 3. Responsible Use and Limitations

1. **Statistical Associations Only:** Observed differences are empirical patterns in historical data from 1994, not causal determinants of individual financial character.
2. **Sensitive Attributes:** Attributes such as `personal_status_sex` (Attribute 9), `age_years` (Attribute 13), and `foreign_worker` (Attribute 20) involve sensitive personal characteristics. The use of such attributes in credit decisioning raises significant fairness, privacy, and jurisdiction-dependent legal and regulatory considerations (e.g., under consumer protection and anti-discrimination frameworks). In educational modeling, these attributes must be evaluated critically, and in real-world lending, their inclusion is subject to strict statutory boundaries.
3. **Academic Demonstration Only:** The dataset consists of 1,000 historical records from a single European economy and is suitable only for educational benchmarking.

---

## 4. Deliverables Checklist

- [x] Verified data loading via `src/data_loader.py`.
- [x] Generated `notebooks/01_eda_and_experiments.ipynb` and verified clean end-to-end execution.
- [x] Generated 5 publication-ready visualizations in `reports/figures/`.
- [x] Documented formal EDA report in `reports/eda_report.md`.
- [x] No data modifications, feature engineering, or model training executed.
