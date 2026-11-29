# Comprehensive Final Project Report: Credit Scoring Model

**Project Title:** Credit Scoring Model: Creditworthiness Prediction  
**Dataset:** UCI Statlog (German Credit Data)  
**Author / Candidate:** Academic Demonstration Prototype  
**Date of Completion:** November 29, 2026  

---

## Executive Summary

This report documents the research, architecture, implementation, and rigorous evaluation of a supervised machine learning classification system designed to predict creditworthiness (Good vs. Bad credit risk) using historical financial records.

Using the benchmark UCI Statlog German Credit Dataset (1,000 instances, 20 input attributes), we built and fairly compared three classification paradigms:
1. **Logistic Regression** (Interpretable linear baseline)
2. **Decision Tree Classifier** (Rule-based non-linear baseline)
3. **Random Forest Classifier** (Ensemble of decision trees — Champion model)

The investigation addressed severe real-world lending challenges: **class imbalance (70% Good vs. 30% Bad)** and **asymmetric misclassification costs ($5 \times \text{FN} + 1 \times \text{FP}$)**. By optimizing the operational decision threshold ($\tau = 0.25$) on training cross-validation probabilities rather than relying on the naive 0.50 cutoff, the system **reduced total financial misclassification costs by 50%**, boosting high-risk loan recall from **33.3% to 85.4%** while preserving an unbiased held-out test ROC-AUC of **0.7985**.

---

## 1. Problem Statement & Theoretical Objectives

In consumer and commercial credit underwriting, financial institutions must assess the likelihood of borrower default prior to capital disbursement. Credit assessment poses fundamental statistical challenges:
- **Asymmetric Losses:** The financial loss incurred when lending to an applicant who defaults (False Negative) is significantly higher than the opportunity cost of denying an applicant who would have repaid (False Positive).
- **Class Imbalance:** Defaulting borrowers are typically the minority class. Naive optimization for overall accuracy leads models to simply predict "Good" for all applicants, achieving artificial 70% accuracy while failing completely on credit risk management (0% recall).
- **Data Leakage & Generalization:** Credit scoring systems must fit all imputation, scaling, and categorical encoding strictly on past historical training data before applying the fitted transformations to unseen loan applications.

### Primary Objectives:
1. Construct a reproducible, leak-free Scikit-learn preprocessing and modeling pipeline.
2. Fairly train and compare Logistic Regression, Decision Trees, and Random Forests using 5-fold stratified cross-validation on training data ($N=800$).
3. Evaluate models across Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix, and the official 5:1 asymmetric financial cost:
   $$\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$$
4. Validate out-of-sample performance on an untouched, held-out test set ($N=200$).
5. Deploy the fitted pipeline within an interactive, transparent Streamlit demonstration dashboard.

---

## 2. Dataset Description & Provenance

The project utilizes the official **UCI Statlog (German Credit Data)** compiled by Prof. Dr. Hans Hofmann (University of Hamburg):
- **Instances:** 1,000 borrower profiles.
- **Features:** 20 input attributes (7 numerical, 13 categorical).
- **Target Variable (`credit_risk`):**
  - `1`: Good Credit Risk (Low Risk) — 700 instances (70.0%)
  - `2`: Bad Credit Risk (High Risk) — 300 instances (30.0%)
- **Binary Re-Encoding:**
  - `0`: Good Credit Risk (Negative class)
  - `1`: Bad Credit Risk (Positive / High-Risk class)
- **Completeness:** 0 missing values across all 21 columns in the raw dataset.

### Key Attributes:
- **Banking / Liquidity:** Status of existing checking account (`status_checking`), savings account balance (`savings_account`).
- **Credit Profile:** Loan duration (`duration_months`), credit amount in DM (`credit_amount`), past credit repayment history (`credit_history`), existing credits at this bank (`existing_credits`).
- **Affordability:** Installment rate in percentage of disposable income (`installment_rate`).
- **Demographics & Stability:** Age (`age_years`), employment tenure (`employment_since`), residence duration (`residence_since`), property ownership (`property`), housing arrangement (`housing`).

---

## 3. Exploratory Data Analysis (EDA) Highlights

Key empirical patterns documented in [`reports/eda_report.md`](file:///C:/Users/snowd/creditScoring/reports/eda_report.md):

1. **Loan Duration & Principal Amount:**
   - Bad credit risks carry significantly longer terms: **median of 24 months** for Bad vs. **18 months** for Good.
   - Bad credit risks carry higher average credit amounts: **mean ~3,938 DM** for Bad vs. **~2,985 DM** for Good.
   - Duration and credit amount exhibit a strong positive Pearson correlation ($r \approx +0.62$).
2. **Checking Account Disparity:**
   - Applicants with negative checking balances (`A11`: `< 0 DM`) exhibited an observed Bad-risk proportion of **49.3%**.
   - Applicants with no checking account (`A14`) exhibited an observed Bad-risk proportion of only **11.7%**.
3. **Savings Buffer:**
   - Applicants with $\ge 1,000$ DM in savings (`A64`) had an observed Bad-risk rate under **13%**, compared to **36%** for applicants with under 100 DM (`A61`).
4. **Employment Stability:**
   - Long employment tenure ($\ge 7$ years) correlated with lower Bad-risk proportions (~25%) compared to unemployment (~37%) or tenure under 1 year (~41%).

---

## 4. Preprocessing Pipeline & Leakage Prevention

To guarantee zero data leakage between development and evaluation partitions:
1. **Stratified Split:** The full 1,000 records were partitioned into **800 training samples (80%)** and **200 held-out test samples (20%)** using a fixed random seed (`random_state=42`), preserving the exact 70/30 class ratio in both sets.
2. **Feature Separation:** The target column was dropped completely from the feature matrix $X$ prior to any transformation.
3. **ColumnTransformer Architecture:**
   - **Numerical Pipeline (7 features):** `SimpleImputer(strategy='median')` followed by `StandardScaler()`. Fits means and variances strictly on $X_{\text{train}}$.
   - **Categorical Pipeline (13 features):** `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
4. **Dimensionality:** Transforms the 20 raw attributes into **61 numerical feature inputs**.

---

## 5. Model Training, Cross-Validation & Hyperparameter Tuning

All model exploration, comparison, tuning, and threshold selection took place **strictly on the 800 training samples** using 5-fold stratified cross-validation.

### 5-Fold Cross-Validation Comparison Table ($N=800$ Training Data)

| Model Pipeline | CV ROC-AUC | Precision | Recall (Bad) | F1-Score | Total Cost ($5\text{FN} + 1\text{FP}$) | Avg Cost / Applicant | FN | FP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** (Baseline, $\tau=0.50$) | 0.7697 | 0.5843 | 0.4333 | 0.4976 | 754 | 0.94 | 136 | 74 |
| **Decision Tree** (Baseline, $\tau=0.50$) | 0.7174 | 0.5297 | 0.4833 | 0.5054 | 723 | 0.90 | 124 | 103 |
| **Random Forest** (Baseline, $\tau=0.50$) | 0.7890 | 0.7536 | 0.2167 | 0.3366 | 957 | 1.20 | 188 | 17 |
| **Random Forest** (**Tuned**, $\tau=0.50$) | **0.7916** | 0.6897 | 0.3333 | 0.4494 | 836 | 1.05 | 160 | 36 |
| **Random Forest** (**Tuned**, $\tau=0.25$) | **0.7916** | 0.4576 | **0.8542** | **0.5959** | **418** | **0.52** | **35** | 243 |

### Hyperparameter Tuning Rationale:
Using `GridSearchCV` on $X_{\text{train}}$:
- Tuned Random Forest tree depth (`max_depth=10`), leaf regularization (`min_samples_leaf=2`), and ensemble size (`n_estimators=100`).
- Prevented tree overfitting on the 61 one-hot dummy features, improving cross-validated ROC-AUC to **0.7916**.

---

## 6. Asymmetric Cost Analysis & Threshold Optimization

Under the official asymmetric cost matrix ($5 \times \text{FN} + 1 \times \text{FP}$):
- A default threshold of $\tau = 0.50$ is inappropriate for credit risk because it treats False Negatives and False Positives symmetrically.
- At $\tau = 0.50$, the tuned Random Forest misses **160 out of 240 Bad-risk loans** (Recall = 33.3%), incurring a heavy financial penalty of 836.
- Sweeping thresholds across out-of-fold cross-validation probabilities revealed an **optimal operating threshold at $\tau = 0.25$**.
- Operating at $\tau = 0.25$:
  - Recall jumps from **33.3% to 85.4%** (catching 205 of 240 bad loans).
  - Even though False Positives increase from 36 to 243, **Total Cost drops by 50% from 836 to 418** (average cost drops from 1.05 to 0.52 per applicant).

---

## 7. Final Held-Out Test Set Generalization ($N=200$ Test Data)

The selected champion model pipeline (Tuned Random Forest retrained on full $X_{\text{train}}$) was evaluated on the completely untouched 200-sample test set:

| Operating Threshold | Test ROC-AUC | Precision | Recall (Bad) | F1-Score | Total Cost | Avg Cost | FN | FP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Default Threshold ($\tau = 0.50$)** | **0.7985** | 0.7419 | 0.3833 | 0.5055 | 193 | 0.96 | 37 | 8 |
| **Optimal Cost Threshold ($\tau = 0.25$)** | **0.7985** | 0.4407 | **0.8667** | **0.5843** | **106** | **0.53** | **8** | 66 |

### Verification of Robust Generalization:
- **No Overfitting:** The test set ROC-AUC of **0.7985** aligns with the cross-validation estimate of **0.7916**.
- **Out-of-Sample Cost Reduction:** At $\tau = 0.25$, the model successfully identifies **86.7% of bad loans** (capturing 52 of 60 defaults) and reduces test-set financial losses from 193 to 106.

---

## 8. Streamlit Dashboard & Production Simulation

An interactive demonstration web application was developed in [`app/app.py`](file:///C:/Users/snowd/creditScoring/app/app.py):
- **Pipeline Deserialization:** Safely loads the fitted champion bundle [`models/credit_scoring_pipeline.joblib`](file:///C:/Users/snowd/creditScoring/models/credit_scoring_pipeline.joblib).
- **Input Validation:** Enforces strict boundary ranges and verified categorical enumerations.
- **Out-of-Distribution (OOD) Warnings:** Dynamically alerts users when entered values exceed historical training experience (e.g., loan duration > 72 months or credit amount > 18,424 DM).
- **Dynamic Threshold Controls:** Allows risk managers to interactively adjust the operating threshold and observe real-time classification changes without model retraining.
- **Privacy Architecture:** Operates entirely in volatile local memory without databases, tracking, or network transmission.

---

## 9. Limitations & Future Research Directions

1. **Historical Scale & Macroeconomic Shift:** The dataset contains 1,000 historical records from 1994 denominated in Deutsche Mark. Modern credit underwriting involves dynamic bureau feeds, transaction telemetry, and millions of records.
2. **Fairness and Protected Demographics:** Features such as `personal_status_sex`, `age_years`, and `foreign_worker` represent sensitive attributes. In real-world lending, using these features is heavily regulated or barred by fair lending statutes (e.g., US ECOA, EU AI Act). Future work should implement algorithmic fairness debiasing (e.g., equalized odds, disparate impact analysis).
3. **Probability Calibration:** While Random Forest outputs empirical tree vote fractions, advanced techniques such as Isotonic Regression or Platt Scaling can be explored to optimize exact posterior probability calibration.
4. **Model Explainability:** Integrating Shapley Additive Explanations (SHAP) or TreeSHAP would provide local adverse action reason codes for rejected applicants.
