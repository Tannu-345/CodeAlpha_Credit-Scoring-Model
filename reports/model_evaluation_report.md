# Phase 6: Model Evaluation, Tuning, and Comparison Report

**Date:** November 29, 2026  
**Primary Specification Reference:** Credit Scoring ML Project Brief for Antigravity (Section 5.6, 5.7, 5.8, Section 7)  
**Trained Models Artifact:** [`models/credit_scoring_pipeline.joblib`](file:///C:/Users/snowd/creditScoring/models/credit_scoring_pipeline.joblib)  
**Evaluation Figures:** [`reports/figures/`](file:///C:/Users/snowd/creditScoring/reports/figures)  
**Evaluation Data Tables:** [`reports/cv_model_comparison.csv`](file:///C:/Users/snowd/creditScoring/reports/cv_model_comparison.csv), [`reports/threshold_analysis_rf.csv`](file:///C:/Users/snowd/creditScoring/reports/threshold_analysis_rf.csv)  

---

## 1. Evaluation Methodology and Leakage-Prevention Safeguards

1. **Strict Train/Test Partitioning:**
   - All cross-validation (5-fold stratified), hyperparameter tuning, and decision threshold selection were conducted **strictly on the 800 training samples** (`X_train`, `y_train`).
   - The 200-sample test set (`X_test`, `y_test`) was kept completely untouched during model selection and was only evaluated once at the very end to assess out-of-sample generalization.
2. **Positive Class Definition:**
   - In all calculations, **Bad Credit Risk (`1`)** is treated as the positive class.
   - Good Credit Risk (`0`) is the negative class.
3. **Asymmetric Cost Matrix Formulation:**
   - Per the official dataset specification:
     $$\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$$
     $$\text{Average Cost per Applicant} = \frac{\text{Total Cost}}{N}$$
   - Misclassifying a Bad-risk applicant as Good (False Negative) is penalised with weight **5**, whereas falsely flagging a Good-risk applicant as Bad (False Positive) is penalised with weight **1**.

---

## 2. 5-Fold Stratified Cross-Validation Baseline Comparison (Training Set $N=800$)

All models were evaluated using out-of-fold (OOF) predictions across the 5 cross-validation folds:

| Model | CV ROC-AUC | Precision (Bad) | Recall (Bad) | F1-Score (Bad) | Total Cost ($5\text{FN} + 1\text{FP}$) | Avg Cost / Applicant | FN Count | FP Count |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** (Baseline) | 0.7697 | 0.5843 | 0.4333 | 0.4976 | **754** | **0.94** | 136 | 74 |
| **Decision Tree** (Baseline) | 0.7174 | 0.5297 | 0.4833 | 0.5054 | **723** | **0.90** | 124 | 103 |
| **Random Forest** (Baseline) | 0.7890 | 0.7536 | 0.2167 | 0.3366 | **957** | **1.20** | 188 | 17 |
| **Random Forest** (**Tuned**) | **0.7916** | 0.6897 | 0.3333 | 0.4494 | **836** | **1.05** | 160 | 36 |

- **Figure:** `reports/figures/06_cross_validation_roc_curves.png`

---

## 3. Hyperparameter Tuning Rationale & Results

Hyperparameter tuning was conducted using `GridSearchCV` on the training set ($5\text{-fold}$ CV scored on ROC-AUC):

- **Search Space:**
  - `max_depth`: `[5, 7, 10]` (controlled depth to prevent overfitting on 61 sparse dummy features)
  - `min_samples_leaf`: `[2, 5, 10]`
  - `n_estimators`: `[100, 200]`
- **Best Parameter Configuration:**
  - `max_depth`: `10`
  - `min_samples_leaf`: `2`
  - `n_estimators`: `100`
- **Result:** Increased CV ROC-AUC from **0.7890 to 0.7916** while reducing the default misclassification cost from 957 to 836.

---

## 4. Threshold Optimization & Trade-Off Analysis (OOF Predictions)

At the default threshold of $0.50$, models miss many Bad-risk applicants because the penalty matrix treats False Negatives as 5 times more costly than False Positives.

We performed a threshold sweep ($\tau \in [0.10, 0.90]$) on out-of-fold training probabilities:

| Threshold ($\tau$) | Precision | Recall (Bad) | F1-Score | Total Cost | Avg Cost | FN (Missed Defaults) | FP (False Alarms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.10` | 0.3385 | 0.9917 | 0.5048 | 475 | 0.59 | 2 | 465 |
| `0.15` | 0.3720 | 0.9625 | 0.5366 | 435 | 0.54 | 9 | 390 |
| `0.20` | 0.4090 | 0.9083 | 0.5640 | 425 | 0.53 | 22 | 315 |
| **`0.25` (Optimal)** | **0.4576** | **0.8542** | **0.5959** | **418** | **0.52** | **35** | **243** |
| `0.30` | 0.4883 | 0.7792 | 0.6003 | 461 | 0.58 | 53 | 196 |
| `0.35` | 0.5458 | 0.6708 | 0.6019 | 529 | 0.66 | 79 | 134 |
| `0.40` | 0.6018 | 0.5542 | 0.5770 | 623 | 0.78 | 107 | 88 |
| `0.50` (Default) | 0.6897 | 0.3333 | 0.4494 | **836** | **1.05** | 160 | 36 |

- **Figure:** `reports/figures/07_threshold_cost_tradeoff.png`
- **Figure:** `reports/figures/08_confusion_matrix_comparison.png`

### Analysis of the Trade-off:
- **Default Threshold (0.50):** Misses **160 out of 240 Bad-risk loans** (Recall = 33.3%), incurring a severe financial penalty of 836 (Avg cost: 1.05 per applicant).
- **Optimal Threshold (0.25):** By lowering the decision threshold to `0.25`, Recall jumps to **85.4%** (capturing 205 out of 240 Bad-risk loans). Even though False Positives increase from 36 to 243, the **Total Cost drops by 50% from 836 to 418** (Avg cost drops to 0.52 per applicant).

---

## 5. Model Selection Decision & Champion Architecture

### Selection Rationale:
- **Decision Tree:** Exhibits the lowest overall discriminative ability ($\text{AUC} \approx 0.717$) and creates coarse step functions.
- **Logistic Regression:** Performs well as a linear baseline ($\text{AUC} \approx 0.770$), but cannot capture complex feature interactions between credit amount, duration, and categorical statuses without manual interaction terms.
- **Tuned Random Forest:** Selected as the **Champion Model** because:
  1. Achieves the highest out-of-fold discriminative capability ($\text{ROC-AUC} = \mathbf{0.7916}$).
  2. Achieved the lowest financial cost in the reported tuned Random Forest threshold sweep ($\text{Total Cost} = \mathbf{418}$ at $\tau = 0.25$, down from 836 at default $\tau = 0.50$).
  3. Provides stable ensemble risk probabilities.

### Retrained Pipeline Artifact:
The champion pipeline was retrained on the entire $X_{\text{train}}$ ($N=800$) and saved with metadata to:
[`models/credit_scoring_pipeline.joblib`](file:///C:/Users/snowd/creditScoring/models/credit_scoring_pipeline.joblib)

---

## 6. Final Test Set Evaluation (Unbiased Held-Out Set $N=200$)

To verify that the model did not overfit during cross-validation, the champion pipeline was evaluated on the held-out test set:

| Evaluation Setup | Test ROC-AUC | Precision | Recall (Bad) | F1-Score | Total Cost | Avg Cost | FN Count | FP Count |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Default Threshold ($\tau = 0.50$)** | **0.7985** | 0.7419 | 0.3833 | 0.5055 | **193** | **0.96** | 37 | 8 |
| **Optimal Threshold ($\tau = 0.25$)** | **0.7985** | 0.4407 | **0.8667** | **0.5843** | **106** | **0.53** | **8** | 66 |

- **Confirmation of Generalization:** The test set ROC-AUC is **0.7985** (matching and slightly exceeding the CV estimate of 0.7916), demonstrating excellent generalization without test-set leakage.
- At the optimal threshold ($\tau=0.25$), the model successfully identifies **86.7% of bad loans** (52 of 60 defaults captured) and cuts the held-out test cost nearly in half (from 193 to 106).
