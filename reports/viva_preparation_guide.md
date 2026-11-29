# Viva Preparation & Defense Guide: Credit Scoring Model

This document prepares you for academic project defense, oral examinations (viva voce), and technical presentations. It covers high-level concepts, architectural design, algorithmic trade-offs, and 25 likely examiner questions with detailed model answers.

---

## 1. High-Level Project Summary (Elevator Pitch)

> *"My project builds a supervised machine learning classification system that assesses consumer creditworthiness—specifically predicting whether a loan applicant presents a Good or Bad credit risk.*  
> *Using the UCI Statlog German Credit benchmark dataset, I designed a leak-free Scikit-learn pipeline comparing Logistic Regression, Decision Trees, and Random Forests. Because financial default involves an asymmetric cost—where lending to someone who defaults is 5 times more expensive than denying a good applicant—I implemented threshold optimization on 5-fold cross-validation out-of-fold probabilities. By tuning the operating threshold from 0.50 down to 0.25, the champion Random Forest model captured 86.7% of bad loans on unseen test data and slashed financial misclassification costs by nearly 50%, achieving a held-out test ROC-AUC of 0.7985."*

---

## 2. Core Technical Architecture & Concepts

### A. Python Libraries & Their Roles
- **`pandas` & `numpy`**: Ingestion, schema validation, array operations, and data transformations.
- **`scikit-learn`**: Machine learning lifecycle—stratified train/test splitting (`train_test_split`), feature transformation (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), classification algorithms (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`), hyperparameter tuning (`GridSearchCV`), and metric evaluation.
- **`joblib`**: Atomic serialization and deserialization of the fitted pipeline and threshold metadata bundle.
- **`matplotlib` & `seaborn`**: Statistical visualizations (KDE distributions, correlation heatmaps, ROC curves, confusion matrices).
- **`streamlit`**: Interactive, responsive user interface and model demonstration dashboard.
- **`pytest`**: Automated unit testing covering data splitting, leakage prevention, cost calculation math, and prediction validation.

### B. The Three Evaluated Algorithms
1. **Logistic Regression (Linear Baseline):**
   - *How it works:* Models the log-odds of default as a linear combination of input features: $\log\left(\frac{p}{1-p}\right) = \beta_0 + \sum \beta_i X_i$.
   - *Strengths:* Highly interpretable coefficients; fast training; convex optimization.
   - *Limitations:* Cannot capture non-linear relationships or multi-feature interactions without manual feature engineering.
2. **Decision Tree (Non-Linear Rule Baseline):**
   - *How it works:* Recursively partitions the feature space into axis-aligned rectangular regions using purity criteria (Gini impurity or Entropy).
   - *Strengths:* Highly interpretable if shallow; handles non-linear boundaries naturally.
   - *Limitations:* High variance; prone to severe overfitting on high-dimensional one-hot encoded dummy variables.
3. **Random Forest Classifier (Ensemble Champion):**
   - *How it works:* Bagging (Bootstrap Aggregation) ensemble of hundreds of decorrelated decision trees, using random feature subspace sampling at each split.
   - *Strengths:* Dramatically reduces variance; robust to noise and outliers; provides smooth out-of-fold probability distributions; handles non-linear interactions across 61 features effectively.

### C. Data Preprocessing & Leakage Prevention
- **What is Data Leakage?** Data leakage occurs when information from outside the training partition (such as validation or test data) inadvertently influences model training or feature preparation.
- **How we prevented it:**
  1. Performed an 80/20 stratified split **before** any transformations.
  2. Built an unfitted Scikit-learn `ColumnTransformer`.
  3. Called `.fit()` **strictly on $X_{\text{train}}$**. Test data ($X_{\text{test}}$) and new application inputs are only transformed using parameters (means, standard deviations, category encodings) learned from training.
  4. Encapsulated the preprocessor and estimator into a unified Scikit-learn `Pipeline`.

### D. Metric Definitions & Significance
- **Positive Class:** Bad Credit Risk (`1`).
- **Negative Class:** Good Credit Risk (`0`).
- **Confusion Matrix:**
  - $\text{TP}$ (True Positive): Actual Bad, predicted Bad. (Correctly caught default).
  - $\text{TN}$ (True Negative): Actual Good, predicted Good. (Profitable loan issued).
  - $\text{FP}$ (False Positive): Actual Good, predicted Bad. (False alarm / lost business opportunity).
  - $\text{FN}$ (False Negative): Actual Bad, predicted Good. (Capital loss / unpaid default).
- **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ — Out of all applicants flagged as Bad, what proportion actually defaulted?
- **Recall (Sensitivity):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — Out of all true defaults, what percentage did the system detect?
- **F1-Score:** Harmonic mean of precision and recall: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$.
- **ROC-AUC (Receiver Operating Characteristic - Area Under Curve):** Measures ranking ability across all possible thresholds. A score of 0.50 represents random guessing; 1.0 represents perfect discrimination.

### E. The Asymmetric 5:1 Cost Matrix & Threshold Calibration
- **Formula:** $\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$.
- **Why default threshold 0.50 fails:** At $\tau = 0.50$, the model treats FN and FP equally. Because only 30% of applicants are Bad, the model conservatively predicts "Good" most of the time, missing **160 out of 240 defaults** (Recall = 33.3%) and incurring a massive penalty (836 cost units).
- **Why threshold 0.25 is optimal:** Lowering the cutoff to 0.25 requires less certainty to flag potential risk. Recall surges to **85.4%** in cross-validation (and 86.7% on held-out test data). Even though false alarms increase, avoiding expensive defaults cuts the total financial loss by **50% (down to 418 cost units)**.

---

## 3. Top 25 Likely Viva Questions & Answers

### General & Problem Formulation
**Q1: What is the main objective of your project?**  
*Answer:* The objective is to build, compare, and demonstrate a supervised machine learning classification system that accurately distinguishes between Good and Bad credit risk applicants using historical financial attributes, explicitly accounting for class imbalance and asymmetric financial misclassification costs.

**Q2: Why is credit scoring framed as a classification problem rather than regression?**  
*Answer:* The target outcome is discrete: a borrower either repays their obligation satisfactorily (Good Risk) or defaults / experiences severe delinquency (Bad Risk). While we output continuous probabilities ($p \in [0, 1]$), the final operational decision is binary (approve or reject/review).

**Q3: What dataset did you use, and what are its characteristics?**  
*Answer:* The official UCI Statlog German Credit Dataset. It contains 1,000 borrower records and 20 input attributes (7 numerical and 13 categorical). The dataset has a 70% Good to 30% Bad class distribution.

**Q4: Is this model ready to be used by a commercial bank?**  
*Answer:* No. It is strictly an academic demonstration prototype. The dataset comprises only 1,000 historical records from 1994 denominated in Deutsche Mark. Modern banking requires real-time transaction feeds, credit bureau records, and compliance with modern fair lending regulations.

---

### Data Preprocessing & Leakage
**Q5: What is data leakage and how did you prevent it?**  
*Answer:* Data leakage occurs when test or future data contaminates training. I prevented it by doing an 80/20 stratified split first, fitting the `ColumnTransformer` (means, standard deviations, one-hot categories) strictly on the training partition, and encapsulating everything inside a single Scikit-learn `Pipeline`.

**Q6: Why did you use `StandardScaler` for numerical features?**  
*Answer:* Numerical features like `credit_amount` (up to 18,424 DM) have vastly larger scales than `installment_rate` (1 to 4). Without scaling, gradient-based and distance-sensitive models like Logistic Regression would be heavily biased toward large-scale features.

**Q7: How did you handle categorical variables?**  
*Answer:* I used `OneHotEncoder` with `handle_unknown='ignore'`. This treats codes like `A11` and `A34` as discrete categories rather than artificial numbers and ensures the pipeline will not crash if an unseen category appears during inference.

**Q8: Why didn't you compute Pearson correlations on categorical codes?**  
*Answer:* Categorical codes (`A11`, `A12`, etc.) represent qualitative states with no quantitative scale or equal interval. Computing numerical correlation on arbitrary string labels would produce meaningless, mathematically invalid statistics.

---

### Model Algorithms & Cross-Validation
**Q9: Which three algorithms did you compare and why?**  
*Answer:* 
1. *Logistic Regression:* An interpretable linear benchmark.
2. *Decision Tree:* A rule-based non-linear baseline.
3. *Random Forest:* A bagging ensemble that combines decorrelated trees to reduce variance and capture feature interactions.

**Q10: Why did Random Forest outperform the Decision Tree?**  
*Answer:* A single decision tree has high variance and tends to overfit on high-dimensional one-hot encoded datasets (61 features). Random Forest averages the predictions of 100 decorrelated trees using bootstrap aggregation and random feature subspacing, resulting in better generalization (ROC-AUC 0.7916 vs. 0.7174).

**Q11: Why did you use 5-fold stratified cross-validation?**  
*Answer:* With a modest sample size of 800 training rows, a single train/validation split could be noisy. 5-fold cross-validation evaluates performance across 5 different held-out folds, ensuring that every training sample is evaluated out-of-fold. Stratification maintains the 70/30 class ratio in each fold.

**Q12: How did you tune hyperparameters without leaking test data?**  
*Answer:* I used `GridSearchCV` fitted strictly on $X_{\text{train}}$ with 5-fold stratified cross-validation. The 200-sample test set was kept completely locked and untouched until after the champion model and optimal threshold were finalized.

---

### Evaluation, Metrics & Asymmetric Cost
**Q13: Why is accuracy a misleading metric for this project?**  
*Answer:* The dataset has a 70/30 class imbalance. A naive dummy model that predicts "Good" for every single applicant achieves 70% accuracy while capturing 0% of bad loans (0% recall). In credit risk, missing defaults is catastrophic.

**Q14: Which class was designated as the positive class and why?**  
*Answer:* Bad Credit Risk (`1`) was set as the positive class. In risk management, the event of interest is loan default.

**Q15: Explain the official 5:1 cost matrix.**  
*Answer:* Per the dataset specification, misclassifying a Bad customer as Good (False Negative) costs 5 units, whereas misclassifying a Good customer as Bad (False Positive) costs 1 unit. Total Cost is calculated as:
$$\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$$

**Q16: Is `class_weight='balanced'` the same as the 5:1 cost matrix?**  
*Answer:* No. `class_weight='balanced'` inversely weights classes according to their dataset frequencies (a ~7:3 ratio or 2.33:1). The 5:1 cost matrix reflects external business costs (default loss vs. opportunity cost) and requires explicit financial cost evaluation and threshold tuning.

**Q17: Why did you lower the decision threshold to 0.25?**  
*Answer:* Because False Negatives are 5 times more expensive than False Positives. Lowering the threshold to 0.25 makes the model more sensitive to default risk. Out-of-fold cross-validation showed that at 0.25, Recall rose to 85.4% and Total Cost dropped by 50% (from 836 to 418).

**Q18: What were your held-out test set results?**  
*Answer:* On the untouched 200-sample test set, the champion Random Forest achieved an ROC-AUC of **0.7985**. At the 0.25 threshold, it achieved **86.7% Recall** (catching 52 of 60 defaults) with a total cost of **106**, compared to 193 at the default 0.50 threshold.

---

### Dashboard, Ethics & Production Readiness
**Q19: How does your Streamlit dashboard handle threshold changes?**  
*Answer:* The dashboard uses an interactive slider that dynamically changes the classification decision based on stored model probabilities ($p(\text{Bad}) \ge \tau$). It does **not** retrain the model.

**Q20: What happens if a user inputs values far outside the dataset range?**  
*Answer:* The application implements validation boundaries and displays an explicit **Out-of-Distribution (OOD) Warning** if values exceed historical experience (e.g., loan duration > 72 months or credit amount > 18,424 DM), alerting the user that predictions may be unreliable.

**Q21: How did you address privacy in the web application?**  
*Answer:* All inferences are performed in local runtime memory. The application does not connect to external APIs, write to local databases, or log user inputs.

**Q22: What fairness and regulatory issues exist in the German Credit dataset?**  
*Answer:* The dataset includes demographic attributes such as `personal_status_sex` (Attribute 9), `age_years` (Attribute 13), and `foreign_worker` (Attribute 20). Under fair lending laws like the US Equal Credit Opportunity Act (ECOA) and EU regulations, using protected characteristics in credit underwriting is illegal or strictly restricted.

**Q23: What derived features did you evaluate, and why weren't they forced into the pipeline?**  
*Answer:* We formulated a nominal monthly repayment-burden proxy (`credit_amount / duration_months`). However, because raw income is missing from the dataset and tree ensembles naturally capture the interaction between amount and duration, we kept the baseline pipeline unburdened by arbitrary ad-hoc derived features to prevent target leakage and preserve benchmark comparability.

**Q24: How did you verify software quality in this project?**  
*Answer:* I implemented a comprehensive 21-test suite in `pytest` covering dataset loading, target mapping, stratified splitting, leak-free preprocessing, model fitting, metric math, threshold switching, and input boundary validation. All 21 tests pass with zero failures.

**Q25: If you had another month to work on this project, what would you improve?**  
*Answer:* 
1. Apply post-hoc probability calibration (Platt Scaling or Isotonic Regression).
2. Integrate TreeSHAP for explainability, generating local adverse action notices.
3. Conduct algorithmic fairness auditing to measure disparate impact across sensitive subgroups.
