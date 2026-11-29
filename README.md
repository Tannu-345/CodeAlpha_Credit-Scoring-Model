# Credit Scoring Model: Creditworthiness Prediction

A supervised machine learning classification project that estimates an individual's credit-risk category (Good vs. Bad risk) using historical financial records.

> [!IMPORTANT]
> **Academic Prototype & Responsible Use Notice:**  
> This system is strictly an educational prototype designed for academic demonstration, algorithmic comparison, and model evaluation. It is **not** a production credit underwriting engine and must **never** be used for real-world loan approval, rejection, pricing, or adverse credit actions.

---

## 1. Project Overview & Problem Statement

Financial institutions must assess the risk of borrower repayment default based on available historical financial attributes. This project builds, evaluates, and demonstrates an end-to-end machine learning pipeline comparing:
1. **Logistic Regression** (Interpretable linear baseline)
2. **Decision Tree Classifier** (Rule-based non-linear baseline)
3. **Random Forest Classifier** (Ensemble of decision trees — **Selected Champion**)

### Key Characteristics:
- **Dataset:** Official UCI Statlog (German Credit Data), containing 1,000 historical records (1994, Deutsche Mark currency era) with 20 input attributes.
- **Asymmetric Misclassification Cost Matrix:** Per the official dataset documentation (`german.doc`), failing to identify a Bad credit risk (False Negative) carries **5× the penalty** of falsely flagging a Good credit risk (False Positive):
  $$\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$$
- **Optimal Operating Threshold:** By optimizing the decision threshold on training cross-validation probabilities ($\tau = 0.25$), the champion model reduces total financial cost by **50%** compared to the naive default threshold ($\tau = 0.50$).

---

## 2. Repository Structure

```text
creditScoring/
├── .gitignore               # Excludes virtual environment, bytecode, raw data, model artifacts
├── pytest.ini               # Pytest configuration anchoring rootdir
├── README.md                # Comprehensive project documentation
├── requirements.txt         # Pinned project dependencies
├── data/
│   ├── raw/                 # Original UCI dataset files (german.data, german.doc, Index)
│   ├── processed/           # Processed datasets (if exported)
│   └── data_dictionary.md   # Official 20-attribute data dictionary and target mapping
├── notebooks/
│   └── 01_eda_and_experiments.ipynb  # Executed Exploratory Data Analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Data loading and raw schema verification
│   ├── preprocessing.py     # Stratified split and ColumnTransformer (scaling & one-hot encoding)
│   ├── features.py          # Documented repayment burden proxy rationale
│   ├── train.py             # Reproducible baseline and pipeline training
│   ├── evaluate.py          # Precision, Recall, F1, ROC-AUC, and asymmetric cost evaluation
│   └── predict.py           # Model artifact loader, input validation, and inference engine
├── models/
│   └── credit_scoring_pipeline.joblib  # Serialized champion pipeline and metadata bundle
├── app/
│   └── app.py               # Streamlit interactive demonstration dashboard
├── reports/
│   ├── figures/             # Exported visualizations (ROC curves, confusion matrices, distributions)
│   ├── eda_report.md        # Documented Exploratory Data Analysis findings
│   ├── model_evaluation_report.md  # Detailed cross-validation, tuning, and held-out test report
│   ├── final_project_report.md     # Comprehensive academic summary report
│   └── viva_preparation_guide.md   # Viva-ready question & answer guide
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py # Unit tests for data splitting, target mapping, and leak prevention
    ├── test_train.py         # Unit tests for estimator definitions and pipeline fit
    ├── test_evaluate.py      # Unit tests for cost formula math and threshold sweeps
    └── test_prediction.py    # Unit tests for input validation, boundary ranges, and inference
```

---

## 3. Environment Setup & Installation (Windows PowerShell)

### Prerequisites:
- Python 3.10 to 3.14 installed on your Windows system.
- Git installed.

### Step 1: Clone or Navigate to the Repository
```powershell
cd C:\Users\snowd\creditScoring
```

### Step 2: Create and Activate Virtual Environment
```powershell
# Create isolated virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 4. Dataset Acquisition & Verification

The raw data is acquired directly from the official UCI Machine Learning Repository:
- **Official URL:** `https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data`
- **Stored in:** `data/raw/german.data` and `data/raw/german.doc`

To verify the raw dataset integrity using the project loader:
```powershell
.\.venv\Scripts\python.exe -c "from src.data_loader import load_raw_dataset; df = load_raw_dataset(); print('Loaded successfully:', df.shape)"
```

---

## 5. Model Training & Evaluation Workflow

To retrain the models and generate cross-validation metrics, plots, and saved pipelines:

```powershell
# Run baseline training
.\.venv\Scripts\python.exe src/train.py

# Run cross-validation, tuning, threshold sweep, and save champion artifact
.\.venv\Scripts\python.exe scratch/run_evaluation_experiments.py
```

---

## 6. Running the Streamlit Prediction Dashboard

Launch the interactive demonstration application locally:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

Once running, navigate to `http://localhost:8501` in your browser.

### Key Dashboard Features:
- **Pre-filled Demo Profiles:** Test instantly with a "Low-Risk Profile" or "High-Risk Profile".
- **Dynamic Decision Threshold Slider:** Re-evaluate classification without retraining.
- **Out-of-Distribution Warnings:** Highlights input values exceeding historical training data boundaries (e.g. loan duration > 72 months, credit amount > 18,424 DM).
- **Privacy Guaranteed:** All computation runs in local memory; no inputs are written to disk or sent to external servers.

---

## 7. Model Performance Summary

### 5-Fold Stratified Cross-Validation ($N=800$ Training Data)

| Model | CV ROC-AUC | Precision (Bad) | Recall (Bad) | F1-Score | Total Cost ($5\text{FN} + 1\text{FP}$) | Avg Cost / Applicant |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | 0.7697 | 0.5843 | 0.4333 | 0.4976 | 754 | 0.94 |
| **Decision Tree** | 0.7174 | 0.5297 | 0.4833 | 0.5054 | 723 | 0.90 |
| **Random Forest (Baseline)** | 0.7890 | 0.7536 | 0.2167 | 0.3366 | 957 | 1.20 |
| **Random Forest (Tuned, $\tau=0.50$)** | **0.7916** | 0.6897 | 0.3333 | 0.4494 | 836 | 1.05 |
| **Random Forest (Tuned, $\tau=0.25$)** | **0.7916** | 0.4576 | **0.8542** | **0.5959** | **418** | **0.52** |

### Held-Out Unbiased Test Set ($N=200$ Test Data)

| Evaluation Setup | Test ROC-AUC | Precision | Recall (Bad) | F1-Score | Total Cost | Avg Cost | FN | FP |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Default Threshold ($\tau=0.50$)** | **0.7985** | 0.7419 | 0.3833 | 0.5055 | 193 | 0.96 | 37 | 8 |
| **Optimal Threshold ($\tau=0.25$)** | **0.7985** | 0.4407 | **0.8667** | **0.5843** | **106** | **0.53** | **8** | 66 |

---

## 8. Automated Testing

The project maintains a 21-test automated suite covering data loaders, splitting, preprocessing leakage prevention, model training, metric math, input boundaries, and dynamic inference:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

---

## 9. Fairness, Ethical, and Regulatory Notice

1. **Fairness & Privacy:** The dataset includes historical attributes such as `personal_status_sex` (Attribute 9), `age_years` (Attribute 13), and `foreign_worker` (Attribute 20). In production credit underwriting, using demographic or protected attributes is strictly regulated or prohibited under legal frameworks such as the **Equal Credit Opportunity Act (ECOA)**, **Fair Credit Reporting Act (FCRA)**, and the **EU AI Act / GDPR**.
2. **Causality vs. Correlation:** Learned feature weights represent statistical associations within a 1994 historical sample, not causal reflections of borrower character.
3. **Academic Scope:** This application is strictly an educational project demonstration and must not be used for commercial credit decisions.
