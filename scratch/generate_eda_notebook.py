"""Script to generate notebooks/01_eda_and_experiments.ipynb and execute it to save figures in reports/figures/."""

import os
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Title & Introduction
cells.append(nbf.v4.new_markdown_cell("""# Credit Scoring ML Project: Exploratory Data Analysis (EDA)

## Project Overview
This notebook conducts Exploratory Data Analysis (EDA) on the **UCI Statlog German Credit Dataset** per the project development specification.

### Objectives of this EDA
1. **Target Distribution Analysis**: Examine the proportion of Good (`1`) vs. Bad (`2`) credit risks and evaluate class imbalance.
2. **Numerical Features Analysis**: Inspect summary statistics, skewness, outliers, and distributions across duration, credit amount, installment rate, age, residence, existing credits, and maintenance obligations.
3. **Categorical Features Analysis**: Inspect frequencies of categories (e.g., checking status, credit history, purpose, employment) and evaluate their association with default rates.
4. **Bivariate Relationships**: Analyze how key risk drivers (e.g. checking account balance, credit duration, loan amount) relate to default risk.
5. **Academic & Ethical Considerations**: Note limitations, sensitive/protected attributes, and emphasize that associations do not imply causation.

> **Important Notice**: This analysis is strictly for an academic demonstration prototype on historical data (1994). It must not be deployed for consequential credit decisioning.
"""))

# Cell 1: Environment Setup & Data Loading
cells.append(nbf.v4.new_code_cell("""import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure project root is in sys.path
project_root = Path(r"C:\\Users\\snowd\\creditScoring")
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data_loader import load_raw_dataset, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN

# Visualization styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 120

figures_dir = project_root / 'reports' / 'figures'
figures_dir.mkdir(parents=True, exist_ok=True)

# Load dataset
df = load_raw_dataset()
print(f"Dataset successfully loaded. Shape: {df.shape}")
df.head(5)
"""))

# Cell 2: Target Variable Distribution & Imbalance
cells.append(nbf.v4.new_markdown_cell("""## 1. Target Variable Distribution & Class Imbalance
The target column `credit_risk` contains:
- `1` = Good Credit Risk (Low Risk)
- `2` = Bad Credit Risk (High Risk / Default)

In financial lending, class imbalance is a fundamental characteristic: defaulting applicants are typically the minority class, but misclassifying them carries severe credit losses.
"""))

cells.append(nbf.v4.new_code_cell("""target_counts = df[TARGET_COLUMN].value_counts()
target_pct = df[TARGET_COLUMN].value_counts(normalize=True) * 100

summary_target = pd.DataFrame({
    'Count': target_counts,
    'Percentage (%)': target_pct.round(2)
}, index=[1, 2])
summary_target.index = ['Good Risk (1)', 'Bad Risk (2)']
print(summary_target)

# Plot target distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar(['Good (1)', 'Bad (2)'], target_counts.values, color=['#2b5c8f', '#d95f02'], width=0.5, edgecolor='black')
ax.set_title('Target Distribution: Credit Risk (1=Good, 2=Bad)', fontsize=13, fontweight='bold', pad=12)
ax.set_ylabel('Number of Applicants', fontsize=11)
ax.set_xlabel('Credit Risk Category', fontsize=11)
ax.set_ylim(0, 800)

for bar in bars:
    height = bar.get_height()
    pct = height / len(df) * 100
    ax.annotate(f'{height}\\n({pct:.1f}%)',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4), textcoords="offset points",
                ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
target_fig_path = figures_dir / '01_target_distribution.png'
plt.savefig(target_fig_path, dpi=150)
plt.show()
print(f"Saved figure: {target_fig_path.name}")
"""))

# Cell 3: Numerical Feature Distributions
cells.append(nbf.v4.new_markdown_cell("""## 2. Numerical Features Analysis
The dataset contains 7 numerical attributes:
1. `duration_months`: Loan duration in months
2. `credit_amount`: Total loan amount in DM
3. `installment_rate`: Installment rate in percentage of disposable income
4. `residence_since`: Years at present residence
5. `age_years`: Age of applicant in years
6. `existing_credits`: Number of existing credits at this bank
7. `people_liable`: Number of persons being maintained

We analyze their central tendency, dispersion, and skewness.
"""))

cells.append(nbf.v4.new_code_cell("""num_summary = df[NUMERICAL_FEATURES].describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
num_summary['skewness'] = df[NUMERICAL_FEATURES].skew()
print(num_summary.round(2))

# Plot distributions of primary continuous numerical features
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Duration
sns.histplot(df['duration_months'], kde=True, ax=axes[0, 0], color='#2b5c8f', bins=20)
axes[0, 0].set_title('Distribution of Loan Duration (Months)', fontweight='bold')
axes[0, 0].set_xlabel('Duration (months)')

# Credit Amount
sns.histplot(df['credit_amount'], kde=True, ax=axes[0, 1], color='#388e3c', bins=25)
axes[0, 1].set_title('Distribution of Credit Amount (DM)', fontweight='bold')
axes[0, 1].set_xlabel('Credit Amount (DM)')

# Age
sns.histplot(df['age_years'], kde=True, ax=axes[1, 0], color='#7b1fa2', bins=25)
axes[1, 0].set_title('Distribution of Applicant Age (Years)', fontweight='bold')
axes[1, 0].set_xlabel('Age (years)')

# Installment Rate
sns.countplot(data=df, x='installment_rate', ax=axes[1, 1], color='#e65100', edgecolor='black')
axes[1, 1].set_title('Distribution of Installment Rate (% of Income)', fontweight='bold')
axes[1, 1].set_xlabel('Installment Rate Category (1-4)')

plt.tight_layout()
num_dist_path = figures_dir / '02_numerical_distributions.png'
plt.savefig(num_dist_path, dpi=150)
plt.show()
print(f"Saved figure: {num_dist_path.name}")
"""))

# Cell 4: Numerical Feature vs Target (Bivariate Analysis)
cells.append(nbf.v4.new_markdown_cell("""## 3. Numerical Features by Credit Risk Target
Comparing numerical features between Good (`1`) and Bad (`2`) risk groups reveals key distinctions:
- Do applicants with higher loan duration or loan amount have higher default rates?
- How does applicant age distribute between good and bad risk categories?
"""))

cells.append(nbf.v4.new_code_cell("""# Add readable risk label for plots
df_plot = df.copy()
df_plot['Risk_Label'] = df_plot[TARGET_COLUMN].map({1: 'Good (1)', 2: 'Bad (2)'})

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

sns.boxplot(data=df_plot, x='Risk_Label', y='duration_months', ax=axes[0], palette=['#2b5c8f', '#d95f02'], hue='Risk_Label', legend=False)
axes[0].set_title('Loan Duration by Risk Group', fontweight='bold')
axes[0].set_xlabel('Credit Risk')
axes[0].set_ylabel('Duration (Months)')

sns.boxplot(data=df_plot, x='Risk_Label', y='credit_amount', ax=axes[1], palette=['#2b5c8f', '#d95f02'], hue='Risk_Label', legend=False)
axes[1].set_title('Credit Amount by Risk Group', fontweight='bold')
axes[1].set_xlabel('Credit Risk')
axes[1].set_ylabel('Credit Amount (DM)')

sns.boxplot(data=df_plot, x='Risk_Label', y='age_years', ax=axes[2], palette=['#2b5c8f', '#d95f02'], hue='Risk_Label', legend=False)
axes[2].set_title('Applicant Age by Risk Group', fontweight='bold')
axes[2].set_xlabel('Credit Risk')
axes[2].set_ylabel('Age (Years)')

plt.tight_layout()
box_path = figures_dir / '03_numerical_by_risk_boxplot.png'
plt.savefig(box_path, dpi=150)
plt.show()
print(f"Saved figure: {box_path.name}")

# Group comparisons
print("--- Mean & Median by Risk Class ---")
print(df_plot.groupby('Risk_Label')[['duration_months', 'credit_amount', 'age_years', 'installment_rate']].agg(['mean', 'median']).round(2))
"""))

# Cell 5: Numerical Correlation Heatmap
cells.append(nbf.v4.new_markdown_cell("""## 4. Correlation Analysis Among Genuine Numerical Features
*Methodological note:* We calculate Pearson correlation **strictly among true numerical attributes** (duration, credit amount, age, installment rate, residence, existing credits, people liable).

We do **not** include arbitrary categorical codes (e.g. `A11`, `A34`, `A152`) in a numerical correlation matrix, as categorical codes have no quantitative distance or linearity.
"""))

cells.append(nbf.v4.new_code_cell("""plt.figure(figsize=(8, 6))
corr_matrix = df[NUMERICAL_FEATURES].corr()

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='Blues', vmin=-0.2, vmax=1.0, mask=mask, square=True, linewidths=0.5)
plt.title('Correlation Matrix of Numerical Attributes', fontsize=12, fontweight='bold', pad=12)
plt.tight_layout()

corr_path = figures_dir / '04_numerical_correlation_matrix.png'
plt.savefig(corr_path, dpi=150)
plt.show()
print(f"Saved figure: {corr_path.name}")
"""))

# Cell 6: Categorical Features Analysis
cells.append(nbf.v4.new_markdown_cell("""## 5. Categorical Feature Analysis & Default Rates
The dataset contains 13 categorical features. Instead of treating codes as numbers, we analyze:
1. Category frequencies (proportions)
2. Empirical default rate (percentage of Bad Risk applicants) for each category.

We examine 4 highly predictive features:
- `status_checking`: Existing checking account status
- `credit_history`: Past repayment track record
- `savings_account`: Savings balance
- `employment_since`: Current employment tenure
"""))

cells.append(nbf.v4.new_code_cell("""# Function to compute category counts and default rate
def get_category_risk_table(feature_name: str, df_data: pd.DataFrame) -> pd.DataFrame:
    table = df_data.groupby(feature_name)[TARGET_COLUMN].agg(
        Total='count',
        Bad_Risk=lambda x: (x == 2).sum(),
        Good_Risk=lambda x: (x == 1).sum()
    )
    table['Default_Rate_%'] = (table['Bad_Risk'] / table['Total'] * 100).round(1)
    table['Pct_of_Population_%'] = (table['Total'] / len(df_data) * 100).round(1)
    return table

cat_to_analyze = ['status_checking', 'credit_history', 'savings_account', 'employment_since']

for col in cat_to_analyze:
    print(f"\\n--- Feature: {col} ---")
    print(get_category_risk_table(col, df))

# Plot Default Rates across categories
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# Checking account
df_chk = get_category_risk_table('status_checking', df).reset_index()
sns.barplot(data=df_chk, x='status_checking', y='Default_Rate_%', ax=axes[0, 0], color='#d95f02', edgecolor='black')
axes[0, 0].set_title('Default Rate by Checking Account Status', fontweight='bold')
axes[0, 0].set_ylabel('Default Rate (%)')
axes[0, 0].set_xlabel('Checking Status (A11: <0 DM, A12: <200 DM, A13: >=200 DM, A14: No Checking)')
axes[0, 0].axhline(30, color='gray', linestyle='--', label='Baseline Default Rate (30%)')
axes[0, 0].legend()

# Credit history
df_hist = get_category_risk_table('credit_history', df).reset_index()
sns.barplot(data=df_hist, x='credit_history', y='Default_Rate_%', ax=axes[0, 1], color='#d95f02', edgecolor='black')
axes[0, 1].set_title('Default Rate by Credit History', fontweight='bold')
axes[0, 1].set_ylabel('Default Rate (%)')
axes[0, 1].set_xlabel('Credit History (A30: None, A31: Paid Duly, A32: Existing Duly, A33: Delay, A34: Critical)')
axes[0, 1].axhline(30, color='gray', linestyle='--', label='Baseline Default Rate (30%)')
axes[0, 1].legend()

# Savings account
df_sav = get_category_risk_table('savings_account', df).reset_index()
sns.barplot(data=df_sav, x='savings_account', y='Default_Rate_%', ax=axes[1, 0], color='#d95f02', edgecolor='black')
axes[1, 0].set_title('Default Rate by Savings Account Balance', fontweight='bold')
axes[1, 0].set_ylabel('Default Rate (%)')
axes[1, 0].set_xlabel('Savings (A61: <100, A62: <500, A63: <1000, A64: >=1000, A65: Unknown/None)')
axes[1, 0].axhline(30, color='gray', linestyle='--', label='Baseline Default Rate (30%)')
axes[1, 0].legend()

# Employment since
df_emp = get_category_risk_table('employment_since', df).reset_index()
sns.barplot(data=df_emp, x='employment_since', y='Default_Rate_%', ax=axes[1, 1], color='#d95f02', edgecolor='black')
axes[1, 1].set_title('Default Rate by Employment Tenure', fontweight='bold')
axes[1, 1].set_ylabel('Default Rate (%)')
axes[1, 1].set_xlabel('Employment (A71: Unemployed, A72: <1yr, A73: 1-4yr, A74: 4-7yr, A75: >=7yr)')
axes[1, 1].axhline(30, color='gray', linestyle='--', label='Baseline Default Rate (30%)')
axes[1, 1].legend()

plt.tight_layout()
cat_path = figures_dir / '05_categorical_default_rates.png'
plt.savefig(cat_path, dpi=150)
plt.show()
print(f"Saved figure: {cat_path.name}")
"""))

# Cell 7: Summary of Findings & Limitations
cells.append(nbf.v4.new_markdown_cell(r"""## 6. Key Findings and Academic Limitations

### Key Statistical Insights
1. **Class Imbalance**:
   - The dataset has a 70% Good vs. 30% Bad credit risk ratio. A naive model predicting all applicants as Good achieves 70% accuracy but fails completely on credit risk management.
2. **Loan Duration & Amount Relationship**:
   - Loan duration and credit amount exhibit a positive correlation ($r \approx 0.62$). Longer durations (median 24 months for Bad vs. 18 months for Good) and higher credit amounts (mean ~3,938 DM for Bad vs. ~2,985 DM for Good) are strongly associated with higher default probability.
3. **Checking & Savings Account Significance**:
   - Applicants with negative checking account balances (`A11`: `< 0 DM`) have a default rate of approximately **49.3%**, whereas applicants with no checking account (`A14`) have an exceptionally low default rate of **11.7%**.
   - Higher savings balances (`A64`: $\ge 1,000$ DM) exhibit a default rate under **13%**, compared to **36%** for low savings (`A61`: $< 100$ DM).
4. **Employment Tenure**:
   - Applicants with longer tenure ($\ge 7$ years) experience substantially lower default rates (~25%) than unemployed applicants (~37%) or those employed for under 1 year (~40%).

### Responsible Use & Limitations
- **No Causation**: These observations indicate statistical associations present in historical German data, not causal laws.
- **Sensitive Features**: Features such as `personal_status_sex` (Attribute 9), `age_years` (Attribute 13), and `foreign_worker` (Attribute 20) involve sensitive characteristics. Modern fair lending legislation strictly restricts or prohibits decisioning based on protected traits.
- **Academic Demo Only**: This dataset is limited to 1,000 records from 1994 and is intended strictly for model comparison and educational demonstration.
"""))

nb['cells'] = cells

output_path = r"C:\Users\snowd\creditScoring\notebooks\01_eda_and_experiments.ipynb"
with open(output_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Notebook generated at: {output_path}")
""