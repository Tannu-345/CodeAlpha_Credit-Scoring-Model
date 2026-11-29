"""Documentation on feature engineering rationale for Credit Scoring ML Project.

Per project brief Section 5.4:
"Create meaningful, justified derived features only when the required source fields exist.
Document formulas and avoid target leakage."

Evaluation of Potential Derived Features:
1. Debt-to-Income / Income Ratios:
   - In the German Credit dataset, raw personal income is NOT provided as an absolute monetary amount.
   - Attribute 8 is 'installment_rate' (already expressed as percentage of disposable income: 1, 2, 3, 4%).
   - Creating an artificial income ratio without actual income data would constitute fabrication or arbitrary noise.
2. Monthly Payment / Installment Burden:
   - 'credit_amount' / 'duration_months' represents average monthly principal repayment burden (in DM/month).
   - However, since tree algorithms (Decision Tree, Random Forest) natively capture non-linear interactions
     between 'credit_amount' and 'duration_months', and linear models can suffer from collinearity if
     both ratio and base terms are present without regularisation, this feature is kept optional and documented.

Conclusion for Phase 4 Baseline:
- The 20 documented original attributes from the official UCI repository provide complete coverage.
- To prevent target leakage and preserve methodological rigor, no ad-hoc derived features are forced
  into the primary pipeline without verified empirical justification.
"""

from typing import Optional
import pandas as pd


def compute_monthly_installment_burden(df: pd.DataFrame) -> pd.Series:
    """Compute monthly repayment-burden proxy: credit_amount / duration_months.

    Formula: credit_amount / duration_months (DM per month)
    Rationale: Serves as a monthly repayment-burden proxy capturing the nominal monthly
    cash outflow required to amortize the loan, not an exact installment amount (as interest,
    fees, and installment structures are not detailed).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'credit_amount' and 'duration_months'.

    Returns
    -------
    pd.Series
        Monthly repayment-burden proxy series in DM/month.
    """
    if "credit_amount" not in df.columns or "duration_months" not in df.columns:
        raise KeyError("Required columns 'credit_amount' or 'duration_months' missing.")
    return df["credit_amount"] / df["duration_months"].clip(lower=1)
