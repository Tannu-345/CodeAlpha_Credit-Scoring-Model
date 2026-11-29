"""Data loading and verification utility for UCI Statlog German Credit Data."""

import os
from pathlib import Path
from typing import Optional
import pandas as pd

# Canonical column names mapped from official documentation german.doc
COLUMN_NAMES = [
    "status_checking",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property",
    "age_years",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
    "credit_risk",
]

NUMERICAL_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age_years",
    "existing_credits",
    "people_liable",
]

CATEGORICAL_FEATURES = [
    "status_checking",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_since",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

TARGET_COLUMN = "credit_risk"


def get_raw_data_path() -> Path:
    """Return absolute path to raw german.data file."""
    base_dir = Path(__file__).resolve().parent.parent
    return base_dir / "data" / "raw" / "german.data"


def load_raw_dataset(filepath: Optional[str] = None) -> pd.DataFrame:
    """Load the raw UCI German Credit dataset with documented column headers.

    Parameters
    ----------
    filepath : Optional[str]
        Path to german.data. If None, default project path is used.

    Returns
    -------
    pd.DataFrame
        DataFrame with 1,000 rows and 21 documented columns.
    """
    path = Path(filepath) if filepath else get_raw_data_path()
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset file not found at: {path}")

    df = pd.read_csv(path, sep=r"\s+", names=COLUMN_NAMES)
    return df
