"""Data preprocessing and transformation pipeline for Credit Scoring ML Project.

This module provides:
1. Target encoding: converting original credit_risk (1=Good, 2=Bad) -> (0=Good, 1=Bad Risk).
2. Reproducible, stratified train/test split.
3. Preprocessing ColumnTransformer:
   - Numerical attributes: StandardScaler (with optional SimpleImputer).
   - Categorical attributes: OneHotEncoder(handle_unknown='ignore', sparse_output=False).
"""

from typing import Tuple, List, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.data_loader import (
    load_raw_dataset,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
)

# Standardized target mapping per project specification:
# Original coding in german.doc: 1 = Good, 2 = Bad
# Standard ML binary coding: 0 = Good (Negative Class), 1 = Bad Risk (Positive Class)
TARGET_MAPPING = {1: 0, 2: 1}
REVERSE_TARGET_MAPPING = {0: 1, 1: 2}
TARGET_NAME = "credit_risk_binary"


def encode_target(y_series: pd.Series) -> pd.Series:
    """Map target from {1: Good, 2: Bad} to {0: Good, 1: Bad Risk}.

    Parameters
    ----------
    y_series : pd.Series
        Raw target column.

    Returns
    -------
    pd.Series
        Binary integer series (0 or 1).
    """
    if not set(y_series.unique()).issubset({1, 2}):
        raise ValueError(f"Unexpected values in target series: {y_series.unique()}")
    return y_series.map(TARGET_MAPPING).astype(int)


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a reproducible, stratified train/test split.

    Ensures that the target column is removed from feature matrices X_train and X_test,
    and preserves class distribution proportions across splits.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset containing features and target.
    test_size : float, default=0.20
        Fraction of data to allocate to test set.
    random_state : int, default=42
        Fixed random seed for reproducibility.

    Returns
    -------
    X_train : pd.DataFrame
        Training features (800 rows if df has 1000 rows).
    X_test : pd.DataFrame
        Test features (200 rows if df has 1000 rows).
    y_train : pd.Series
        Training target labels (0 or 1).
    y_test : pd.Series
        Test target labels (0 or 1).
    """
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' not found in dataframe.")

    X = df.drop(columns=[TARGET_COLUMN]).copy()
    y = encode_target(df[TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def build_preprocessor(
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Construct an unfitted Scikit-learn ColumnTransformer for numerical and categorical features.

    Numerical pipeline:
      - Median imputation (safeguard against future missing values).
      - StandardScaler (mean=0, variance=1) for linear/distance models.

    Categorical pipeline:
      - Most frequent imputation (safeguard against missing values).
      - OneHotEncoder with handle_unknown='ignore' to gracefully handle unseen categories at inference.

    Parameters
    ----------
    numerical_cols : Optional[List[str]]
        List of numerical feature names. Defaults to NUMERICAL_FEATURES.
    categorical_cols : Optional[List[str]]
        List of categorical feature names. Defaults to CATEGORICAL_FEATURES.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer ready to fit on training data only.
    """
    num_cols = numerical_cols if numerical_cols is not None else NUMERICAL_FEATURES
    cat_cols = categorical_cols if categorical_cols is not None else CATEGORICAL_FEATURES

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Retrieve post-transformation feature names from a fitted ColumnTransformer.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Fitted ColumnTransformer.

    Returns
    -------
    List[str]
        List of generated feature names.
    """
    if not hasattr(preprocessor, "get_feature_names_out"):
        raise AttributeError("Preprocessor has not been fitted yet.")
    return list(preprocessor.get_feature_names_out())
