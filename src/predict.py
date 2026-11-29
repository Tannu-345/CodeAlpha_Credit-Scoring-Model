"""Inference and model artifact loader utility for Credit Scoring ML Project.

Handles:
- Loading saved model pipeline and threshold metadata from models/credit_scoring_pipeline.joblib
- Input schema validation (types, ranges, categories)
- Risk category prediction and probability scoring
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
import joblib

from src.data_loader import NUMERICAL_FEATURES, CATEGORICAL_FEATURES

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "credit_scoring_pipeline.joblib"

# Documented valid categories from german.doc / data_dictionary.md
VALID_CATEGORIES = {
    "status_checking": {
        "A11": "< 0 DM (negative / overdrawn balance)",
        "A12": "0 <= ... < 200 DM",
        "A13": ">= 200 DM / salary assignments for >= 1 year",
        "A14": "No checking account",
    },
    "credit_history": {
        "A30": "No credits taken / all paid back duly",
        "A31": "All credits at this bank paid back duly",
        "A32": "Existing credits paid back duly till now",
        "A33": "Delay in paying off in the past",
        "A34": "Critical account / other credits existing elsewhere",
    },
    "purpose": {
        "A40": "New car",
        "A41": "Used car",
        "A42": "Furniture / equipment",
        "A43": "Radio / television",
        "A44": "Domestic appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    },
    "savings_account": {
        "A61": "< 100 DM",
        "A62": "100 <= ... < 500 DM",
        "A63": "500 <= ... < 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / no savings account",
    },
    "employment_since": {
        "A71": "Unemployed",
        "A72": "< 1 year",
        "A73": "1 <= ... < 4 years",
        "A74": "4 <= ... < 7 years",
        "A75": ">= 7 years",
    },
    "personal_status_sex": {
        "A91": "Male : divorced / separated",
        "A92": "Female : divorced / separated / married",
        "A93": "Male : single",
        "A94": "Male : married / widowed",
        "A95": "Female : single",
    },
    "other_debtors": {
        "A101": "None",
        "A102": "Co-applicant",
        "A103": "Guarantor",
    },
    "property": {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other property",
        "A124": "Unknown / no property",
    },
    "other_installment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing": {
        "A151": "Rent",
        "A152": "Own",
        "A153": "For free",
    },
    "job": {
        "A171": "Unemployed / unskilled - non-resident",
        "A172": "Unskilled - resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified employee",
    },
    "telephone": {
        "A191": "None",
        "A192": "Yes, registered under customer name",
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No",
    },
}

# Empirical range constraints for numerical attributes
NUMERICAL_RANGES = {
    "duration_months": (1, 120),  # dataset: 4 to 72
    "credit_amount": (100, 50000),  # dataset: 250 to 18424
    "installment_rate": (1, 4),  # dataset: 1 to 4
    "residence_since": (1, 4),  # dataset: 1 to 4
    "age_years": (18, 100),  # dataset: 19 to 75
    "existing_credits": (1, 10),  # dataset: 1 to 4
    "people_liable": (1, 10),  # dataset: 1 to 2
}


def load_model_bundle(model_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load model artifact bundle and return pipeline and metadata.

    Parameters
    ----------
    model_path : Optional[Path]
        Custom path to model artifact. Defaults to models/credit_scoring_pipeline.joblib.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing 'pipeline', 'selected_threshold', 'model_name', 'best_params'.
    """
    path = model_path if model_path is not None else DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("Invalid artifact format: expected dictionary containing 'pipeline' key.")
    return bundle


def validate_input_dict(input_data: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """Validate a single applicant feature dictionary against schema and boundaries.

    Parameters
    ----------
    input_data : Dict[str, Any]
        Dictionary with 20 features.

    Returns
    -------
    Tuple[bool, Optional[str]]
        (is_valid, error_message)
    """
    # 1. Check for missing keys
    missing_num = [k for k in NUMERICAL_FEATURES if k not in input_data]
    missing_cat = [k for k in CATEGORICAL_FEATURES if k not in input_data]
    if missing_num or missing_cat:
        return False, f"Missing required fields: {missing_num + missing_cat}"

    # 2. Check numerical ranges
    for col, (min_val, max_val) in NUMERICAL_RANGES.items():
        val = input_data[col]
        try:
            val_float = float(val)
        except (ValueError, TypeError):
            return False, f"Feature '{col}' must be a numerical value, got: {val}"
        if not (min_val <= val_float <= max_val):
            return False, f"Feature '{col}' value {val_float} is outside allowed range [{min_val}, {max_val}]."

    # 3. Check categorical values
    for col, valid_dict in VALID_CATEGORIES.items():
        val = str(input_data[col])
        if val not in valid_dict:
            return False, f"Feature '{col}' has invalid category '{val}'. Valid options: {list(valid_dict.keys())}"

    return True, None


def predict_applicant(
    input_data: Dict[str, Any],
    threshold: Optional[float] = None,
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score a single applicant dictionary and return predicted category and probabilities.

    Parameters
    ----------
    input_data : Dict[str, Any]
        Applicant input features dictionary.
    threshold : Optional[float]
        Operating threshold. If None, uses threshold from artifact bundle (default 0.25).
    bundle : Optional[Dict[str, Any]]
        Loaded model bundle. If None, loads from disk.

    Returns
    -------
    Dict[str, Any]
        Prediction results including risk_label, risk_code, p_bad, p_good, threshold_used.
    """
    is_valid, err = validate_input_dict(input_data)
    if not is_valid:
        raise ValueError(f"Input validation error: {err}")

    if bundle is None:
        bundle = load_model_bundle()

    pipeline = bundle["pipeline"]
    operating_threshold = threshold if threshold is not None else bundle.get("selected_threshold", 0.25)

    df_sample = pd.DataFrame([input_data])
    proba = pipeline.predict_proba(df_sample)[0]
    p_good = float(proba[0])
    p_bad = float(proba[1])

    risk_code = 1 if p_bad >= operating_threshold else 0
    risk_label = "Bad Risk (High Risk)" if risk_code == 1 else "Good Risk (Low Risk)"

    return {
        "risk_code": risk_code,
        "risk_label": risk_label,
        "p_bad": p_bad,
        "p_good": p_good,
        "threshold_used": float(operating_threshold),
        "model_name": bundle.get("model_name", "tuned_random_forest"),
    }
