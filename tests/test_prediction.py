"""Unit tests for Phase 7: Prediction Pipeline, Schema Validation, and Threshold Handling."""

import pytest
import numpy as np
import pandas as pd

from src.predict import (
    load_model_bundle,
    validate_input_dict,
    predict_applicant,
    VALID_CATEGORIES,
    NUMERICAL_RANGES,
)


@pytest.fixture
def valid_sample_payload():
    """Return a valid, realistic applicant payload matching official schema."""
    return {
        "status_checking": "A12",
        "duration_months": 24,
        "credit_history": "A32",
        "purpose": "A40",
        "credit_amount": 2500,
        "savings_account": "A61",
        "employment_since": "A73",
        "installment_rate": 3,
        "personal_status_sex": "A93",
        "other_debtors": "A101",
        "residence_since": 2,
        "property": "A123",
        "age_years": 30,
        "other_installment_plans": "A143",
        "housing": "A152",
        "existing_credits": 1,
        "job": "A173",
        "people_liable": 1,
        "telephone": "A191",
        "foreign_worker": "A201",
    }


def test_load_model_bundle_structure():
    """Verify that model bundle contains pipeline, metadata, and default threshold."""
    bundle = load_model_bundle()
    assert isinstance(bundle, dict)
    assert "pipeline" in bundle
    assert "selected_threshold" in bundle
    assert "model_name" in bundle
    assert bundle["selected_threshold"] == 0.25
    assert hasattr(bundle["pipeline"], "predict_proba")


def test_validate_input_dict_valid(valid_sample_payload):
    """Test that a fully compliant payload passes validation."""
    is_valid, err = validate_input_dict(valid_sample_payload)
    assert is_valid is True
    assert err is None


def test_validate_input_dict_missing_field(valid_sample_payload):
    """Test that missing required fields are caught."""
    bad_payload = valid_sample_payload.copy()
    del bad_payload["credit_amount"]

    is_valid, err = validate_input_dict(bad_payload)
    assert is_valid is False
    assert "Missing required fields" in err


def test_validate_input_dict_invalid_category(valid_sample_payload):
    """Test that arbitrary non-existent categories are rejected."""
    bad_payload = valid_sample_payload.copy()
    bad_payload["status_checking"] = "A999_INVALID"

    is_valid, err = validate_input_dict(bad_payload)
    assert is_valid is False
    assert "invalid category" in err


def test_validate_input_dict_out_of_range_numerical(valid_sample_payload):
    """Test that out-of-range numerical values are flagged."""
    bad_payload = valid_sample_payload.copy()
    bad_payload["duration_months"] = -5

    is_valid, err = validate_input_dict(bad_payload)
    assert is_valid is False
    assert "outside allowed range" in err


def test_predict_applicant_output_structure(valid_sample_payload):
    """Test that prediction returns expected risk labels, probabilities, and threshold."""
    result = predict_applicant(valid_sample_payload)

    assert "risk_code" in result
    assert result["risk_code"] in {0, 1}
    assert "risk_label" in result
    assert "p_bad" in result
    assert "p_good" in result
    assert 0.0 <= result["p_bad"] <= 1.0
    assert 0.0 <= result["p_good"] <= 1.0
    assert np.isclose(result["p_bad"] + result["p_good"], 1.0)
    assert result["threshold_used"] == 0.25


def test_predict_applicant_dynamic_threshold_switching(valid_sample_payload):
    """Verify that changing threshold dynamically alters classification without retraining."""
    bundle = load_model_bundle()
    # Score payload
    base_result = predict_applicant(valid_sample_payload, bundle=bundle)
    p_bad = base_result["p_bad"]

    # If threshold is higher than p_bad -> risk_code must be 0 (Good)
    high_thresh = min(0.99, p_bad + 0.10)
    res_high = predict_applicant(valid_sample_payload, threshold=high_thresh, bundle=bundle)
    assert res_high["risk_code"] == 0
    assert res_high["risk_label"] == "Good Risk (Low Risk)"

    # If threshold is lower than p_bad -> risk_code must be 1 (Bad)
    low_thresh = max(0.01, p_bad - 0.10)
    res_low = predict_applicant(valid_sample_payload, threshold=low_thresh, bundle=bundle)
    assert res_low["risk_code"] == 1
    assert res_low["risk_label"] == "Bad Risk (High Risk)"
