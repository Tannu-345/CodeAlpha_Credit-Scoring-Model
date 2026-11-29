"""Unit tests for Phase 4: Preprocessing and Feature Engineering."""

import pytest
import numpy as np
import pandas as pd

from src.data_loader import load_raw_dataset, TARGET_COLUMN
from src.preprocessing import (
    encode_target,
    split_data,
    build_preprocessor,
    get_feature_names,
    TARGET_MAPPING,
)
from src.features import compute_monthly_installment_burden


@pytest.fixture
def raw_data():
    """Load raw dataset fixture."""
    return load_raw_dataset()


def test_target_mapping(raw_data):
    """Test that target is strictly converted to 0 = Good and 1 = Bad Risk."""
    y = encode_target(raw_data[TARGET_COLUMN])

    assert set(y.unique()) == {0, 1}, "Target must contain only {0, 1}"
    # Verify counts match official distribution: 700 Good (0), 300 Bad (1)
    assert (y == 0).sum() == 700, "Good risk count must be 700"
    assert (y == 1).sum() == 300, "Bad risk count must be 300"
    # Verify mappings
    original = raw_data[TARGET_COLUMN]
    for orig_val, expected_val in TARGET_MAPPING.items():
        sample_indices = original[original == orig_val].index
        assert (y.loc[sample_indices] == expected_val).all()


def test_stratified_split_separation_and_shapes(raw_data):
    """Test train/test split proportions, stratification, and absence of target in features."""
    X_train, X_test, y_train, y_test = split_data(raw_data, test_size=0.20, random_state=42)

    # Check row counts
    assert len(X_train) == 800, "Training set must have 800 samples (80%)"
    assert len(X_test) == 200, "Test set must have 200 samples (20%)"
    assert len(y_train) == 800
    assert len(y_test) == 200

    # Ensure target column is NOT in features (leakage prevention)
    assert TARGET_COLUMN not in X_train.columns, "Target column must not be in X_train"
    assert TARGET_COLUMN not in X_test.columns, "Target column must not be in X_test"
    assert X_train.shape[1] == 20, "X_train must have exactly 20 features"
    assert X_test.shape[1] == 20, "X_test must have exactly 20 features"

    # Verify stratification (class proportions maintained)
    train_bad_ratio = (y_train == 1).mean()
    test_bad_ratio = (y_test == 1).mean()
    overall_bad_ratio = (raw_data[TARGET_COLUMN] == 2).mean()

    assert np.isclose(train_bad_ratio, overall_bad_ratio, atol=0.01), "Train split must preserve class ratio"
    assert np.isclose(test_bad_ratio, overall_bad_ratio, atol=0.01), "Test split must preserve class ratio"
    assert (y_train == 1).sum() == 240, "Train should have exactly 240 Bad risks (30% of 800)"
    assert (y_test == 1).sum() == 60, "Test should have exactly 60 Bad risks (30% of 200)"


def test_preprocessor_training_fit_only(raw_data):
    """Test that preprocessor fits only on training data and transforms test data without leakage."""
    X_train, X_test, y_train, y_test = split_data(raw_data, test_size=0.20, random_state=42)

    preprocessor = build_preprocessor()

    # Fit transformer ONLY on training features
    X_train_trans = preprocessor.fit_transform(X_train)

    # Ensure transformer is fitted
    feature_names = get_feature_names(preprocessor)
    assert len(feature_names) > 0, "Feature names out must not be empty"

    # Transform test set with training-fitted transformer (no refitting)
    X_test_trans = preprocessor.transform(X_test)

    assert X_train_trans.shape[0] == 800
    assert X_test_trans.shape[0] == 200
    assert X_train_trans.shape[1] == X_test_trans.shape[1], "Transformed feature count must match"

    # Ensure no NaN values remain
    assert not np.isnan(X_train_trans).any(), "Transformed training data must not have NaNs"
    assert not np.isnan(X_test_trans).any(), "Transformed test data must not have NaNs"

    # Verify standard scaler property on training numerical columns: mean ~ 0, std ~ 1
    # First 7 columns correspond to numerical features
    num_means = X_train_trans[:, :7].mean(axis=0)
    num_stds = X_train_trans[:, :7].std(axis=0)
    assert np.allclose(num_means, 0.0, atol=1e-7), "Training numerical means must be 0 after scaling"
    assert np.allclose(num_stds, 1.0, atol=1e-7), "Training numerical std must be 1 after scaling"


def test_handle_unseen_categorical_levels(raw_data):
    """Test that OneHotEncoder safely handles unknown/unseen category levels at test time without crashing."""
    X_train, X_test, y_train, y_test = split_data(raw_data, test_size=0.20, random_state=42)

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    # Create artificial test sample with completely unknown category values
    unseen_sample = X_test.iloc[[0]].copy()
    unseen_sample.loc[unseen_sample.index[0], "status_checking"] = "UNKNOWN_CATEGORY_XYZ"
    unseen_sample.loc[unseen_sample.index[0], "purpose"] = "UNKNOWN_PURPOSE_123"

    # Should transform cleanly without throwing an exception, encoding unseen as all zeros
    transformed = preprocessor.transform(unseen_sample)
    assert transformed.shape == (1, X_train_trans_dim := preprocessor.transform(X_test).shape[1])
    assert not np.isnan(transformed).any()


def test_features_installment_burden(raw_data):
    """Test the optional monthly installment burden calculation."""
    burden = compute_monthly_installment_burden(raw_data)
    assert len(burden) == len(raw_data)
    assert (burden > 0).all()
    # Check manual calculation on first row
    first_amount = raw_data.loc[0, "credit_amount"]
    first_duration = raw_data.loc[0, "duration_months"]
    expected = first_amount / first_duration
    assert np.isclose(burden.iloc[0], expected)
