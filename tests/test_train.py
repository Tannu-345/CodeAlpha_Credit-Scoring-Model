"""Unit tests for Phase 5: Model Training."""

import pytest
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.data_loader import load_raw_dataset
from src.preprocessing import split_data
from src.train import (
    get_model_definitions,
    build_training_pipeline,
    train_models,
    run_training_workflow,
    RANDOM_STATE,
)


@pytest.fixture
def split_datasets():
    """Load and split dataset fixture."""
    df = load_raw_dataset()
    return split_data(df, test_size=0.20, random_state=RANDOM_STATE)


def test_model_definitions():
    """Verify that all three required algorithms are defined with correct types and seeds."""
    models = get_model_definitions(random_state=42)
    assert set(models.keys()) == {"logistic_regression", "decision_tree", "random_forest"}
    assert isinstance(models["logistic_regression"], LogisticRegression)
    assert isinstance(models["decision_tree"], DecisionTreeClassifier)
    assert isinstance(models["random_forest"], RandomForestClassifier)

    for clf in models.values():
        assert clf.random_state == 42


def test_pipeline_structure():
    """Verify that build_training_pipeline encapsulates preprocessing and classifier correctly."""
    clf = DecisionTreeClassifier(random_state=42)
    pipe = build_training_pipeline(clf)

    assert isinstance(pipe, Pipeline)
    assert "preprocessor" in pipe.named_steps
    assert "classifier" in pipe.named_steps
    assert pipe.named_steps["classifier"] is clf


def test_train_models_fit_and_prediction(split_datasets):
    """Verify that all three pipelines fit strictly on training data and generate valid binary predictions."""
    X_train, X_test, y_train, y_test = split_datasets
    pipelines = train_models(X_train, y_train, random_state=42)

    assert len(pipelines) == 3

    for name, pipe in pipelines.items():
        # Preprocessor step must be fitted
        assert hasattr(pipe.named_steps["preprocessor"], "transformers_"), f"{name} preprocessor not fitted"
        # Classifier step must be fitted
        clf = pipe.named_steps["classifier"]
        assert hasattr(clf, "classes_"), f"{name} classifier not fitted"
        assert list(clf.classes_) == [0, 1], f"{name} classes must be [0, 1]"

        # Check prediction generation on test set
        preds = pipe.predict(X_test)
        assert len(preds) == len(X_test)
        assert set(np.unique(preds)).issubset({0, 1}), f"{name} predictions must be in {0, 1}"

        # Check probability output
        proba = pipe.predict_proba(X_test)
        assert proba.shape == (len(X_test), 2)
        assert np.allclose(proba.sum(axis=1), 1.0), f"{name} probabilities must sum to 1"


def test_run_training_workflow_end_to_end():
    """Test full training workflow execution and sample partition consistency."""
    pipelines, X_train, X_test, y_train, y_test = run_training_workflow()
    assert len(pipelines) == 3
    assert len(X_train) == 800
    assert len(X_test) == 200
    assert len(y_train) == 800
    assert len(y_test) == 200
