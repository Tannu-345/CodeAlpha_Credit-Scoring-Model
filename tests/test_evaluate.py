"""Unit tests for Phase 6: Evaluation and Cost Metrics."""

import pytest
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.evaluate import (
    compute_cost,
    compute_all_metrics,
    evaluate_threshold_sweep,
    COST_FN,
    COST_FP,
)


def test_compute_cost_formula():
    """Verify that compute_cost strictly calculates Total Cost = 5*FN + 1*FP."""
    # Synthetic ground truth and predictions
    # y_true: 4 samples [0, 0, 1, 1]
    # y_pred: 4 samples [0, 1, 0, 1]
    # TN=1, FP=1, FN=1, TP=1
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])

    cost_dict = compute_cost(y_true, y_pred)

    assert cost_dict["fn_count"] == 1
    assert cost_dict["fp_count"] == 1
    assert cost_dict["tn_count"] == 1
    assert cost_dict["tp_count"] == 1

    expected_total = (5 * 1) + (1 * 1)  # 6
    expected_avg = 6.0 / 4.0  # 1.5

    assert cost_dict["total_cost"] == expected_total
    assert cost_dict["avg_cost"] == expected_avg


def test_zero_errors_cost():
    """Verify that perfect predictions yield 0 cost."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])

    cost_dict = compute_cost(y_true, y_pred)
    assert cost_dict["total_cost"] == 0.0
    assert cost_dict["avg_cost"] == 0.0
    assert cost_dict["fn_count"] == 0
    assert cost_dict["fp_count"] == 0


def test_predict_all_zeros_cost():
    """Verify cost when predicting all applicants as Good (0) -> All Bad (1) become FN."""
    # 70 Good (0), 30 Bad (1)
    y_true = np.array([0] * 70 + [1] * 30)
    y_pred = np.array([0] * 100)

    cost_dict = compute_cost(y_true, y_pred)
    # FN = 30, FP = 0 -> Total Cost = 30 * 5 = 150
    assert cost_dict["fn_count"] == 30
    assert cost_dict["fp_count"] == 0
    assert cost_dict["total_cost"] == 150.0
    assert cost_dict["avg_cost"] == 1.5


def test_compute_all_metrics_output():
    """Verify compute_all_metrics returns precision, recall, f1, auc, and cost for class 1."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.6, 0.4, 0.9])

    metrics = compute_all_metrics(y_true, y_pred, y_proba)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert "total_cost" in metrics
    assert "avg_cost" in metrics

    # Precision for class 1: TP/(TP+FP) = 1/(1+1) = 0.5
    assert metrics["precision"] == 0.5
    # Recall for class 1: TP/(TP+FN) = 1/(1+1) = 0.5
    assert metrics["recall"] == 0.5


def test_evaluate_threshold_sweep():
    """Verify evaluate_threshold_sweep sweeps thresholds and monotonic recall."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])

    df_sweep = evaluate_threshold_sweep(y_true, y_proba, thresholds=[0.25, 0.50, 0.75])

    assert len(df_sweep) == 3
    assert "threshold" in df_sweep.columns
    assert "total_cost" in df_sweep.columns

    # Lower threshold predicts more positive -> recall should be higher or equal
    rec_low = df_sweep.loc[df_sweep["threshold"] == 0.25, "recall"].values[0]
    rec_high = df_sweep.loc[df_sweep["threshold"] == 0.75, "recall"].values[0]
    assert rec_low >= rec_high
