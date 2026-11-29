"""Evaluation and cost metrics module for Credit Scoring ML Project (Phase 6).

Implements:
1. Metric calculations treating Bad Risk (1) as the positive class:
   - Precision
   - Recall
   - F1-Score
   - ROC-AUC
   - Confusion Matrix (TN, FP, FN, TP)
2. Asymmetric financial cost calculation:
   - Total Cost = 5 * FN + 1 * FP
   - Average Cost per applicant = Total Cost / N
3. Threshold sweep analysis on out-of-fold cross-validation predictions.
"""

from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

COST_FN = 5
COST_FP = 1


def compute_cost(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate the official asymmetric financial/operational cost.

    Cost Matrix:
      - False Negative (predict Good when actual is Bad): Cost = 5
      - False Positive (predict Bad when actual is Good): Cost = 1
      - True Positive, True Negative: Cost = 0

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0=Good, 1=Bad Risk).
    y_pred : np.ndarray
        Predicted binary labels (0=Good, 1=Bad Risk).

    Returns
    -------
    Dict[str, float]
        Dictionary with 'total_cost', 'avg_cost', 'fn_count', 'fp_count', 'tn_count', 'tp_count'.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = (COST_FN * fn) + (COST_FP * fp)
    n = len(y_true)
    avg_cost = total_cost / n if n > 0 else 0.0

    return {
        "total_cost": float(total_cost),
        "avg_cost": float(avg_cost),
        "fn_count": int(fn),
        "fp_count": int(fp),
        "tn_count": int(tn),
        "tp_count": int(tp),
    }


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """Calculate complete classification and cost metrics treating 1 (Bad Risk) as positive class.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels (0=Good, 1=Bad).
    y_pred : np.ndarray
        Predicted binary labels (0 or 1).
    y_proba : np.ndarray
        Predicted probabilities for class 1 (Bad Risk).

    Returns
    -------
    Dict[str, Any]
        Dictionary of all performance and cost metrics.
    """
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    auc = roc_auc_score(y_true, y_proba)
    cost_info = compute_cost(y_true, y_pred)
    acc = float((y_true == y_pred).mean())

    return {
        "accuracy": acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        **cost_info,
    }


def evaluate_threshold_sweep(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Evaluate performance and asymmetric costs across decision thresholds.

    Parameters
    ----------
    y_true : np.ndarray
        True binary labels.
    y_proba : np.ndarray
        Predicted probability of positive class (Bad Risk).
    thresholds : Optional[List[float]]
        List of decision thresholds to evaluate. Defaults to 0.10 through 0.90 in steps of 0.05.

    Returns
    -------
    pd.DataFrame
        DataFrame summarizing threshold, precision, recall, f1, total_cost, avg_cost, fp, fn.
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.10, 0.95, 0.05)]

    results = []
    for thresh in thresholds:
        y_pred = (y_proba >= thresh).astype(int)
        metrics = compute_all_metrics(y_true, y_pred, y_proba)
        metrics["threshold"] = thresh
        results.append(metrics)

    df_sweep = pd.DataFrame(results)
    # Reorder columns for readability
    cols = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "total_cost",
        "avg_cost",
        "fn_count",
        "fp_count",
        "tp_count",
        "tn_count",
    ]
    return df_sweep[cols]
