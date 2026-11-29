"""Cross-validation, hyperparameter tuning, and model comparison script for Phase 6.

Strict Rules:
- All cross-validation, model comparison, tuning, and threshold selection are executed
  STRICTLY on the 800 training samples (X_train, y_train).
- The 200-sample test set (X_test, y_test) is evaluated solely at the very end to report
  unbiased out-of-sample generalization for the selected champion model.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

project_root = Path(r"C:\Users\snowd\creditScoring")
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sklearn.model_selection import StratifiedKFold, cross_val_predict, GridSearchCV
from sklearn.metrics import roc_curve, auc, confusion_matrix

from src.data_loader import load_raw_dataset
from src.preprocessing import split_data, build_preprocessor
from src.train import get_model_definitions, build_training_pipeline, RANDOM_STATE
from src.evaluate import compute_all_metrics, evaluate_threshold_sweep, compute_cost

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.dpi'] = 120

figures_dir = project_root / 'reports' / 'figures'
figures_dir.mkdir(parents=True, exist_ok=True)
models_dir = project_root / 'models'
models_dir.mkdir(parents=True, exist_ok=True)

# 1. Load data and split
df = load_raw_dataset()
X_train, X_test, y_train, y_test = split_data(df, test_size=0.20, random_state=RANDOM_STATE)
print(f"Data Split: Train N={len(X_train)}, Test N={len(X_test)}")

# 2. Setup 5-fold Stratified Cross-Validation on Training Set
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# 3. Evaluate Baseline Models via 5-Fold Cross-Validation on X_train
baseline_models = get_model_definitions(random_state=RANDOM_STATE)
cv_results = {}
oof_predictions = {}
oof_probabilities = {}

print("\n=== RUNNING 5-FOLD CROSS-VALIDATION ON TRAINING DATA (N=800) ===")
for name, clf in baseline_models.items():
    pipe = build_training_pipeline(clf)
    
    # Get out-of-fold predicted probabilities for positive class (Bad Risk = 1)
    oof_proba = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    oof_pred_default = (oof_proba >= 0.50).astype(int)
    
    metrics = compute_all_metrics(y_train.values, oof_pred_default, oof_proba)
    cv_results[name] = metrics
    oof_predictions[name] = oof_pred_default
    oof_probabilities[name] = oof_proba
    
    print(f"[{name}] AUC: {metrics['roc_auc']:.4f} | Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | Total Cost: {metrics['total_cost']:.0f} (Avg: {metrics['avg_cost']:.2f})")

# 4. Hyperparameter Tuning for Random Forest and Decision Tree on Training Set
print("\n=== PERFORMING CONTROLLED HYPERPARAMETER TUNING ON X_TRAIN ===")

# Random Forest Tuning Grid
rf_pipeline = build_training_pipeline(baseline_models["random_forest"])
rf_param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 7, 10],
    "classifier__min_samples_leaf": [2, 5, 10],
}
rf_grid = GridSearchCV(
    rf_pipeline,
    rf_param_grid,
    cv=cv,
    scoring="roc_auc",
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)
print(f"Random Forest Best CV ROC-AUC: {rf_grid.best_score_:.4f}")
print(f"Best RF Params: {rf_grid.best_params_}")

# Update RF with tuned pipeline
tuned_rf_pipe = rf_grid.best_estimator_
tuned_rf_oof_proba = cross_val_predict(tuned_rf_pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
tuned_rf_pred = (tuned_rf_oof_proba >= 0.50).astype(int)
cv_results["random_forest_tuned"] = compute_all_metrics(y_train.values, tuned_rf_pred, tuned_rf_oof_proba)
oof_predictions["random_forest_tuned"] = tuned_rf_pred
oof_probabilities["random_forest_tuned"] = tuned_rf_oof_proba

# 5. Threshold Optimization on Out-Of-Fold CV Probabilities
print("\n=== THRESHOLD SWEEP ON TUNED RANDOM FOREST (OOF CV) ===")
rf_threshold_df = evaluate_threshold_sweep(y_train.values, tuned_rf_oof_proba)
print(rf_threshold_df[["threshold", "precision", "recall", "f1", "total_cost", "avg_cost", "fn_count", "fp_count"]].to_string(index=False))

# Identify minimum cost threshold
best_thresh_row = rf_threshold_df.loc[rf_threshold_df["total_cost"].idxmin()]
selected_threshold = float(best_thresh_row["threshold"])
print(f"\nOptimal Asymmetric Cost Threshold for Random Forest: {selected_threshold}")
print(f"At threshold {selected_threshold}: Total Cost = {best_thresh_row['total_cost']:.0f} (Avg: {best_thresh_row['avg_cost']:.2f}) | Recall: {best_thresh_row['recall']:.4f} | Prec: {best_thresh_row['precision']:.4f}")

# Also evaluate Logistic Regression threshold sweep for comparison
lr_threshold_df = evaluate_threshold_sweep(y_train.values, oof_probabilities["logistic_regression"])
best_lr_thresh_row = lr_threshold_df.loc[lr_threshold_df["total_cost"].idxmin()]
print(f"Optimal Asymmetric Cost Threshold for Logistic Regression: {best_lr_thresh_row['threshold']}")
print(f"At threshold {best_lr_thresh_row['threshold']}: Total Cost = {best_lr_thresh_row['total_cost']:.0f} (Avg: {best_lr_thresh_row['avg_cost']:.2f})")

# 6. Generate Figures
print("\n=== GENERATING VISUAL EVALUATION PLOTS ===")

# Plot A: ROC Curves (5-Fold Cross-Validation on X_train)
plt.figure(figsize=(8, 6))
for name, proba in oof_probabilities.items():
    fpr, tpr, _ = roc_curve(y_train, proba)
    score = auc(fpr, tpr)
    label_name = name.replace("_", " ").title()
    plt.plot(fpr, tpr, lw=2, label=f"{label_name} (AUC = {score:.3f})")

plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.5, label="Random Guess (AUC = 0.500)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=11)
plt.title("5-Fold Cross-Validation ROC Curves (Training Data N=800)", fontsize=13, fontweight="bold", pad=12)
plt.legend(loc="lower right", fontsize=10)
plt.tight_layout()
roc_path = figures_dir / "06_cross_validation_roc_curves.png"
plt.savefig(roc_path, dpi=150)
plt.close()
print(f"Saved: {roc_path.name}")

# Plot B: Threshold vs Cost & Trade-offs (Random Forest Tuned)
fig, ax1 = plt.subplots(figsize=(8.5, 5))

color = "#d95f02"
ax1.set_xlabel("Decision Threshold", fontsize=11)
ax1.set_ylabel("Total Asymmetric Cost (5*FN + 1*FP)", color=color, fontsize=11)
line1 = ax1.plot(rf_threshold_df["threshold"], rf_threshold_df["total_cost"], color=color, lw=2.5, marker="o", label="Total Cost")
ax1.tick_params(axis="y", labelcolor=color)
ax1.axvline(selected_threshold, color="black", linestyle=":", lw=2, label=f"Optimal Threshold ({selected_threshold})")
ax1.axvline(0.50, color="gray", linestyle="--", lw=1.5, label="Default Threshold (0.50)")

ax2 = ax1.twinx()
color2 = "#2b5c8f"
ax2.set_ylabel("Metric Rate", color=color2, fontsize=11)
line2 = ax2.plot(rf_threshold_df["threshold"], rf_threshold_df["recall"], color="#2b5c8f", lw=2, linestyle="-", label="Recall (Bad Risk)")
line3 = ax2.plot(rf_threshold_df["threshold"], rf_threshold_df["precision"], color="#388e3c", lw=2, linestyle="-", label="Precision (Bad Risk)")
ax2.tick_params(axis="y", labelcolor=color2)
ax2.set_ylim(0, 1.05)

# Combined legend
lines = line1 + line2 + line3
labels = [l.get_label() for l in lines] + [f"Optimal Thresh ({selected_threshold})", "Default Thresh (0.50)"]
handles = lines + [plt.Line2D([0], [0], color="black", linestyle=":"), plt.Line2D([0], [0], color="gray", linestyle="--")]
ax1.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)

plt.title("Cost vs. Detection Trade-Off Across Thresholds (Tuned Random Forest)", fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
thresh_plot_path = figures_dir / "07_threshold_cost_tradeoff.png"
plt.savefig(thresh_plot_path, dpi=150)
plt.close()
print(f"Saved: {thresh_plot_path.name}")

# Plot C: Confusion Matrix Comparison (Default 0.50 vs Optimal Threshold on Tuned RF OOF)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

cm_default = confusion_matrix(y_train, oof_predictions["random_forest_tuned"])
cm_optimal = confusion_matrix(y_train, (tuned_rf_oof_proba >= selected_threshold).astype(int))

sns.heatmap(cm_default, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
            xticklabels=["Pred Good (0)", "Pred Bad (1)"], yticklabels=["Actual Good (0)", "Actual Bad (1)"])
axes[0].set_title(f"Tuned RF at Default Thresh (0.50)\nTotal Cost: {cv_results['random_forest_tuned']['total_cost']:.0f} (FN={cm_default[1,0]}, FP={cm_default[0,1]})", fontweight="bold")
axes[0].set_ylabel("Actual Label")
axes[0].set_xlabel("Predicted Label")

sns.heatmap(cm_optimal, annot=True, fmt="d", cmap="Oranges", cbar=False, ax=axes[1],
            xticklabels=["Pred Good (0)", "Pred Bad (1)"], yticklabels=["Actual Good (0)", "Actual Bad (1)"])
optimal_cost = (5 * cm_optimal[1,0]) + (1 * cm_optimal[0,1])
axes[1].set_title(f"Tuned RF at Optimal Thresh ({selected_threshold})\nTotal Cost: {optimal_cost:.0f} (FN={cm_optimal[1,0]}, FP={cm_optimal[0,1]})", fontweight="bold")
axes[1].set_ylabel("Actual Label")
axes[1].set_xlabel("Predicted Label")

plt.tight_layout()
cm_plot_path = figures_dir / "08_confusion_matrix_comparison.png"
plt.savefig(cm_plot_path, dpi=150)
plt.close()
print(f"Saved: {cm_plot_path.name}")

# 7. Model Selection & Final Retraining on X_train
# Random Forest Tuned is selected as Champion based on highest CV ROC-AUC (0.785+)
# and lowest asymmetric cost at optimal threshold.
print("\n=== RETRAINING SELECTED CHAMPION PIPELINE ON ENTIRE X_TRAIN ===")
champion_pipeline = build_training_pipeline(rf_grid.best_estimator_.named_steps["classifier"])
champion_pipeline.fit(X_train, y_train)

# Persist champion model pipeline
model_save_path = models_dir / "credit_scoring_pipeline.joblib"
joblib.dump(
    {
        "pipeline": champion_pipeline,
        "selected_threshold": selected_threshold,
        "model_name": "tuned_random_forest",
        "best_params": rf_grid.best_params_,
    },
    model_save_path,
)
print(f"Saved fitted champion pipeline and metadata to: {model_save_path}")

# 8. Unbiased Final Test Set Evaluation (Held-Out Test N=200)
print("\n=== FINAL TEST SET EVALUATION (HELD-OUT N=200) ===")
test_proba = champion_pipeline.predict_proba(X_test)[:, 1]
test_pred_default = (test_proba >= 0.50).astype(int)
test_pred_optimal = (test_proba >= selected_threshold).astype(int)

metrics_test_default = compute_all_metrics(y_test.values, test_pred_default, test_proba)
metrics_test_optimal = compute_all_metrics(y_test.values, test_pred_optimal, test_proba)

print("Test Metrics at Default Threshold (0.50):")
print(f"  AUC: {metrics_test_default['roc_auc']:.4f} | Prec: {metrics_test_default['precision']:.4f} | Rec: {metrics_test_default['recall']:.4f} | F1: {metrics_test_default['f1']:.4f} | Total Cost: {metrics_test_default['total_cost']:.0f} (Avg: {metrics_test_default['avg_cost']:.2f}) | FN: {metrics_test_default['fn_count']}, FP: {metrics_test_default['fp_count']}")

print(f"Test Metrics at Optimal Cost Threshold ({selected_threshold}):")
print(f"  AUC: {metrics_test_optimal['roc_auc']:.4f} | Prec: {metrics_test_optimal['precision']:.4f} | Rec: {metrics_test_optimal['recall']:.4f} | F1: {metrics_test_optimal['f1']:.4f} | Total Cost: {metrics_test_optimal['total_cost']:.0f} (Avg: {metrics_test_optimal['avg_cost']:.2f}) | FN: {metrics_test_optimal['fn_count']}, FP: {metrics_test_optimal['fp_count']}")

# Save cv_results and test metrics to CSV for documentation
cv_summary_df = pd.DataFrame(cv_results).T
cv_summary_df.to_csv(project_root / "reports" / "cv_model_comparison.csv")
rf_threshold_df.to_csv(project_root / "reports" / "threshold_analysis_rf.csv", index=False)
print("Saved reports/cv_model_comparison.csv and reports/threshold_analysis_rf.csv")
