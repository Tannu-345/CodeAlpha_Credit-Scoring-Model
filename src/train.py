"""Model training module for Credit Scoring ML Project (Phase 5).

Implements reproducible training of three baseline classification models per project specification:
1. Logistic Regression: Interpretable linear baseline with scaled features.
2. Decision Tree Classifier: Rule-based non-linear baseline with depth control.
3. Random Forest Classifier: Ensemble of decision trees.

Each model is encapsulated into a Scikit-learn Pipeline with the ColumnTransformer preprocessor.
Models are trained strictly on the training partition (X_train, y_train).
No hyperparameter tuning or final test-set evaluation is performed in this phase.
"""

from typing import Dict, Any, Tuple
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.data_loader import load_raw_dataset
from src.preprocessing import split_data, build_preprocessor

RANDOM_STATE = 42


def get_model_definitions(random_state: int = RANDOM_STATE) -> Dict[str, Any]:
    """Define the three baseline classifiers with fixed seeds and sensible initial constraints.

    Parameters
    ----------
    random_state : int, default=42
        Seed for reproducibility across estimators.

    Returns
    -------
    Dict[str, Any]
        Dictionary of uninstantiated or instantiated baseline estimators.
    """
    models = {
        "logistic_regression": LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            solver="lbfgs",
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=random_state,
            max_depth=5,
            min_samples_leaf=10,
        ),
        "random_forest": RandomForestClassifier(
            random_state=random_state,
            n_estimators=100,
            max_depth=7,
            min_samples_leaf=5,
            n_jobs=-1,
        ),
    }
    return models


def build_training_pipeline(classifier: Any) -> Pipeline:
    """Build a complete ML pipeline coupling ColumnTransformer preprocessing with a classifier.

    Raw features -> ColumnTransformer(scaling & encoding) -> Classifier

    Parameters
    ----------
    classifier : Any
        Scikit-learn compatible estimator.

    Returns
    -------
    Pipeline
        Unfitted Scikit-learn Pipeline.
    """
    preprocessor = build_preprocessor()
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Pipeline]:
    """Train the three required baseline pipelines on training data only.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features (800 rows).
    y_train : pd.Series
        Training binary target (0=Good, 1=Bad Risk).
    random_state : int, default=42
        Seed for reproducibility.

    Returns
    -------
    Dict[str, Pipeline]
        Dictionary of fitted Scikit-learn Pipeline objects.
    """
    model_defs = get_model_definitions(random_state=random_state)
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, clf in model_defs.items():
        pipeline = build_training_pipeline(clf)
        # Fit strictly on training data
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline

    return trained_pipelines


def run_training_workflow() -> Tuple[Dict[str, Pipeline], pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Execute the Phase 5 training workflow end-to-end.

    Returns
    -------
    Tuple[Dict[str, Pipeline], pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        (trained_pipelines, X_train, X_test, y_train, y_test)
    """
    df = load_raw_dataset()
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.20, random_state=RANDOM_STATE)
    trained_pipelines = train_models(X_train, y_train, random_state=RANDOM_STATE)
    return trained_pipelines, X_train, X_test, y_train, y_test


if __name__ == "__main__":
    print("Executing Phase 5: Baseline Model Training...")
    pipelines, X_tr, X_te, y_tr, y_te = run_training_workflow()
    print(f"Successfully trained {len(pipelines)} baseline pipelines on {len(X_tr)} training samples:")
    for model_name, pipe in pipelines.items():
        clf = pipe.named_steps["classifier"]
        print(f"  - {model_name}: {clf.__class__.__name__} (fitted: {hasattr(clf, 'classes_')})")
