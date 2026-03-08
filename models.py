"""
models.py
---------
Defines, trains, and tunes all three ML models specified in the project:
  1. Logistic Regression
  2. Support Vector Machine (SVM)
  3. Random Forest

Each model is wrapped in a common interface so the rest of the pipeline
can treat them identically.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from typing import Dict, Any


# ── Hyper-parameter search spaces ────────────────────────────────────────────

LR_PARAM_GRID = {
    "C":       [0.01, 0.1, 1, 10, 100],
    "penalty": ["l2"],
    "solver":  ["lbfgs"],
    "max_iter": [1000],
}

SVM_PARAM_GRID = {
    "C":      [0.1, 1, 10],
    "kernel": ["rbf", "linear"],
    "gamma":  ["scale", "auto"],
}

RF_PARAM_GRID = {
    "n_estimators":      [100, 200, 300],
    "max_depth":         [None, 10, 20],
    "min_samples_split": [2, 5],
    "max_features":      ["sqrt", "log2"],
}


# ── Model registry ────────────────────────────────────────────────────────────

def get_models() -> Dict[str, Any]:
    """Return a dict of {name: (estimator, param_grid)}."""
    return {
        "Logistic Regression": (
            LogisticRegression(random_state=42),
            LR_PARAM_GRID,
        ),
        "SVM": (
            SVC(probability=True, random_state=42),
            SVM_PARAM_GRID,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            RF_PARAM_GRID,
        ),
    }


# ── Training with cross-validated grid search ─────────────────────────────────

def train_model(
    name: str,
    estimator,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = 5,
    scoring: str = "roc_auc",
    verbose: bool = True,
) -> GridSearchCV:
    """
    Train a single model using StratifiedKFold GridSearchCV.

    Returns the fitted GridSearchCV object (best estimator inside).
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )

    if verbose:
        print(f"  ⏳ Training {name}  (CV={cv_folds}, scoring={scoring}) …", end=" ", flush=True)

    grid_search.fit(X_train, y_train)

    if verbose:
        print(f"done  |  best CV {scoring}: {grid_search.best_score_:.4f}")
        print(f"       best params: {grid_search.best_params_}")

    return grid_search


def train_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = 5,
) -> Dict[str, GridSearchCV]:
    """
    Train all models and return a dict of {name: fitted_GridSearchCV}.
    """
    print("\n── Model Training ─────────────────────────────────────────────────")
    trained = {}
    for name, (estimator, param_grid) in get_models().items():
        trained[name] = train_model(
            name, estimator, param_grid, X_train, y_train, cv_folds
        )
    print("── Training complete ──────────────────────────────────────────────\n")
    return trained
