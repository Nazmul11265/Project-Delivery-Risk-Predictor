"""
Model definition and training for the Project Delivery Risk Predictor.

ML Concepts Applied
-------------------
- Classification            : Multi-class (Low / Medium / High Risk)
- Logistic Regression       : Primary classifier with L2 regularisation
- Handling Imbalanced Data  : class_weight='balanced' + optional SMOTE
- Overfitting Prevention    : Regularisation (C parameter), cross-validation
- Dataset Splitting         : Handled upstream in data_preprocessing.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from imblearn.over_sampling import SMOTE
import joblib
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "risk_predictor.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")


def build_model(C: float = 1.0, random_state: int = 42) -> LogisticRegression:
    """
    Build a Logistic Regression classifier.

    Parameters
    ----------
    C             : Inverse of regularisation strength. Smaller = stronger
                    regularisation (helps prevent overfitting).
    random_state  : For reproducibility.

    Returns
    -------
    LogisticRegression (unfitted)
    """
    return LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",   # handles class imbalance
        max_iter=1000,
        random_state=random_state,
    )


def apply_smote(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """
    Apply SMOTE oversampling to the minority classes in the training set.

    Returns
    -------
    X_resampled, y_resampled
    """
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    unique, counts = np.unique(y_resampled, return_counts=True)
    print("After SMOTE — class distribution:")
    labels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
    for cls, cnt in zip(unique, counts):
        print(f"  {labels[cls]} ({cls}): {cnt}")
    return X_resampled, y_resampled


def cross_validate_model(
    model: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """
    Evaluate model stability via Stratified K-Fold cross-validation.

    Returns
    -------
    dict with 'scores', 'mean', 'std'
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring="f1_weighted")
    return {"scores": scores, "mean": scores.mean(), "std": scores.std()}


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    use_smote: bool = True,
    C: float = 1.0,
) -> LogisticRegression:
    """
    Full training routine.

    Parameters
    ----------
    X_train   : Scaled training features
    y_train   : Training labels
    use_smote : Whether to apply SMOTE before fitting
    C         : Regularisation parameter

    Returns
    -------
    Fitted LogisticRegression model
    """
    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train)

    model = build_model(C=C)

    cv_result = cross_validate_model(model, X_train, y_train)
    print(
        f"\nCross-validation F1 (weighted): "
        f"{cv_result['mean']:.4f} ± {cv_result['std']:.4f}"
    )

    model.fit(X_train, y_train)
    return model


def save_artifacts(model: LogisticRegression, scaler) -> None:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nModel saved  → {os.path.abspath(MODEL_PATH)}")
    print(f"Scaler saved → {os.path.abspath(SCALER_PATH)}")


def load_artifacts():
    """
    Load and return (model, scaler) from disk.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train.py first."
        )
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler not found at {SCALER_PATH}. Run train.py first."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler
