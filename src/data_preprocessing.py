"""
Data preprocessing pipeline for the Project Delivery Risk Predictor.

Responsibilities
----------------
- Load raw CSV data
- Engineer derived features (delay_ratio, is_overdue)
- Split into train / test sets (stratified)
- Scale numerical features with StandardScaler
- Return ready-to-use arrays and the fitted scaler
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "estimated_days",
    "actual_days",
    "delay_ratio",
    "is_overdue",
    "requirement_changes",
    "bug_count",
    "task_priority",
    "developer_workload_pct",
    "sprint_progress_pct",
    "reopen_count",
]

TARGET_COLUMN = "risk_level"
RISK_LABELS = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    _validate_columns(df)
    return df


def _validate_columns(df: pd.DataFrame) -> None:
    required = {
        "estimated_days", "actual_days", "requirement_changes",
        "bug_count", "task_priority", "developer_workload_pct",
        "sprint_progress_pct", "reopen_count", "risk_level",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["delay_ratio"] = df["actual_days"] / df["estimated_days"].clip(lower=1)
    df["is_overdue"] = (df["actual_days"] > df["estimated_days"]).astype(int)
    return df


def preprocess(
    csv_path: str,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names
    """
    df = load_data(csv_path)
    df = engineer_features(df)

    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, FEATURE_COLUMNS


def preprocess_single(sample: dict, scaler: StandardScaler) -> np.ndarray:
    """
    Preprocess a single prediction sample using the already-fitted scaler.

    Parameters
    ----------
    sample : dict  — must contain all raw feature keys
    scaler : fitted StandardScaler

    Returns
    -------
    np.ndarray of shape (1, n_features)
    """
    estimated = max(sample["estimated_days"], 1)
    actual = sample["actual_days"]

    row = {
        "estimated_days": estimated,
        "actual_days": actual,
        "delay_ratio": actual / estimated,
        "is_overdue": int(actual > estimated),
        "requirement_changes": sample["requirement_changes"],
        "bug_count": sample["bug_count"],
        "task_priority": sample["task_priority"],
        "developer_workload_pct": sample["developer_workload_pct"],
        "sprint_progress_pct": sample["sprint_progress_pct"],
        "reopen_count": sample["reopen_count"],
    }

    values = np.array([[row[col] for col in FEATURE_COLUMNS]])
    return scaler.transform(values)
