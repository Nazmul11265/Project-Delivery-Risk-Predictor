"""
Generates a synthetic historical project task dataset for training
the Project Delivery Risk Predictor model.

Features
--------
- estimated_days         : Originally estimated completion time (days)
- actual_days            : Actual time taken (days)
- requirement_changes    : Number of scope/requirement changes
- bug_count              : Total bugs filed against the task
- task_priority          : 1 = Low, 2 = Medium, 3 = High
- developer_workload_pct : Developer's concurrent load (0–100 %)
- sprint_progress_pct    : % of sprint tasks completed at measurement time
- reopen_count           : How many times the ticket was reopened

Target
------
- risk_level : 0 = Low Risk, 1 = Medium Risk, 2 = High Risk
"""

import numpy as np
import pandas as pd
import os

SEED = 42
N_SAMPLES = 2000


def _assign_risk(row: pd.Series) -> int:
    score = 0

    delay_ratio = row["actual_days"] / max(row["estimated_days"], 1)
    if delay_ratio > 1.5:
        score += 3
    elif delay_ratio > 1.1:
        score += 1

    if row["requirement_changes"] >= 5:
        score += 2
    elif row["requirement_changes"] >= 2:
        score += 1

    if row["bug_count"] >= 10:
        score += 2
    elif row["bug_count"] >= 4:
        score += 1

    if row["task_priority"] == 3:
        score += 1

    if row["developer_workload_pct"] >= 85:
        score += 2
    elif row["developer_workload_pct"] >= 65:
        score += 1

    if row["sprint_progress_pct"] < 30:
        score += 2
    elif row["sprint_progress_pct"] < 60:
        score += 1

    if row["reopen_count"] >= 3:
        score += 2
    elif row["reopen_count"] >= 1:
        score += 1

    if score <= 2:
        return 0
    elif score <= 5:
        return 1
    else:
        return 2


def generate(n_samples: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    estimated_days = rng.integers(1, 30, size=n_samples).astype(float)
    delay_factors = rng.choice([0.8, 1.0, 1.2, 1.6, 2.0], size=n_samples,
                               p=[0.15, 0.35, 0.25, 0.15, 0.10])
    actual_days = np.clip(
        estimated_days * delay_factors + rng.normal(0, 1, n_samples),
        1, None
    ).round(1)

    df = pd.DataFrame({
        "estimated_days": estimated_days,
        "actual_days": actual_days,
        "requirement_changes": rng.integers(0, 10, size=n_samples),
        "bug_count": rng.integers(0, 20, size=n_samples),
        "task_priority": rng.integers(1, 4, size=n_samples),
        "developer_workload_pct": rng.integers(20, 101, size=n_samples).astype(float),
        "sprint_progress_pct": rng.integers(0, 101, size=n_samples).astype(float),
        "reopen_count": rng.integers(0, 6, size=n_samples),
    })

    df["risk_level"] = df.apply(_assign_risk, axis=1)
    return df


if __name__ == "__main__":
    out_dir = os.path.dirname(__file__)
    out_path = os.path.join(out_dir, "project_data.csv")

    df = generate()
    df.to_csv(out_path, index=False)

    print(f"Dataset saved to: {out_path}")
    print(f"Shape: {df.shape}")
    print("\nRisk level distribution:")
    counts = df["risk_level"].value_counts().sort_index()
    labels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
    for level, count in counts.items():
        print(f"  {labels[level]} ({level}): {count} samples ({count/len(df)*100:.1f}%)")
    print("\nSample rows:")
    print(df.head())
