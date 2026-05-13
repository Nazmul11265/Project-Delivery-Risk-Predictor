"""
train.py — End-to-end training script for the Project Delivery Risk Predictor.

Usage
-----
    python train.py [--no-smote] [--C 1.0] [--no-plots]

Steps
-----
1. Generate (or load) synthetic dataset
2. Preprocess & split data
3. (Optionally) apply SMOTE oversampling
4. Train Logistic Regression with cross-validation
5. Evaluate on held-out test set
6. Save model + scaler artifacts
7. Generate evaluation plots
"""

import argparse
import os
import sys

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "project_data.csv")

sys.path.insert(0, os.path.dirname(__file__))

from data.generate_dataset import generate
from src.data_preprocessing import preprocess
from src.model import train, save_artifacts
from src.evaluate import (
    print_report,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_risk_distribution,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Project Delivery Risk Predictor"
    )
    parser.add_argument(
        "--no-smote", action="store_true",
        help="Disable SMOTE oversampling"
    )
    parser.add_argument(
        "--C", type=float, default=1.0,
        help="Logistic Regression regularisation strength (default: 1.0)"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip generating evaluation plots"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── 1. Ensure dataset exists ───────────────────────────────────────────
    if not os.path.exists(DATA_PATH):
        print("Dataset not found — generating synthetic data...")
        df = generate()
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"Dataset saved to {DATA_PATH}  ({len(df)} records)\n")
    else:
        print(f"Using existing dataset: {DATA_PATH}")

    # ── 2. Preprocess ──────────────────────────────────────────────────────
    print("\n[1/4] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(DATA_PATH)
    print(f"  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}")

    if not args.no_plots:
        plot_risk_distribution(y_train, title="Training Set — Risk Level Distribution")

    # ── 3. Train ───────────────────────────────────────────────────────────
    print("\n[2/4] Training Logistic Regression model...")
    model = train(
        X_train, y_train,
        use_smote=not args.no_smote,
        C=args.C,
    )

    # ── 4. Evaluate ────────────────────────────────────────────────────────
    print("\n[3/4] Evaluating on test set...")
    y_pred = model.predict(X_test)
    print_report(y_test, y_pred)

    if not args.no_plots:
        plot_confusion_matrix(y_test, y_pred)
        plot_feature_importance(model, feature_names)

    # ── 5. Save ────────────────────────────────────────────────────────────
    print("\n[4/4] Saving model artifacts...")
    save_artifacts(model, scaler)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
