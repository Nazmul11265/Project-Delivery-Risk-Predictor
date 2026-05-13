"""
predict.py — Interactive CLI for the Project Delivery Risk Predictor.

Usage
-----
    # Interactive mode (prompts for each feature):
    python predict.py

    # Pass values directly as JSON:
    python predict.py --input '{"estimated_days":10,"actual_days":14,"requirement_changes":3,"bug_count":5,"task_priority":2,"developer_workload_pct":75,"sprint_progress_pct":40,"reopen_count":1}'

    # Batch prediction from a CSV file:
    python predict.py --batch data/project_data.csv --output predictions.csv
"""

import argparse
import json
import os
import sys
import pandas as pd
import numpy as np
from colorama import init as colorama_init, Fore, Style
colorama_init(autoreset=True)  # strips ANSI in Git Bash, enables VT in cmd/PowerShell

sys.path.insert(0, os.path.dirname(__file__))

from src.model import load_artifacts
from src.data_preprocessing import preprocess_single, engineer_features, FEATURE_COLUMNS

RISK_LABELS = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
RISK_COLORS = {0: Fore.GREEN, 1: Fore.YELLOW, 2: Fore.RED}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _colored(text: str, level: int) -> str:
    return f"{RISK_COLORS[level]}{Style.BRIGHT}{text}{Style.RESET_ALL}"


def _prompt_features() -> dict:
    print("\n  Enter project task details")
    print("  " + "-" * 40)

    def _get_float(prompt, lo=0.0, hi=1e9):
        while True:
            try:
                val = float(input(f"  {prompt}: "))
                if lo <= val <= hi:
                    return val
                print(f"  Please enter a value between {lo} and {hi}.")
            except ValueError:
                print("  Invalid input — please enter a number.")

    def _get_int(prompt, lo=0, hi=1000):
        while True:
            try:
                val = int(input(f"  {prompt}: "))
                if lo <= val <= hi:
                    return val
                print(f"  Please enter an integer between {lo} and {hi}.")
            except ValueError:
                print("  Invalid input — please enter a whole number.")

    return {
        "estimated_days": _get_float("Estimated completion days (e.g. 10)"),
        "actual_days": _get_float("Actual / current completion days (e.g. 14)"),
        "requirement_changes": _get_int("Number of requirement changes (0–20)", 0, 20),
        "bug_count": _get_int("Bug count (0–50)", 0, 50),
        "task_priority": _get_int("Task priority  [1=Low  2=Medium  3=High]", 1, 3),
        "developer_workload_pct": _get_float("Developer workload % (0–100)", 0, 100),
        "sprint_progress_pct": _get_float("Sprint progress % (0–100)", 0, 100),
        "reopen_count": _get_int("Ticket reopen count (0–10)", 0, 10),
    }


def _predict_single(sample: dict, model, scaler) -> tuple[int, np.ndarray]:
    X = preprocess_single(sample, scaler)
    label = int(model.predict(X)[0])
    probas = model.predict_proba(X)[0]
    return label, probas


def _print_result(sample: dict, label: int, probas: np.ndarray) -> None:
    print("\n" + "=" * 55)
    print("  PREDICTION RESULT")
    print("=" * 55)
    print(f"  Risk Level : {_colored(RISK_LABELS[label], label)}")
    print("\n  Confidence Breakdown:")
    for idx, (lbl, p) in enumerate(zip(RISK_LABELS.values(), probas)):
        bar = "█" * int(p * 30)
        marker = " ◄" if idx == label else ""
        print(f"    {lbl:<13} {p:6.2%}  {bar}{marker}")
    print("=" * 55)


# ── Batch prediction ─────────────────────────────────────────────────────────

def _batch_predict(csv_path: str, output_path: str, model, scaler) -> None:
    df = pd.read_csv(csv_path)
    df_feat = engineer_features(df)
    X = df_feat[FEATURE_COLUMNS].values
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)
    probas = model.predict_proba(X_scaled)

    df["predicted_risk_level"] = preds
    df["predicted_risk_label"] = [RISK_LABELS[p] for p in preds]
    for i, lbl in enumerate(RISK_LABELS.values()):
        df[f"prob_{lbl.lower().replace(' ', '_')}"] = probas[:, i]

    df.to_csv(output_path, index=False)
    print(f"Batch predictions saved → {os.path.abspath(output_path)}")
    print(f"Processed {len(df)} records.\n")

    counts = pd.Series(preds).value_counts().sort_index()
    print("Predicted distribution:")
    for level, count in counts.items():
        print(f"  {RISK_LABELS[level]:<14} : {count}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Project Delivery Risk Predictor — Inference"
    )
    parser.add_argument(
        "--input", type=str, default=None,
        help="JSON string with feature values for a single prediction"
    )
    parser.add_argument(
        "--batch", type=str, default=None,
        help="Path to CSV file for batch prediction"
    )
    parser.add_argument(
        "--output", type=str, default="predictions.csv",
        help="Output CSV path for batch results (default: predictions.csv)"
    )
    args = parser.parse_args()

    print("\nProject Delivery Risk Predictor")
    print("Loading model artifacts...")
    model, scaler = load_artifacts()
    print("Model loaded successfully.\n")

    if args.batch:
        _batch_predict(args.batch, args.output, model, scaler)
        return

    if args.input:
        try:
            sample = json.loads(args.input)
        except json.JSONDecodeError as exc:
            print(f"Invalid JSON: {exc}")
            sys.exit(1)
    else:
        sample = _prompt_features()

    label, probas = _predict_single(sample, model, scaler)
    _print_result(sample, label, probas)


if __name__ == "__main__":
    main()
