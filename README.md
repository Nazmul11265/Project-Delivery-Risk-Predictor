# Project Delivery Risk Predictor

A machine-learning POC that predicts whether a software development task is at
**Low**, **Medium**, or **High** risk of delivery delay, based on historical project metrics.

---

## Problem Statement

Software projects frequently miss deadlines. By analysing historical task data —
such as estimated vs actual completion times, bug counts, and developer workload —
we can train a classifier to flag at-risk tasks *before* they slip.

---

## ML Concepts Applied

| Concept | Implementation |
|---|---|
| **Classification** | Multi-class (3 risk levels) |
| **Logistic Regression** | Primary classifier (`sklearn`) |
| **Dataset Splitting** | Stratified 80 / 20 train-test split |
| **Handling Imbalanced Data** | SMOTE oversampling + `class_weight='balanced'` |
| **Overfitting Prevention** | L2 regularisation (tunable `C`), Stratified K-Fold CV |

---

## Input Features

| Feature | Description |
|---|---|
| `estimated_days` | Originally estimated completion time (days) |
| `actual_days` | Actual / current completion time (days) |
| `requirement_changes` | Number of scope/requirement changes |
| `bug_count` | Total bugs filed against the task |
| `task_priority` | 1 = Low · 2 = Medium · 3 = High |
| `developer_workload_pct` | Developer's concurrent workload (0 – 100 %) |
| `sprint_progress_pct` | % of sprint tasks completed at measurement time |
| `reopen_count` | Number of times the ticket was reopened |

**Engineered features** (derived automatically during preprocessing):

| Feature | Formula |
|---|---|
| `delay_ratio` | `actual_days / estimated_days` |
| `is_overdue` | `1` if `actual_days > estimated_days`, else `0` |

---

## Predicted Output

| Label | Class |
|---|---|
| `0` | Low Risk |
| `1` | Medium Risk |
| `2` | High Risk |

---

## Project Structure

```
Project-Delivery-Risk-Predictor/
├── data/
│   ├── generate_dataset.py   # Synthetic dataset generator
│   └── project_data.csv      # Generated dataset (created on first run)
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py # Feature engineering, scaling, splitting
│   ├── model.py              # Logistic Regression + SMOTE + cross-validation
│   └── evaluate.py           # Metrics, confusion matrix, feature importance plots
├── models/                   # Saved model & scaler artifacts (created after training)
├── plots/                    # Evaluation plots (created after training)
├── train.py                  # End-to-end training script
├── predict.py                # Interactive CLI / batch inference
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

**Windows (Git Bash / PowerShell):**
```bash
# Git Bash
source .venv/Scripts/activate

# PowerShell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model

```bash
python train.py
```

Optional flags:

```bash
python train.py --no-smote          # Disable SMOTE oversampling
python train.py --C 0.5             # Stronger regularisation
python train.py --no-plots          # Skip plot generation
```

### 4. Predict (interactive)

```bash
python predict.py
```

### 5. Predict (single JSON record)

```bash
python predict.py --input '{"estimated_days":10,"actual_days":16,"requirement_changes":4,"bug_count":7,"task_priority":3,"developer_workload_pct":85,"sprint_progress_pct":35,"reopen_count":2}'
```

### 6. Batch prediction from CSV

```bash
python predict.py --batch data/project_data.csv --output predictions.csv
```

---

## Evaluation Output

After training you will see a classification report like:

```
=======================================================
  Model Evaluation Report
=======================================================
  Overall Accuracy : 0.8650 (86.50%)
=======================================================
              precision  recall  f1-score  support

   Low Risk      0.91      0.89      0.90      140
Medium Risk      0.84      0.86      0.85      152
  High Risk      0.86      0.85      0.85      108
```

Saved plots (in `plots/`):
- `confusion_matrix.png`
- `feature_importance.png`
- `risk_distribution.png`

---

## Design Decisions

- **Synthetic data** is used for the POC so the project is fully self-contained and
  reproducible without needing a proprietary dataset.
- **SMOTE** is applied *only* to the training set (after the split) to prevent data
  leakage into the test set.
- **Stratified splitting** ensures each risk class is proportionally represented in
  both train and test sets.
- The **regularisation parameter `C`** is exposed as a CLI argument so you can
  experiment with the bias-variance trade-off easily.
