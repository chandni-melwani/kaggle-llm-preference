"""
scripts/run_phase1.py
=====================
Driver script for Phase 1 Baselines:
1. Uniform
2. Class prior
3. Length-difference Logistic Regression

Saves OOF and test predictions to outputs/ and logs to results/experiments.csv.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Allow running from root without installing package
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_raw
from src.folds import load_folds
from src.models.baselines import (
    run_class_prior,
    run_length_logistic_regression,
    run_uniform,
)

OOF_DIR = Path("outputs/oof")
TEST_DIR = Path("outputs/test")
RESULTS_DIR = Path("results")
EXP_LOG_PATH = RESULTS_DIR / "experiments.csv"


def log_experiment(res: dict) -> None:
    """Append model evaluation row to results/experiments.csv."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": res["model_name"],
        "cv_mean": f"{res['cv_mean']:.6f}",
        "cv_std": f"{res['cv_std']:.6f}",
        "accuracy": f"{res['accuracy']:.6f}",
        "fold_0": f"{res['fold_scores'][0]:.6f}",
        "fold_1": f"{res['fold_scores'][1]:.6f}",
        "fold_2": f"{res['fold_scores'][2]:.6f}",
        "fold_3": f"{res['fold_scores'][3]:.6f}",
        "fold_4": f"{res['fold_scores'][4]:.6f}",
        "rows_covered": res["rows_covered"],
        "notes": res["notes"],
    }

    df_row = pd.DataFrame([row])
    if EXP_LOG_PATH.exists():
        df_row.to_csv(EXP_LOG_PATH, mode="a", header=False, index=False)
    else:
        df_row.to_csv(EXP_LOG_PATH, mode="w", header=True, index=False)


def save_predictions(res: dict) -> None:
    """Save OOF and test predictions to outputs/."""
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    model_name = res["model_name"]
    oof_path = OOF_DIR / f"{model_name}.csv"
    test_path = TEST_DIR / f"{model_name}.csv"

    res["oof_df"].to_csv(oof_path, index=False)
    res["test_df"].to_csv(test_path, index=False)
    print(f"Saved OOF to: {oof_path} ({len(res['oof_df']):,} rows)")
    print(f"Saved Test to: {test_path} ({len(res['test_df']):,} rows)")


def main() -> None:
    print("=== Running Phase 1 Baselines ===")
    train_df = load_raw("train")
    test_df = load_raw("test")
    folds_df = load_folds()

    print(f"Loaded train ({len(train_df):,} rows), test ({len(test_df):,} rows), folds ({len(folds_df):,} rows).")

    # 1. Uniform
    print("\n--- Model 1: Uniform ---")
    res_uniform = run_uniform(train_df, folds_df, test_df)
    save_predictions(res_uniform)
    log_experiment(res_uniform)
    print(f"Uniform CV Log-Loss: {res_uniform['cv_mean']:.6f} +/- {res_uniform['cv_std']:.6f} | Acc: {res_uniform['accuracy']:.4f}")

    # 2. Class Prior
    print("\n--- Model 2: Class Prior ---")
    res_prior = run_class_prior(train_df, folds_df, test_df)
    save_predictions(res_prior)
    log_experiment(res_prior)
    print(f"Class Prior CV Log-Loss: {res_prior['cv_mean']:.6f} +/- {res_prior['cv_std']:.6f} | Acc: {res_prior['accuracy']:.4f}")

    # 3. Length Logistic Regression
    print("\n--- Model 3: Length Logistic Regression ---")
    res_lr = run_length_logistic_regression(train_df, folds_df, test_df)
    save_predictions(res_lr)
    log_experiment(res_lr)
    print(f"Length LR CV Log-Loss: {res_lr['cv_mean']:.6f} +/- {res_lr['cv_std']:.6f} | Acc: {res_lr['accuracy']:.4f}")

    print("\nPhase 1 execution complete.")


if __name__ == "__main__":
    main()
