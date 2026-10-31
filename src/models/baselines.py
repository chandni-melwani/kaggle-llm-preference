"""
src/models/baselines.py
=======================
Phase 1 Baseline Models:
1. Uniform predictor
2. Class prior predictor
3. Length-difference Logistic Regression (with antisymmetric & symmetric features)

Shared 5-fold CV, train-only swap augmentation, inside-fold scaling.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from src.data import WINNER_COLS, derive_label, parse_text_column
from src.metrics import log_loss_score, uniform_log_loss

FEATURE_COLS_ANTISYMMETRIC = [
    "signed_log_char_diff",
    "signed_log_word_diff",
    "log_char_ratio",
    "log_word_ratio",
]
FEATURE_COLS_SYMMETRIC = [
    "abs_log_char_ratio",
    "abs_log_word_ratio",
]
FEATURE_COLS = FEATURE_COLS_ANTISYMMETRIC + FEATURE_COLS_SYMMETRIC


def compute_length_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute antisymmetric and symmetric length-based features on parsed text.

    Antisymmetric (negate under A/B swap):
    - signed_log_char_diff = sign(chars_a - chars_b) * log1p(|chars_a - chars_b|)
    - signed_log_word_diff = sign(words_a - words_b) * log1p(|words_a - words_b|)
    - log_char_ratio = log((chars_a + 1) / (chars_b + 1))
    - log_word_ratio = log((words_a + 1) / (words_b + 1))

    Symmetric (unchanged under A/B swap):
    - abs_log_char_ratio = |log((chars_a + 1) / (chars_b + 1))|
    - abs_log_word_ratio = |log((words_a + 1) / (words_b + 1))|
    """
    resp_a = parse_text_column(df["response_a"])
    resp_b = parse_text_column(df["response_b"])

    chars_a = resp_a.str.len().astype(float)
    chars_b = resp_b.str.len().astype(float)

    words_a = resp_a.str.split().str.len().fillna(0).astype(float)
    words_b = resp_b.str.split().str.len().fillna(0).astype(float)

    # Character differences
    char_diff = chars_a - chars_b
    signed_log_char_diff = np.sign(char_diff) * np.log1p(np.abs(char_diff))
    log_char_ratio = np.log((chars_a + 1.0) / (chars_b + 1.0))
    abs_log_char_ratio = np.abs(log_char_ratio)

    # Word differences
    word_diff = words_a - words_b
    signed_log_word_diff = np.sign(word_diff) * np.log1p(np.abs(word_diff))
    log_word_ratio = np.log((words_a + 1.0) / (words_b + 1.0))
    abs_log_word_ratio = np.abs(log_word_ratio)

    features = pd.DataFrame(
        {
            "signed_log_char_diff": signed_log_char_diff,
            "signed_log_word_diff": signed_log_word_diff,
            "log_char_ratio": log_char_ratio,
            "log_word_ratio": log_word_ratio,
            "abs_log_char_ratio": abs_log_char_ratio,
            "abs_log_word_ratio": abs_log_word_ratio,
        },
        index=df.index,
    )
    return features


def swap_features_and_labels(
    X: np.ndarray, y: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact swap transformation to features and labels.

    Antisymmetric features are negated. Symmetric features are unchanged.
    Labels: 0 (A) <-> 1 (B), 2 (tie) -> 2 (tie).
    """
    X_swapped = X.copy()
    for col_idx, name in enumerate(feature_names):
        if name in FEATURE_COLS_ANTISYMMETRIC:
            X_swapped[:, col_idx] = -X_swapped[:, col_idx]
        elif name in FEATURE_COLS_SYMMETRIC:
            X_swapped[:, col_idx] = X_swapped[:, col_idx]

    y_swapped = y.copy()
    mask_0 = y == 0
    mask_1 = y == 1
    y_swapped[mask_0] = 1
    y_swapped[mask_1] = 0
    # mask_2 (tie) remains 2

    return X_swapped, y_swapped


def run_uniform(
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate uniform predictor across 5 folds."""
    merged = train_df.merge(folds_df[["id", "fold"]], on="id")
    y_true = derive_label(merged)
    n_rows = len(merged)

    oof_probs = np.full((n_rows, 3), 1.0 / 3.0)
    test_probs = np.full((len(test_df), 3), 1.0 / 3.0)

    fold_scores = []
    for fold in sorted(merged["fold"].unique()):
        val_mask = merged["fold"] == fold
        score = log_loss_score(y_true[val_mask], oof_probs[val_mask])
        fold_scores.append(score)

    overall_loss = log_loss_score(y_true, oof_probs)
    # Accuracy with argmax on uniform ties is arbitrary; standard is 1/3 ~ 0.3333
    acc = accuracy_score(y_true, np.argmax(oof_probs, axis=1))

    return {
        "model_name": "uniform",
        "oof_df": pd.DataFrame(
            {
                "id": merged["id"],
                "winner_model_a": oof_probs[:, 0],
                "winner_model_b": oof_probs[:, 1],
                "winner_tie": oof_probs[:, 2],
            }
        ),
        "test_df": pd.DataFrame(
            {
                "id": test_df["id"],
                "winner_model_a": test_probs[:, 0],
                "winner_model_b": test_probs[:, 1],
                "winner_tie": test_probs[:, 2],
            }
        ),
        "fold_scores": fold_scores,
        "cv_mean": float(np.mean(fold_scores)),
        "cv_std": float(np.std(fold_scores)),
        "overall_loss": float(overall_loss),
        "accuracy": float(acc),
        "rows_covered": n_rows,
        "notes": "Theoretical baseline ln(3) ~= 1.098612",
    }


def run_class_prior(
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate class prior predictor fit strictly on each training partition."""
    merged = train_df.merge(folds_df[["id", "fold"]], on="id")
    y_true = derive_label(merged)
    n_rows = len(merged)

    oof_probs = np.zeros((n_rows, 3))
    test_fold_probs = []

    fold_scores = []
    for fold in sorted(merged["fold"].unique()):
        train_mask = merged["fold"] != fold
        val_mask = merged["fold"] == fold

        # Fit prior on training partition
        y_train = y_true[train_mask]
        prior = np.bincount(y_train, minlength=3) / len(y_train)

        oof_probs[val_mask] = prior
        test_fold_probs.append(prior)

        score = log_loss_score(y_true[val_mask], oof_probs[val_mask])
        fold_scores.append(score)

    test_probs = np.mean(test_fold_probs, axis=0)
    test_probs_all = np.tile(test_probs, (len(test_df), 1))

    overall_loss = log_loss_score(y_true, oof_probs)
    acc = accuracy_score(y_true, np.argmax(oof_probs, axis=1))

    return {
        "model_name": "class_prior",
        "oof_df": pd.DataFrame(
            {
                "id": merged["id"],
                "winner_model_a": oof_probs[:, 0],
                "winner_model_b": oof_probs[:, 1],
                "winner_tie": oof_probs[:, 2],
            }
        ),
        "test_df": pd.DataFrame(
            {
                "id": test_df["id"],
                "winner_model_a": test_probs_all[:, 0],
                "winner_model_b": test_probs_all[:, 1],
                "winner_tie": test_probs_all[:, 2],
            }
        ),
        "fold_scores": fold_scores,
        "cv_mean": float(np.mean(fold_scores)),
        "cv_std": float(np.std(fold_scores)),
        "overall_loss": float(overall_loss),
        "accuracy": float(acc),
        "rows_covered": n_rows,
        "notes": "StratifiedGroupKFold by prompt hash; swap-aug on train only",
    }


def run_length_logistic_regression(
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate multinomial Logistic Regression on length features with swap-aug."""
    merged = train_df.merge(folds_df[["id", "fold"]], on="id")
    y_true = derive_label(merged)
    n_rows = len(merged)

    # Compute features for train and test
    X_train_full = compute_length_features(merged)[FEATURE_COLS].values
    X_test_full = compute_length_features(test_df)[FEATURE_COLS].values

    oof_probs = np.zeros((n_rows, 3))
    test_preds_list = []
    fold_scores = []

    for fold in sorted(merged["fold"].unique()):
        train_mask = (merged["fold"] != fold).values
        val_mask = (merged["fold"] == fold).values

        X_tr = X_train_full[train_mask]
        y_tr = y_true[train_mask]

        X_va = X_train_full[val_mask]
        y_va = y_true[val_mask]

        # Swap augmentation strictly on training partition
        X_tr_swap, y_tr_swap = swap_features_and_labels(X_tr, y_tr, FEATURE_COLS)
        X_tr_aug = np.vstack([X_tr, X_tr_swap])
        y_tr_aug = np.concatenate([y_tr, y_tr_swap])

        # StandardScaler fit inside partition after augmentation
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_aug)
        X_va_scaled = scaler.transform(X_va)
        X_te_scaled = scaler.transform(X_test_full)

        # LogisticRegression with fixed hyperparameters
        clf = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
        )
        clf.fit(X_tr_scaled, y_tr_aug)

        val_probs = clf.predict_proba(X_va_scaled)
        oof_probs[val_mask] = val_probs

        test_probs = clf.predict_proba(X_te_scaled)
        test_preds_list.append(test_probs)

        score = log_loss_score(y_va, val_probs)
        fold_scores.append(score)

    avg_test_probs = np.mean(test_preds_list, axis=0)
    overall_loss = log_loss_score(y_true, oof_probs)
    acc = accuracy_score(y_true, np.argmax(oof_probs, axis=1))

    return {
        "model_name": "length_logistic_regression",
        "oof_df": pd.DataFrame(
            {
                "id": merged["id"],
                "winner_model_a": oof_probs[:, 0],
                "winner_model_b": oof_probs[:, 1],
                "winner_tie": oof_probs[:, 2],
            }
        ),
        "test_df": pd.DataFrame(
            {
                "id": test_df["id"],
                "winner_model_a": avg_test_probs[:, 0],
                "winner_model_b": avg_test_probs[:, 1],
                "winner_tie": avg_test_probs[:, 2],
            }
        ),
        "fold_scores": fold_scores,
        "cv_mean": float(np.mean(fold_scores)),
        "cv_std": float(np.std(fold_scores)),
        "overall_loss": float(overall_loss),
        "accuracy": float(acc),
        "rows_covered": n_rows,
        "notes": "StratifiedGroupKFold by prompt hash; swap-aug on train only",
    }
