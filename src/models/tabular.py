"""
src/models/tabular.py
=====================
Phase 2 Tabular Models:
1. Logistic Regression on numeric features + antisymmetric TF-IDF diff
2. LightGBM on numeric features
3. 50/50 Probability Blend
4. Cumulative Feature Ablation Studies

Includes inner grouped tuning, train-only swap augmentation, swap-averaged inference,
and pure-NumPy / native LightGBM artifact exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack, spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.data import parse_text_column
from src.features import compute_features, get_feature_names, swap_numeric_features
from src.metrics import log_loss_score


def swap_labels(y: np.ndarray) -> np.ndarray:
    """Map labels: 0 (A) <-> 1 (B), 2 (tie) -> 2."""
    y_sw = y.copy()
    y_sw[y == 0] = 1
    y_sw[y == 1] = 0
    return y_sw


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along axis 1."""
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)


def pure_numpy_lr_predict(
    X_num: np.ndarray,
    X_tfidf_diff: spmatrix | np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    lr_coef: np.ndarray,
    lr_intercept: np.ndarray,
) -> np.ndarray:
    """Perform pure-NumPy/SciPy multinomial LR inference with zero sklearn dependency."""
    X_num_scaled = (X_num - scaler_mean) / scaler_scale
    if isinstance(X_tfidf_diff, spmatrix):
        X_full = hstack([X_num_scaled, X_tfidf_diff], format="csr")
        logits = X_full.dot(lr_coef.T) + lr_intercept
    else:
        X_full = np.hstack([X_num_scaled, X_tfidf_diff])
        logits = X_full @ lr_coef.T + lr_intercept
    return softmax(logits)


def pure_numpy_mlp_predict(
    X: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    W3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy MLP forward pass: Linear -> ReLU -> Linear -> ReLU -> Linear -> Softmax.
    Zero PyTorch or scikit-learn dependency at inference time.
    """
    X_scaled = (X - scaler_mean) / scaler_scale
    h1 = np.maximum(0.0, X_scaled @ W1.T + b1)
    h2 = np.maximum(0.0, h1 @ W2.T + b2)
    logits = h2 @ W3.T + b3
    return softmax(logits)


def run_inner_lr_tuning(
    X_tr_num: np.ndarray,
    X_tr_tfidf: spmatrix,
    y_tr: np.ndarray,
    prompt_hashes: np.ndarray,
    feature_names: list[str],
) -> float:
    """Find best C from {0.05, 0.2, 1.0} using inner grouped 80/20 split."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    inner_tr_idx, inner_va_idx = next(sgkf.split(X_tr_num, y_tr, groups=prompt_hashes))

    # Inner train: swap-augmented
    X_in_tr_num = X_tr_num[inner_tr_idx]
    y_in_tr = y_tr[inner_tr_idx]
    X_in_tr_tfidf = X_tr_tfidf[inner_tr_idx]

    X_in_tr_num_sw = swap_numeric_features(X_in_tr_num, feature_names)
    y_in_tr_sw = swap_labels(y_in_tr)
    X_in_tr_tfidf_sw = -X_in_tr_tfidf

    X_in_tr_num_aug = np.vstack([X_in_tr_num, X_in_tr_num_sw])
    y_in_tr_aug = np.concatenate([y_in_tr, y_in_tr_sw])
    from scipy.sparse import vstack as sp_vstack
    X_in_tr_tfidf_aug = sp_vstack([X_in_tr_tfidf, X_in_tr_tfidf_sw])

    scaler = StandardScaler()
    X_in_tr_num_scaled = scaler.fit_transform(X_in_tr_num_aug)
    X_in_tr_full = hstack([X_in_tr_num_scaled, X_in_tr_tfidf_aug], format="csr")

    # Inner val: NOT augmented
    X_in_va_num = X_tr_num[inner_va_idx]
    y_in_va = y_tr[inner_va_idx]
    X_in_va_tfidf = X_tr_tfidf[inner_va_idx]

    X_in_va_num_scaled = scaler.transform(X_in_va_num)
    X_in_va_full = hstack([X_in_va_num_scaled, X_in_va_tfidf], format="csr")

    best_c = 0.2
    best_loss = float("inf")
    for c in [0.05, 0.2, 1.0]:
        clf = LogisticRegression(C=c, max_iter=500, random_state=42)
        clf.fit(X_in_tr_full, y_in_tr_aug)
        probs = clf.predict_proba(X_in_va_full)
        loss = log_loss_score(y_in_va, probs)
        if loss < best_loss:
            best_loss = loss
            best_c = c
    return best_c


def run_inner_lgbm_tuning(
    X_tr_num: np.ndarray,
    y_tr: np.ndarray,
    prompt_hashes: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, Any], int]:
    """Find best LightGBM params & iteration using inner grouped 80/20 split."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    inner_tr_idx, inner_va_idx = next(sgkf.split(X_tr_num, y_tr, groups=prompt_hashes))

    X_in_tr_num = X_tr_num[inner_tr_idx]
    y_in_tr = y_tr[inner_tr_idx]
    X_in_tr_num_sw = swap_numeric_features(X_in_tr_num, feature_names)
    y_in_tr_sw = swap_labels(y_in_tr)

    X_in_tr_aug = np.vstack([X_in_tr_num, X_in_tr_num_sw])
    y_in_tr_aug = np.concatenate([y_in_tr, y_in_tr_sw])

    # Inner val: NOT augmented
    X_in_va = X_tr_num[inner_va_idx]
    y_in_va = y_tr[inner_va_idx]

    grid = [
        {"num_leaves": 15, "min_child_samples": 30},
        {"num_leaves": 15, "min_child_samples": 50},
        {"num_leaves": 31, "min_child_samples": 30},
        {"num_leaves": 31, "min_child_samples": 50},
    ]

    best_cfg = grid[0]
    best_loss = float("inf")
    best_iter = 200

    for cfg in grid:
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            learning_rate=0.05,
            n_estimators=500,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
            **cfg,
        )
        callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)]
        clf.fit(
            X_in_tr_aug,
            y_in_tr_aug,
            eval_set=[(X_in_va, y_in_va)],
            callbacks=callbacks,
        )
        probs = clf.predict_proba(X_in_va)
        loss = log_loss_score(y_in_va, probs)
        if loss < best_loss:
            best_loss = loss
            best_cfg = cfg
            best_iter = clf.best_iteration_ or 200

    return best_cfg, best_iter
