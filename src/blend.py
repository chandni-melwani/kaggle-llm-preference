"""
src/blend.py
============
Calibration, ensembling, and post-processing utilities for Phase 5:
- Temperature scaling per model (cross-fitted)
- Constrained blend weights optimization (non-negative, sum to 1, SLSQP)
- Probability clipping sweep and post-processing
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import log_loss

from src.metrics import log_loss_score


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Scale probabilities by temperature T > 0: P'(T) = softmax(log(P) / T)."""
    assert temperature > 0.0, f"Temperature must be positive, got {temperature}"
    eps = 1e-15
    p_clipped = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(p_clipped) / temperature
    # Stable softmax
    logits_max = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Find temperature T in [0.1, 5.0] that minimizes multi-class log loss."""
    def loss_func(temp: float) -> float:
        scaled = apply_temperature(probs, temp)
        return log_loss_score(y_true, scaled)

    res = minimize_scalar(loss_func, bounds=(0.1, 5.0), method="bounded")
    return float(res.x)


def apply_blend(probs_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Compute weighted sum of probability arrays: P_blend = sum(w_m * P_m)."""
    assert len(probs_list) == len(weights)
    blend = np.zeros_like(probs_list[0])
    for p, w in zip(probs_list, weights):
        blend += w * p
    return blend / np.sum(blend, axis=1, keepdims=True)


def fit_blend_weights(probs_list: List[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize multi-class log loss."""
    n_models = len(probs_list)
    init_weights = np.ones(n_models) / n_models

    def loss_func(w: np.ndarray) -> float:
        w_norm = w / np.sum(w)
        blend = apply_blend(probs_list, w_norm)
        return log_loss_score(y_true, blend)

    bounds = [(0.0, 1.0) for _ in range(n_models)]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    res = minimize(
        loss_func,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-9},
    )
    weights = res.x / np.sum(res.x)
    return weights


def apply_clipping(probs: np.ndarray, eps: float) -> np.ndarray:
    """Clip probabilities to [eps, 1 - eps] and re-normalize row sums to 1."""
    if eps <= 0.0:
        return probs / np.sum(probs, axis=1, keepdims=True)
    clipped = np.clip(probs, eps, 1.0 - eps)
    return clipped / np.sum(clipped, axis=1, keepdims=True)

