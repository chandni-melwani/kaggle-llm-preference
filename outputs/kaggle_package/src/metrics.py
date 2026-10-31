"""
src/metrics.py
==============
Metric helpers for the LLM preference project.

Label index order (enforced everywhere): [A=0, B=1, tie=2].

Public API
----------
log_loss_score(y_true, probs) -> float
    Wraps sklearn log_loss with labels=[0,1,2] baked in.
    Accepts integer labels (1-D) OR one-hot (n×3).
    Does NOT clip probabilities – pass calibrated probs in.

uniform_log_loss() -> float
    Returns ln(3), the log-loss of a uniform [1/3, 1/3, 1/3] predictor.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss as _sklearn_log_loss

# Canonical label order used project-wide.
LABELS = [0, 1, 2]
LABEL_NAMES = ["A", "B", "tie"]


def uniform_log_loss() -> float:
    """Return the log-loss of a uniform 3-class predictor (= ln 3)."""
    return float(np.log(3))


def log_loss_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multi-class log loss with label order [A=0, B=1, tie=2].

    Parameters
    ----------
    y_true : array-like, shape (n,) or (n, 3)
        Ground-truth labels as integers [0,1,2] **or** one-hot encoded.
        If one-hot, each row is converted to its argmax before scoring.
    probs : array-like, shape (n, 3)
        Predicted probabilities for [A, B, tie].  Not clipped here.

    Returns
    -------
    float
        Multi-class log-loss (lower is better).
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)

    # Convert one-hot → integer labels if needed.
    if y_true.ndim == 2:
        if y_true.shape[1] != 3:
            raise ValueError(
                f"One-hot y_true must have 3 columns, got {y_true.shape[1]}."
            )
        y_true = y_true.argmax(axis=1)

    if y_true.ndim != 1:
        raise ValueError(
            f"y_true must be 1-D integer labels or 2-D one-hot, got shape {y_true.shape}."
        )

    return float(_sklearn_log_loss(y_true, probs, labels=LABELS))
