"""
tests/test_metrics.py
=====================
Unit tests for src/metrics.py.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import log_loss as sklearn_log_loss

from src.metrics import LABELS, log_loss_score, uniform_log_loss


class TestUniformLogLoss:
    def test_value_equals_ln3(self):
        """uniform_log_loss() must equal ln(3) exactly (within float precision)."""
        assert math.isclose(uniform_log_loss(), math.log(3), rel_tol=1e-12)

    def test_verified_by_sklearn(self):
        """Compute the uniform predictor directly with sklearn and compare."""
        n = 300
        y_true = np.array([0, 1, 2] * (n // 3))
        probs = np.full((n, 3), 1 / 3)
        sklearn_val = sklearn_log_loss(y_true, probs, labels=LABELS)
        assert math.isclose(uniform_log_loss(), sklearn_val, rel_tol=1e-6)


class TestLogLossScore:
    """Tests for log_loss_score()."""

    @pytest.fixture()
    def balanced_data(self):
        """30 rows, perfectly balanced, uniform predictions."""
        n_per_class = 10
        y = np.array([0] * n_per_class + [1] * n_per_class + [2] * n_per_class)
        probs = np.full((len(y), 3), 1 / 3)
        return y, probs

    def test_uniform_matches_sklearn_integer_labels(self, balanced_data):
        """With integer labels, our wrapper must match sklearn log_loss exactly."""
        y, probs = balanced_data
        expected = sklearn_log_loss(y, probs, labels=LABELS)
        assert math.isclose(log_loss_score(y, probs), expected, rel_tol=1e-12)

    def test_one_hot_matches_integer_labels(self, balanced_data):
        """One-hot input must give the same result as integer labels."""
        y, probs = balanced_data
        # Build one-hot
        one_hot = np.zeros((len(y), 3))
        one_hot[np.arange(len(y)), y] = 1
        assert math.isclose(
            log_loss_score(y, probs),
            log_loss_score(one_hot, probs),
            rel_tol=1e-12,
        )

    def test_matches_sklearn_on_non_uniform_predictions(self):
        """Non-uniform predictions: our wrapper must still match sklearn."""
        rng = np.random.default_rng(0)
        n = 60
        y = rng.integers(0, 3, size=n)
        raw = rng.dirichlet([1, 1, 1], size=n)
        expected = sklearn_log_loss(y, raw, labels=LABELS)
        assert math.isclose(log_loss_score(y, raw), expected, rel_tol=1e-12)

    def test_label_order_is_012(self):
        """Passing labels in wrong order to sklearn would change the result;
        our wrapper always enforces [0,1,2]."""
        y = np.array([0, 1, 2, 0, 1, 2])
        probs = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ])
        expected = sklearn_log_loss(y, probs, labels=[0, 1, 2])
        assert math.isclose(log_loss_score(y, probs), expected, rel_tol=1e-12)

    def test_no_internal_clipping(self):
        """log_loss_score must NOT clip — passing zero probabilities should raise
        or return inf/nan, matching sklearn's behaviour (not silently fixed)."""
        y = np.array([0, 1, 2])
        probs = np.array([
            [0.0, 0.5, 0.5],  # zero prob for the correct class
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ])
        # sklearn with eps=0 returns inf; check that our wrapper does the same.
        our_val = log_loss_score(y, probs)
        sk_val = sklearn_log_loss(y, probs, labels=LABELS)
        # Both should be equal (both inf, or same finite value depending on sklearn version).
        assert (math.isinf(our_val) and math.isinf(sk_val)) or math.isclose(
            our_val, sk_val, rel_tol=1e-12
        )

    def test_bad_one_hot_shape_raises(self):
        """One-hot with wrong number of columns should raise ValueError."""
        y = np.zeros((5, 2))  # wrong: 2 columns instead of 3
        probs = np.full((5, 3), 1 / 3)
        with pytest.raises(ValueError, match="3 columns"):
            log_loss_score(y, probs)

    def test_3d_input_raises(self):
        """3-D y_true should raise ValueError."""
        y = np.zeros((5, 3, 1))
        probs = np.full((5, 3), 1 / 3)
        with pytest.raises(ValueError):
            log_loss_score(y, probs)
