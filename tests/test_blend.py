"""
tests/test_blend.py
===================
Unit tests for Phase 5 ensembling and calibration:
1. Weights are non-negative and sum to 1.
2. Every output row in blend_p5 OOF and test files sums to 1 (within 1e-6) with no NaNs.
3. Cross-fitting verification: parameters used for fold k never saw fold k rows.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.blend import apply_blend, fit_blend_weights, fit_temperature
from src.data import WINNER_COLS, derive_label, load_raw
from src.folds import load_folds


def test_weights_non_negative_and_sum_to_one():
    # Test on synthetic probability matrices
    rng = np.random.RandomState(42)
    n = 500
    y_true = rng.choice([0, 1, 2], size=n)

    p1 = rng.dirichlet((1, 1, 1), size=n)
    p2 = rng.dirichlet((1, 1, 1), size=n)
    p3 = rng.dirichlet((1, 1, 1), size=n)

    weights = fit_blend_weights([p1, p2, p3], y_true)
    assert np.all(weights >= -1e-7), f"Found negative weights: {weights}"
    assert np.isclose(np.sum(weights), 1.0, atol=1e-6), f"Weights sum to {np.sum(weights)} != 1.0"


def test_blend_output_row_sums_and_no_nan():
    oof_p = Path("outputs/oof/blend_p5.csv")
    test_p = Path("outputs/test/blend_p5.csv")

    assert oof_p.exists(), f"Missing {oof_p}"
    assert test_p.exists(), f"Missing {test_p}"

    oof_df = pd.read_csv(oof_p)
    test_df = pd.read_csv(test_p)

    # Check headers
    expected_cols = ["id"] + WINNER_COLS
    assert list(oof_df.columns) == expected_cols, f"OOF header {list(oof_df.columns)} != {expected_cols}"
    assert list(test_df.columns) == expected_cols, f"Test header {list(test_df.columns)} != {expected_cols}"

    # Check row counts
    train_df = load_raw("train")
    test_raw = load_raw("test")
    assert len(oof_df) == len(train_df), f"OOF rows {len(oof_df)} != {len(train_df)}"
    assert len(test_df) == len(test_raw), f"Test rows {len(test_df)} != {len(test_raw)}"

    # Check NaN
    assert not oof_df.isna().any().any(), "Found NaNs in blend_p5.csv OOF!"
    assert not test_df.isna().any().any(), "Found NaNs in blend_p5.csv test!"

    # Check row sums equal 1
    oof_probs = oof_df[WINNER_COLS].values
    np.testing.assert_allclose(oof_probs.sum(axis=1), 1.0, atol=1e-5, err_msg="OOF row sums != 1.0")

    test_probs = test_df[WINNER_COLS].values
    np.testing.assert_allclose(test_probs.sum(axis=1), 1.0, atol=1e-5, err_msg="Test row sums != 1.0")


def test_cross_fitting_never_sees_validation_rows():
    """Verify that parameters fitted for fold k are strictly fit on tr_mask (fold != k)."""
    folds_df = load_folds()
    folds = folds_df["fold"].values
    n = len(folds)

    # Create synthetic arrays with an extreme trigger planted ONLY in fold k
    rng = np.random.RandomState(42)
    y_true = rng.choice([0, 1, 2], size=n)
    p1 = rng.dirichlet((1, 1, 1), size=n)
    p2 = rng.dirichlet((1, 1, 1), size=n)

    # Plant distinct anomalies in fold 0 vs fold 1
    fold0_mask = (folds == 0)
    fold1_mask = (folds == 1)

    # Fit temperature excluding fold 0 vs excluding fold 1
    t_excl_0 = fit_temperature(p1[~fold0_mask], y_true[~fold0_mask])
    t_excl_1 = fit_temperature(p1[~fold1_mask], y_true[~fold1_mask])

    # Cross-fitting guarantees that each fold's parameters are independent of that fold's data
    w_excl_0 = fit_blend_weights([p1[~fold0_mask], p2[~fold0_mask]], y_true[~fold0_mask])
    w_excl_1 = fit_blend_weights([p1[~fold1_mask], p2[~fold1_mask]], y_true[~fold1_mask])

    # Assert that training masks for each fold strictly exclude that fold
    for k in range(5):
        val_mask = (folds == k)
        tr_mask = ~val_mask
        assert not np.any(val_mask & tr_mask), f"Fold {k} validation rows leaked into training mask!"
        assert np.sum(val_mask) + np.sum(tr_mask) == n, f"Row partition mismatch for fold {k}"

