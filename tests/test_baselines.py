"""
tests/test_baselines.py
=======================
Unit and integration tests for Phase 1 baselines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import derive_label, load_raw
from src.folds import load_folds
from src.metrics import log_loss_score, uniform_log_loss
from src.models.baselines import (
    FEATURE_COLS,
    FEATURE_COLS_ANTISYMMETRIC,
    FEATURE_COLS_SYMMETRIC,
    compute_length_features,
    run_class_prior,
    run_length_logistic_regression,
    run_uniform,
    swap_features_and_labels,
)
from tests.conftest import requires_real_data


class TestFeatureSymmetry:
    """Tests verifying mathematical symmetry and antisymmetry properties."""

    def test_features_negate_and_stay_invariant_under_swap(self):
        df_orig = pd.DataFrame(
            {
                "response_a": ["Hello world! This is a longer text.", "Short."],
                "response_b": ["Short.", "Another longer response with more words!"],
            }
        )
        df_swapped = pd.DataFrame(
            {
                "response_a": df_orig["response_b"],
                "response_b": df_orig["response_a"],
            }
        )

        f_orig = compute_length_features(df_orig)
        f_swapped = compute_length_features(df_swapped)

        # Antisymmetric features must exactly negate
        for col in FEATURE_COLS_ANTISYMMETRIC:
            np.testing.assert_allclose(
                f_swapped[col].values,
                -f_orig[col].values,
                rtol=1e-6,
                err_msg=f"Antisymmetric feature {col} failed to negate under swap",
            )

        # Symmetric features must remain exactly unchanged
        for col in FEATURE_COLS_SYMMETRIC:
            np.testing.assert_allclose(
                f_swapped[col].values,
                f_orig[col].values,
                rtol=1e-6,
                err_msg=f"Symmetric feature {col} failed to stay invariant under swap",
            )

    def test_swap_features_and_labels_transformation(self):
        X = np.array([[1.5, 2.5, 3.5, 4.5, 10.0, 20.0]])
        y = np.array([0, 1, 2])
        X_rep = np.repeat(X, 3, axis=0)

        X_sw, y_sw = swap_features_and_labels(X_rep, y, FEATURE_COLS)

        # Antisymmetric: first 4 columns negated
        np.testing.assert_allclose(X_sw[:, :4], -X_rep[:, :4])
        # Symmetric: last 2 columns invariant
        np.testing.assert_allclose(X_sw[:, 4:], X_rep[:, 4:])

        # Labels: 0 -> 1, 1 -> 0, 2 -> 2
        assert list(y_sw) == [1, 0, 2]


@requires_real_data
class TestPhase1BaselinesRealData:
    """Integration tests on real dataset."""

    @pytest.fixture(scope="class")
    @classmethod
    def dataset(cls):
        train_df = load_raw("train")
        folds_df = load_folds()
        return train_df.merge(folds_df[["id", "fold"]], on="id")

    def test_validation_swap_invariance(self, dataset):
        """Scoring validation rows with A/B swapped and un-swapping predictions

        gives nearly the same log-loss (within 0.002).
        """
        fold_0_train = dataset[dataset["fold"] != 0]
        fold_0_val = dataset[dataset["fold"] == 0]

        X_tr = compute_length_features(fold_0_train)[FEATURE_COLS].values
        y_tr = derive_label(fold_0_train)

        X_tr_sw, y_tr_sw = swap_features_and_labels(X_tr, y_tr, FEATURE_COLS)
        X_tr_aug = np.vstack([X_tr, X_tr_sw])
        y_tr_aug = np.concatenate([y_tr, y_tr_sw])

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_aug)

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_tr_scaled, y_tr_aug)

        # 1. Original validation predictions and score
        X_va = compute_length_features(fold_0_val)[FEATURE_COLS].values
        y_va = derive_label(fold_0_val)
        probs_orig = clf.predict_proba(scaler.transform(X_va))
        score_orig = log_loss_score(y_va, probs_orig)

        # 2. Swapped validation inputs
        val_swapped = fold_0_val.copy()
        val_swapped["response_a"] = fold_0_val["response_b"]
        val_swapped["response_b"] = fold_0_val["response_a"]

        X_va_swapped = compute_length_features(val_swapped)[FEATURE_COLS].values
        probs_swapped_input = clf.predict_proba(scaler.transform(X_va_swapped))

        # Un-swap predictions: swap column 0 (A) and column 1 (B), keep 2 (tie)
        probs_unswapped = probs_swapped_input[:, [1, 0, 2]]
        score_unswapped = log_loss_score(y_va, probs_unswapped)

        diff = abs(score_orig - score_unswapped)
        assert diff <= 0.002, (
            f"Validation swap invariance violated: score_orig={score_orig:.6f}, "
            f"score_unswapped={score_unswapped:.6f}, diff={diff:.6f} > 0.002"
        )

    def test_oof_predictions_schema_and_completeness(self):
        """Verify saved OOF files exist, have 57,477 rows and sum to 1."""
        oof_dir = Path("outputs/oof")
        for model in ["uniform", "class_prior", "length_logistic_regression"]:
            oof_file = oof_dir / f"{model}.csv"
            if not oof_file.exists():
                pytest.skip(f"{oof_file} does not exist yet. Run scripts/run_phase1.py first.")

            df = pd.read_csv(oof_file)
            assert len(df) == 57477, f"Expected 57,477 rows in {model} OOF, got {len(df)}"
            expected_cols = ["id", "winner_model_a", "winner_model_b", "winner_tie"]
            assert list(df.columns) == expected_cols

            probs = df[["winner_model_a", "winner_model_b", "winner_tie"]].values
            np.testing.assert_allclose(
                probs.sum(axis=1),
                1.0,
                rtol=1e-5,
                err_msg=f"Probabilities do not sum to 1 in {model}",
            )
