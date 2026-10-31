"""
tests/test_parity.py
====================
Parity and integrity tests for Phase 2:
1. Feature symmetry: antisymmetric features negate, symmetric/prompt features invariant.
2. Pure-Python TF-IDF and pure-NumPy LR parity: matches in-memory sklearn within 1e-6 on >=2,000 real rows.
3. Reloaded LightGBM parity: matches in-memory booster within 1e-9 on >=2,000 real rows.
4. Inference pipeline validation: valid schema, row sums = 1.0, no NaNs on arbitrary batch sizes.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data import derive_label, load_raw, parse_text_column
from src.features import compute_features, get_feature_names, swap_numeric_features
from src.folds import load_folds
from src.inference import Phase2InferencePipeline, PureTfidfVectorizer
from src.models.tabular import pure_numpy_lr_predict, swap_labels
from tests.conftest import requires_real_data


class TestFeatureProperties:
    """Mathematical verification of feature behavior under A/B swap."""

    def test_antisymmetric_and_symmetric_transformations(self):
        df_a = pd.DataFrame({
            "prompt": ["What is 2+2?", "Write Python code."],
            "response_a": ["It is 4.", "def foo():\n    return 42\n```"],
            "response_b": ["The answer is four! # Math", "None"],
        })
        df_b = pd.DataFrame({
            "prompt": df_a["prompt"],
            "response_a": df_a["response_b"],
            "response_b": df_a["response_a"],
        })

        feat_a = compute_features(df_a)
        feat_b = compute_features(df_b)
        names = get_feature_names()

        for name in names:
            val_a = feat_a[name].values
            val_b = feat_b[name].values
            if name.endswith("_asym_diff"):
                np.testing.assert_allclose(
                    val_b, -val_a, rtol=1e-5, err_msg=f"{name} did not negate under swap"
                )
            else:
                np.testing.assert_allclose(
                    val_b, val_a, rtol=1e-5, err_msg=f"{name} was not invariant under swap"
                )


@requires_real_data
class TestPhase2Parity:
    """Parity tests against real dataset."""

    @pytest.fixture(scope="class")
    @classmethod
    def train_data(cls):
        train = load_raw("train")
        folds = load_folds()
        return train.merge(folds[["id", "fold"]], on="id")

    def test_pure_numpy_lr_and_pure_tfidf_parity_on_2000_rows(self, train_data):
        """Exported pure-NumPy LR and pure-Python TF-IDF inference must match sklearn within 1e-6 on >=2,000 real rows."""
        sample = train_data.iloc[:2000].copy()
        resp_a = parse_text_column(sample["response_a"]).tolist()
        resp_b = parse_text_column(sample["response_b"]).tolist()

        feat_df = compute_features(sample)
        feat_names = get_feature_names()
        X_num = feat_df[feat_names].values
        y = derive_label(sample)

        # Fit reference sklearn vectorizer
        vec = TfidfVectorizer(max_features=1000, sublinear_tf=True, ngram_range=(1, 2))
        vec.fit(resp_a + resp_b)

        tfidf_a_sk = vec.transform(resp_a)
        tfidf_b_sk = vec.transform(resp_b)
        tfidf_diff_sk = tfidf_a_sk - tfidf_b_sk

        # Build PureTfidfVectorizer from reference
        pure_vec = PureTfidfVectorizer(
            vocab={str(k): int(v) for k, v in vec.vocabulary_.items()},
            idf=vec.idf_,
        )
        tfidf_diff_pure = pure_vec.transform_diff(resp_a, resp_b)

        # 1. Assert TF-IDF difference parity
        diff_tfidf = np.max(np.abs((tfidf_diff_sk - tfidf_diff_pure).toarray()))
        assert diff_tfidf < 1e-12, f"TF-IDF diff mismatch: {diff_tfidf:.2e}"

        # 2. Fit sklearn LR
        scaler = StandardScaler()
        X_num_sc = scaler.fit_transform(X_num)
        X_full_sk = hstack([X_num_sc, tfidf_diff_sk], format="csr")

        clf = LogisticRegression(C=0.2, max_iter=200, random_state=42)
        clf.fit(X_full_sk, y)

        probs_sklearn = clf.predict_proba(X_full_sk)

        # 3. Predict via pure-NumPy LR + pure TF-IDF
        probs_pure = pure_numpy_lr_predict(
            X_num, tfidf_diff_pure, scaler.mean_, scaler.scale_, clf.coef_, clf.intercept_
        )

        max_abs_diff = float(np.max(np.abs(probs_sklearn - probs_pure)))
        assert max_abs_diff < 1e-6, (
            f"Pure-NumPy LR parity failed: max abs diff {max_abs_diff:.2e} >= 1e-6"
        )

    def test_reloaded_lightgbm_booster_parity_on_2000_rows(self, train_data, tmp_path):
        """Reloaded LightGBM model file must match in-memory booster within 1e-9 on >=2,000 real rows."""
        sample = train_data.iloc[:2000].copy()
        feat_df = compute_features(sample)
        feat_names = get_feature_names()
        X_num = feat_df[feat_names].values
        y = derive_label(sample)

        dtrain = lgb.Dataset(X_num, label=y)
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "num_leaves": 15,
            "min_child_samples": 30,
            "learning_rate": 0.05,
            "random_state": 42,
            "verbosity": -1,
            "n_jobs": 4,
        }
        booster = lgb.train(params, dtrain, num_boost_round=50)

        # Save and reload via C++ native model file
        model_file = tmp_path / "test_lgbm.txt"
        booster.save_model(str(model_file))
        reloaded = lgb.Booster(model_file=str(model_file))

        probs_orig = booster.predict(X_num)
        probs_reloaded = reloaded.predict(X_num)

        max_abs_diff = float(np.max(np.abs(probs_orig - probs_reloaded)))
        assert max_abs_diff < 1e-9, (
            f"Reloaded LightGBM parity failed: max abs diff {max_abs_diff:.2e} >= 1e-9"
        )

    def test_inference_pipeline_execution(self, train_data):
        """Pipeline must run correctly on an arbitrary sample batch with exact schema and valid sums."""
        art_dir = Path("outputs/artifacts")
        if not (art_dir / "lr_tfidf").exists():
            pytest.skip("outputs/artifacts not yet populated.")

        pipeline = Phase2InferencePipeline(artifact_dir=art_dir)
        sample = train_data.iloc[:25].copy()
        sub = pipeline.predict_submission(sample)

        assert len(sub) == len(sample)
        assert list(sub.columns) == ["id", "winner_model_a", "winner_model_b", "winner_tie"]
        assert not sub.isna().any().any()

        probs = sub[["winner_model_a", "winner_model_b", "winner_tie"]].values
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
