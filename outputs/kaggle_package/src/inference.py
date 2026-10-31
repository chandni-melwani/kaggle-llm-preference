"""
src/inference.py
================
Offline Kaggle inference pipeline for Phase 2.
Runs on any row count with zero internet access and zero scikit-learn dependency.
Loads exported pure-NumPy LR parameters, pure-Python TF-IDF parameters,
and native LightGBM booster text models across all 5 folds.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.data import parse_text_column
from src.features import compute_features, get_feature_names, swap_numeric_features
from src.models.tabular import pure_numpy_lr_predict


class PureTfidfVectorizer:
    """Pure Python/SciPy TF-IDF vectorizer matching scikit-learn TfidfVectorizer

    configured with sublinear_tf=True, ngram_range=(1, 2), norm='l2',
    token_pattern=r'(?u)\\b\\w\\w+\\b'.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        idf: np.ndarray,
        config: dict | None = None,
    ) -> None:
        self.vocab = vocab
        self.idf = idf
        self.config = config or {
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "norm": "l2",
        }
        self.token_pattern = re.compile(r"(?u)\b\w\w+\b")
        self.vocab_size = len(vocab)

    @classmethod
    def load(cls, fold_dir: Path) -> "PureTfidfVectorizer":
        with open(fold_dir / "vocab.json", "r", encoding="utf-8") as f:
            vocab = json.load(f)
        idf = np.load(fold_dir / "idf.npy")
        config = None
        cfg_path = fold_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        return cls(vocab=vocab, idf=idf, config=config)

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        """Transform an iterable of raw text strings into a CSR matrix."""
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []

        vocab = self.vocab
        idf = self.idf
        token_pat = self.token_pattern

        for text in texts:
            tokens = token_pat.findall(text.lower())
            term_counts: dict[int, int] = {}

            # Unigrams
            for t in tokens:
                idx = vocab.get(t)
                if idx is not None:
                    term_counts[idx] = term_counts.get(idx, 0) + 1

            # Bigrams
            for i in range(len(tokens) - 1):
                bg = f"{tokens[i]} {tokens[i+1]}"
                idx = vocab.get(bg)
                if idx is not None:
                    term_counts[idx] = term_counts.get(idx, 0) + 1

            # Sublinear TF and IDF
            row_norm_sq = 0.0
            row_items: list[tuple[int, float]] = []
            for idx in sorted(term_counts.keys()):
                cnt = term_counts[idx]
                val = (1.0 + math.log(cnt)) * float(idf[idx])
                row_norm_sq += val * val
                row_items.append((idx, val))

            # L2 normalisation
            norm = math.sqrt(row_norm_sq) if row_norm_sq > 0.0 else 1.0
            for idx, val in row_items:
                indices.append(idx)
                data.append(val / norm)
            indptr.append(len(indices))

        return csr_matrix(
            (data, indices, indptr),
            shape=(len(texts), self.vocab_size),
            dtype=np.float64,
        )

    def transform_diff(self, texts_a: Sequence[str], texts_b: Sequence[str]) -> csr_matrix:
        """Compute tfidf(A) - tfidf(B) directly."""
        return self.transform(texts_a) - self.transform(texts_b)


def find_artifact_dir() -> Path:
    """Locate artifact root locally or under /kaggle/input."""
    candidates = [
        Path("/kaggle/input/phase2-artifacts"),
        Path("/kaggle/input/kaggle-llm-preference-artifacts"),
        Path("/kaggle/input/phase2-tabular-artifacts"),
        Path("outputs/kaggle_package/artifacts"),
        Path("outputs/artifacts"),
        Path("../outputs/artifacts"),
    ]
    for p in candidates:
        if p.exists() and (p / "lr_tfidf").exists():
            return p
    # Fallback search under /kaggle/input
    if Path("/kaggle/input").exists():
        for root, dirs, _ in os.walk("/kaggle/input"):
            if "lr_tfidf" in dirs:
                return Path(root)
    return Path("outputs/artifacts")


class Phase2InferencePipeline:
    """Production inference pipeline using 50/50 blend of 5-fold LR+TFIDF and LightGBM."""

    def __init__(self, artifact_dir: Path | None = None) -> None:
        self.artifact_dir = artifact_dir or find_artifact_dir()
        self.feat_names = get_feature_names()
        self.lr_artifacts = []
        self.lgb_boosters = []
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        # Load 5 folds of pure-NumPy LR + pure-Python TF-IDF
        lr_dir = self.artifact_dir / "lr_tfidf"
        for fold in range(5):
            f_dir = lr_dir / f"fold_{fold}"
            mean = np.load(f_dir / "scaler_mean.npy")
            scale = np.load(f_dir / "scaler_scale.npy")
            coef = np.load(f_dir / "lr_coef.npy")
            intercept = np.load(f_dir / "lr_intercept.npy")
            vec = PureTfidfVectorizer.load(f_dir)
            self.lr_artifacts.append((mean, scale, coef, intercept, vec))

        # Load 5 folds of native LightGBM boosters
        lgb_dir = self.artifact_dir / "lgbm"
        for fold in range(5):
            f_dir = lgb_dir / f"fold_{fold}"
            booster = lgb.Booster(model_file=str(f_dir / "lgbm_model.txt"))
            self.lgb_boosters.append(booster)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Generate 50/50 blend probabilities with test-time swap averaging."""
        n_rows = len(df)
        if n_rows == 0:
            return np.zeros((0, 3))

        # 1. Feature extraction using exact shared src functions
        resp_a = parse_text_column(df["response_a"]).tolist()
        resp_b = parse_text_column(df["response_b"]).tolist()
        feat_df = compute_features(df)
        X_num = feat_df[self.feat_names].values
        X_num_sw = swap_numeric_features(X_num, self.feat_names)

        lr_preds = np.zeros((n_rows, 3))
        lgb_preds = np.zeros((n_rows, 3))
        n_folds = len(self.lr_artifacts)

        # 2. Score LR across 5 folds
        for mean, scale, coef, intercept, vec in self.lr_artifacts:
            tfidf_diff = vec.transform_diff(resp_a, resp_b)

            p1 = pure_numpy_lr_predict(X_num, tfidf_diff, mean, scale, coef, intercept)
            p2 = pure_numpy_lr_predict(X_num_sw, -tfidf_diff, mean, scale, coef, intercept)[:, [1, 0, 2]]
            lr_preds += 0.5 * (p1 + p2) / n_folds

        # 3. Score LightGBM across 5 folds
        for booster in self.lgb_boosters:
            p1 = booster.predict(X_num)
            p2 = booster.predict(X_num_sw)[:, [1, 0, 2]]
            lgb_preds += 0.5 * (p1 + p2) / n_folds

        # 4. Fixed 50/50 blend
        blend_probs = 0.5 * lr_preds + 0.5 * lgb_preds
        # Normalise defensively
        blend_probs = blend_probs / np.sum(blend_probs, axis=1, keepdims=True)
        return blend_probs

    def predict_submission(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return formatted submission DataFrame with id and winner columns."""
        probs = self.predict_proba(df)
        sub = pd.DataFrame({
            "id": df["id"],
            "winner_model_a": probs[:, 0],
            "winner_model_b": probs[:, 1],
            "winner_tie": probs[:, 2],
        })
        # Strict validation
        assert len(sub) == len(df), f"Expected {len(df)} rows, got {len(sub)}"
        assert list(sub.columns) == ["id", "winner_model_a", "winner_model_b", "winner_tie"]
        assert not sub.isna().any().any(), "Found NaNs in submission output!"
        return sub
