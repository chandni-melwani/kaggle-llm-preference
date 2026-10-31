"""
src/emb_features.py
===================
Combines sentence embeddings and handcrafted tabular features for Phase 3 models.
Total feature dimensions: 810
- 384 antisymmetric embedding differences: emb_A - emb_B
- 384 symmetric absolute differences: |emb_A - emb_B|
- 1 antisymmetric cosine difference: cos(prompt, A) - cos(prompt, B)
- 1 symmetric absolute cosine difference: |cos(prompt, A) - cos(prompt, B)|
- 1 symmetric cosine similarity: cos(A, B)
- 39 Phase 2 numeric features (length, structure, lexical, prompt context)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import compute_features, get_feature_names, swap_numeric_features


def compute_embedding_derived_features(
    emb_prompt: np.ndarray,
    emb_a: np.ndarray,
    emb_b: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Compute 771 features derived from sentence embeddings.

    All input arrays are expected to be L2-normalized float arrays of shape [N, 384].
    """
    assert emb_prompt.shape[1] == 384
    assert emb_a.shape[1] == 384
    assert emb_b.shape[1] == 384
    assert emb_prompt.shape[0] == emb_a.shape[0] == emb_b.shape[0]

    # Convert to float32 for feature computation
    p = emb_prompt.astype(np.float32)
    a = emb_a.astype(np.float32)
    b = emb_b.astype(np.float32)

    diff = a - b                                          # [N, 384] antisymmetric
    abs_diff = np.abs(diff)                               # [N, 384] symmetric
    cos_pa = np.sum(p * a, axis=1, keepdims=True)         # [N, 1]
    cos_pb = np.sum(p * b, axis=1, keepdims=True)         # [N, 1]
    cos_p_diff = cos_pa - cos_pb                          # [N, 1] antisymmetric
    cos_p_abs_diff = np.abs(cos_p_diff)                   # [N, 1] symmetric
    cos_ab = np.sum(a * b, axis=1, keepdims=True)         # [N, 1] symmetric

    emb_feats = np.hstack([diff, abs_diff, cos_p_diff, cos_p_abs_diff, cos_ab])
    assert emb_feats.shape[1] == 771

    feature_names = (
        [f"emb_diff_{i}" for i in range(384)]
        + [f"emb_abs_diff_{i}" for i in range(384)]
        + ["cos_prompt_diff", "cos_prompt_abs_diff", "cos_a_b"]
    )
    return emb_feats, feature_names


def build_full_feature_matrix(
    emb_prompt: np.ndarray,
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    numeric_df: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    """Combine 771 embedding features and 39 numeric features into an [N, 810] array."""
    emb_feats, emb_names = compute_embedding_derived_features(emb_prompt, emb_a, emb_b)
    num_feats = numeric_df.values.astype(np.float32)
    num_names = list(numeric_df.columns)

    X = np.hstack([emb_feats, num_feats])
    names = emb_names + num_names
    assert X.shape[1] == 810
    return X, names


def swap_all_features(X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Apply exact A/B swap transformation to the combined 810 feature matrix.

    Antisymmetric features negate. Symmetric features remain unchanged.
    """
    X_sw = X.copy()
    for col_idx, name in enumerate(feature_names):
        if (
            name.startswith("emb_diff_")
            or name == "cos_prompt_diff"
            or name.endswith("_asym_diff")
        ):
            X_sw[:, col_idx] = -X_sw[:, col_idx]
    return X_sw

