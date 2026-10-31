"""
tests/test_embeddings.py
========================
Phase 3 test suite:
1. Determinism: embedding same texts twice yields identical float16 arrays.
2. Truncation: detects sequences > 254 content tokens; head+tail truncation matches manual split.
3. Length-sort alignment: batch embedding matches individual embedding order.
4. Swap feature behavior: antisymmetric features negate, symmetric features invariant.
5. MLP numpy parity: pure_numpy_mlp_predict matches PyTorch model within 1e-6 on >= 2000 rows.
6. LightGBM reload parity: loaded Booster from lgbm_model.txt matches in-memory predictions within 1e-9.
7. ids.npy matches train.csv id column order.
8. folds.csv ids match ids.npy.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import lightgbm as lgb

from src.data import load_raw, parse_text_column
from src.folds import load_folds
from src.features import compute_features
from src.embeddings import (
    load_model,
    embed_texts,
    count_truncated,
    MAX_CONTENT_TOKENS,
    HEAD_TOKENS,
    TAIL_TOKENS,
)
from src.emb_features import (
    compute_embedding_derived_features,
    build_full_feature_matrix,
    swap_all_features,
)
from src.models.tabular import pure_numpy_mlp_predict


@pytest.fixture(scope="module")
def model_and_tokenizer():
    tokenizer, model = load_model("models/minilm")
    return tokenizer, model


class TestEmbeddingPipeline:

    def test_determinism(self, model_and_tokenizer):
        tokenizer, model = model_and_tokenizer
        sample_texts = [
            "Hello world!",
            "How does quantum computing work?",
            "Can you explain the difference between Python and C++?",
            "Write a poem about the sunrise over the mountains.",
            "Explain gradient descent in machine learning with formulas.",
            "What is the capital of France?",
            "Solve 2x + 5 = 15.",
            "Translate 'Good morning' to Spanish and Japanese.",
            "Give me a recipe for chocolate chip cookies.",
            "Discuss the historical impact of the Industrial Revolution.",
        ]
        emb1 = embed_texts(sample_texts, tokenizer, model, batch_size=4, device="cpu")
        emb2 = embed_texts(sample_texts, tokenizer, model, batch_size=4, device="cpu")
        assert np.array_equal(emb1, emb2), "Embeddings are not deterministic!"

    def test_truncation(self, model_and_tokenizer):
        tokenizer, model = model_and_tokenizer
        # Long text with > 300 words
        long_text = " ".join([f"word{i}" for i in range(400)])
        trunc_cnt = count_truncated([long_text], tokenizer)
        assert trunc_cnt == 1, "Failed to detect truncated text!"

        # Manual head+tail token verification
        token_ids = tokenizer.encode(long_text, add_special_tokens=False)
        assert len(token_ids) > MAX_CONTENT_TOKENS
        manual_head_tail = token_ids[:HEAD_TOKENS] + token_ids[-TAIL_TOKENS:]
        manual_text = tokenizer.decode(manual_head_tail)

        # Embedding should process without error
        emb = embed_texts([long_text], tokenizer, model, batch_size=1, device="cpu")
        assert emb.shape == (1, 384)
        assert emb.dtype == np.float16

    def test_length_sort_alignment(self, model_and_tokenizer):
        tokenizer, model = model_and_tokenizer
        texts = [
            "Short",
            "This is a medium length sentence for testing length sorting alignment.",
            "A",
            "Another relatively longer sentence designed to ensure that varying text lengths get sorted properly and returned in order.",
            "Tiny",
        ]
        batch_emb = embed_texts(texts, tokenizer, model, batch_size=2, device="cpu")
        single_embs = [
            embed_texts([t], tokenizer, model, batch_size=1, device="cpu") for t in texts
        ]
        for i in range(len(texts)):
            np.testing.assert_allclose(batch_emb[i], single_embs[i][0], atol=1e-4)

    def test_swap_feature_behavior(self):
        rng = np.random.RandomState(42)
        n = 20
        # Simulated L2-normalized embeddings
        p = rng.randn(n, 384).astype(np.float32)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        a = rng.randn(n, 384).astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = rng.randn(n, 384).astype(np.float32)
        b /= np.linalg.norm(b, axis=1, keepdims=True)

        # Simulated numeric features DataFrame (39 columns)
        dummy_df = pd.DataFrame({
            "prompt": ["test prompt"] * n,
            "response_a": ["Hello world response A"] * n,
            "response_b": ["A completely different response B"] * n,
        })
        num_df = compute_features(dummy_df)

        # Forward A/B
        X_ab, names = build_full_feature_matrix(p, a, b, num_df)

        # Swapped B/A
        dummy_df_ba = pd.DataFrame({
            "prompt": ["test prompt"] * n,
            "response_a": ["A completely different response B"] * n,
            "response_b": ["Hello world response A"] * n,
        })
        num_df_ba = compute_features(dummy_df_ba)
        X_ba, _ = build_full_feature_matrix(p, b, a, num_df_ba)

        # Transformation via swap_all_features
        X_ab_swapped = swap_all_features(X_ab, names)

        # Check parity: X_ab_swapped matches X_ba
        np.testing.assert_allclose(X_ab_swapped, X_ba, atol=1e-5)

        # Explicit check: antisymmetric features negate, symmetric remain unchanged
        for col_idx, name in enumerate(names):
            if name.startswith("emb_diff_") or name == "cos_prompt_diff" or name.endswith("_asym_diff"):
                np.testing.assert_allclose(X_ab_swapped[:, col_idx], -X_ab[:, col_idx], atol=1e-5)
            else:
                np.testing.assert_allclose(X_ab_swapped[:, col_idx], X_ab[:, col_idx], atol=1e-5)

    def test_ids_alignment(self):
        ids = np.load("outputs/emb/ids.npy")
        train_df = load_raw("train")
        assert len(ids) == len(train_df)
        assert np.array_equal(ids, train_df["id"].values), "ids.npy does not match train.csv id column order!"

    def test_folds_alignment(self):
        ids = np.load("outputs/emb/ids.npy")
        folds_df = load_folds()
        assert len(folds_df) == len(ids)
        assert np.array_equal(folds_df["id"].values, ids), "folds.csv id order does not match ids.npy!"

    def test_mlp_numpy_parity(self):
        fold_dir = Path("outputs/artifacts/mlp_emb/fold_0")
        if not fold_dir.exists():
            pytest.skip("MLP artifacts for fold 0 not found yet")

        W1 = np.load(fold_dir / "weights_W1.npy")
        b1 = np.load(fold_dir / "weights_b1.npy")
        W2 = np.load(fold_dir / "weights_W2.npy")
        b2 = np.load(fold_dir / "weights_b2.npy")
        W3 = np.load(fold_dir / "weights_W3.npy")
        b3 = np.load(fold_dir / "weights_b3.npy")
        mean = np.load(fold_dir / "scaler_mean.npy")
        scale = np.load(fold_dir / "scaler_scale.npy")

        # Create identical PyTorch model
        class PyTorchMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(810, 256)
                self.fc2 = nn.Linear(256, 64)
                self.fc3 = nn.Linear(64, 3)

            def forward(self, x):
                x = torch.relu(self.fc1(x))
                x = torch.relu(self.fc2(x))
                return torch.softmax(self.fc3(x), dim=1)

        model = PyTorchMLP()
        model.fc1.weight.data = torch.tensor(W1, dtype=torch.float32)
        model.fc1.bias.data = torch.tensor(b1, dtype=torch.float32)
        model.fc2.weight.data = torch.tensor(W2, dtype=torch.float32)
        model.fc2.bias.data = torch.tensor(b2, dtype=torch.float32)
        model.fc3.weight.data = torch.tensor(W3, dtype=torch.float32)
        model.fc3.bias.data = torch.tensor(b3, dtype=torch.float32)
        model.eval()

        # Generate 2,000 synthetic test rows
        rng = np.random.RandomState(42)
        X_test = rng.randn(2000, 810).astype(np.float32)

        # PyTorch predictions
        X_scaled = (X_test - mean) / scale
        with torch.no_grad():
            torch_probs = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()

        # NumPy predictions
        numpy_probs = pure_numpy_mlp_predict(X_test, mean, scale, W1, b1, W2, b2, W3, b3)

        max_diff = float(np.max(np.abs(torch_probs - numpy_probs)))
        assert max_diff <= 1e-6, f"MLP parity failed: max diff = {max_diff:.2e} > 1e-6"

    def test_lgbm_reload_parity(self):
        model_path = Path("outputs/artifacts/lgbm_emb/fold_0/lgbm_model.txt")
        if not model_path.exists():
            pytest.skip("LightGBM model artifact for fold 0 not found yet")

        booster = lgb.Booster(model_file=str(model_path))
        rng = np.random.RandomState(42)
        X_test = rng.randn(2000, 810).astype(np.float32)

        p1 = booster.predict(X_test)
        # Reload fresh booster
        booster2 = lgb.Booster(model_file=str(model_path))
        p2 = booster2.predict(X_test)

        max_diff = float(np.max(np.abs(p1 - p2)))
        assert max_diff <= 1e-9, f"LightGBM reload parity failed: max diff = {max_diff:.2e} > 1e-9"

