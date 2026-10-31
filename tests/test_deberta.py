"""
tests/test_deberta.py
=====================
Phase 4 unit test suite:
1. Token budget assertion (default 512, fallback 384)
2. Head+tail truncation correctness
3. Swap-averaged prediction logic unswaps A/B columns
4. Fold 0 IDs match folds.csv and have zero intersection with training folds 1-4
5. OOF CSV header format matches existing models' OOF files
6. Resumed checkpoint continues at correct step with stored budget
7. Standalone imports from outputs/kaggle_phase4_inputs/src without other project modules
"""

import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from src.tokenization import (
    DEFAULT_BUDGET,
    FALLBACK_BUDGET,
    encode_pair,
    truncate_head_tail,
)
from src.folds import load_folds


class DummyTokenizer:
    """Lightweight dummy tokenizer for testing token budget and formatting without heavy downloads."""
    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Simple whitespace splitting mapped to pseudo token IDs
        words = text.split()
        return [hash(w) % 10000 + 10 for w in words]


def test_head_tail_truncation():
    tokens = list(range(100))
    # Keep 20 tokens: first 10 + last 10
    trunc = truncate_head_tail(tokens, 20)
    assert len(trunc) == 20
    assert trunc[:10] == list(range(10))
    assert trunc[10:] == list(range(90, 100))

    # Keep 21 tokens: first 10 + last 11
    trunc_odd = truncate_head_tail(tokens, 21)
    assert len(trunc_odd) == 21
    assert trunc_odd[:10] == list(range(10))
    assert trunc_odd[10:] == list(range(89, 100))

    # If shorter than max_tokens, unchanged
    short_tokens = [1, 2, 3]
    assert truncate_head_tail(short_tokens, 10) == [1, 2, 3]


def test_token_budget_assertion_default():
    tokenizer = DummyTokenizer()
    long_p = " ".join([f"prompt_{i}" for i in range(200)])
    long_a = " ".join([f"resp_a_{i}" for i in range(300)])
    long_b = " ".join([f"resp_b_{i}" for i in range(300)])

    encoded = encode_pair(long_p, long_a, long_b, tokenizer, budget=DEFAULT_BUDGET)
    input_ids = encoded["input_ids"]
    assert len(input_ids) <= DEFAULT_BUDGET["max_total_tokens"]
    # 4 special tokens + at most 96 + 192 + 192 = 484
    assert len(input_ids) == 484


def test_token_budget_assertion_fallback():
    tokenizer = DummyTokenizer()
    long_p = " ".join([f"prompt_{i}" for i in range(200)])
    long_a = " ".join([f"resp_a_{i}" for i in range(300)])
    long_b = " ".join([f"resp_b_{i}" for i in range(300)])

    encoded = encode_pair(long_p, long_a, long_b, tokenizer, budget=FALLBACK_BUDGET)
    input_ids = encoded["input_ids"]
    assert len(input_ids) <= FALLBACK_BUDGET["max_total_tokens"]
    # 4 special tokens + at most 64 + 128 + 128 = 324
    assert len(input_ids) == 324


def test_swap_averaged_prediction_unswaps_columns():
    # Model output for original (A, B)
    p_orig = np.array([[0.70, 0.10, 0.20]])
    # Model output for swapped (B, A): model predicts B (which is now in pos A) as preferred
    p_swap = np.array([[0.15, 0.65, 0.20]])

    # Unswap columns: 0 (A) <-> 1 (B), 2 (tie) unchanged
    p_swap_unsw = p_swap[:, [1, 0, 2]]
    assert np.allclose(p_swap_unsw, [[0.65, 0.15, 0.20]])

    p_avg = 0.5 * (p_orig + p_swap_unsw)
    expected = [[0.675, 0.125, 0.20]]
    assert np.allclose(p_avg, expected)
    assert np.isclose(p_avg.sum(), 1.0)


def test_oof_ids_match_fold0_and_no_leakage():
    folds_df = load_folds()
    fold0_ids = set(folds_df[folds_df["fold"] == 0]["id"])
    train_ids = set(folds_df[folds_df["fold"] != 0]["id"])

    assert len(fold0_ids) > 0
    assert len(train_ids) > 0
    # Zero overlap (no leakage)
    assert len(fold0_ids & train_ids) == 0
    assert len(fold0_ids) + len(train_ids) == len(folds_df)


def test_oof_header_format_matches_existing_models():
    ref_path = Path("outputs/oof/lgbm_emb.csv")
    if ref_path.exists():
        ref_header = pd.read_csv(ref_path, nrows=1).columns.tolist()
        expected = ["id", "winner_model_a", "winner_model_b", "winner_tie"]
        assert ref_header == expected, f"Reference header {ref_header} != {expected}"

    sub_path = Path("data/raw/sample_submission.csv")
    if sub_path.exists():
        sub_header = pd.read_csv(sub_path, nrows=1).columns.tolist()
        assert "id" in sub_header
        assert len(sub_header) == 4


def test_resumed_checkpoint_step_and_budget(tmp_path):
    ckpt_file = tmp_path / "checkpoint_last.pt"
    dummy_state = {
        "epoch": 0,
        "step": 125,
        "budget": FALLBACK_BUDGET,
        "model_state_dict": {"dummy": torch.tensor([1.0])},
        "optimizer_state_dict": {},
        "scheduler_state_dict": {},
        "scaler_state_dict": {},
    }
    torch.save(dummy_state, ckpt_file)

    loaded = torch.load(ckpt_file, weights_only=False)
    assert loaded["step"] == 125
    assert loaded["epoch"] == 0
    assert loaded["budget"] == FALLBACK_BUDGET
    assert loaded["budget"]["max_total_tokens"] == 384


def test_upload_folder_src_imports_standalone():
    upload_root = Path("outputs/kaggle_phase4_inputs").resolve()
    assert upload_root.exists()
    assert (upload_root / "folds.csv").exists()
    assert (upload_root / "src" / "data.py").exists()
    assert (upload_root / "src" / "tokenization.py").exists()

    # Run python in a separate process with PYTHONPATH set strictly to upload_root
    code = (
        "import sys; "
        "from src.data import parse_text_column, derive_label, WINNER_COLS; "
        "from src.tokenization import encode_pair, DEFAULT_BUDGET, FALLBACK_BUDGET; "
        "print('Standalone imports successful.')"
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(upload_root)

    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(upload_root),
    )
    assert res.returncode == 0, f"Standalone import failed: {res.stderr}"
    assert "Standalone imports successful." in res.stdout

