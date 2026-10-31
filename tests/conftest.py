"""
tests/conftest.py
=================
Shared pytest fixtures.

Provides:
- small_train_df   : 12-row synthetic DataFrame mimicking train.csv schema
- small_folds_df   : pre-computed fold assignments for small_train_df (2 folds)
- data_available   : pytest mark that skips when data/raw/ files are missing
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAW_DIR = Path("data/raw")
_REQUIRED_RAW = ["train.csv", "test.csv", "sample_submission.csv"]


def _raw_data_present() -> bool:
    return all((RAW_DIR / f).exists() for f in _REQUIRED_RAW)


# ── Markers ───────────────────────────────────────────────────────────────────

requires_real_data = pytest.mark.skipif(
    not _raw_data_present(),
    reason=(
        "Real data files not found in data/raw/. "
        "Place train.csv, test.csv, and sample_submission.csv there and re-run."
    ),
)


# ── Synthetic fixtures ────────────────────────────────────────────────────────

@pytest.fixture()
def small_train_df() -> pd.DataFrame:
    """12-row synthetic DataFrame with 4 distinct prompts (3 rows each).

    Columns mirror the expected train.csv schema:
        id, prompt, response_a, response_b,
        winner_model_a, winner_model_b, winner_tie
    Labels cycle [A, B, tie, A, B, tie, ...] to give a balanced distribution.
    """
    rng = np.random.default_rng(42)
    prompts = [f"Prompt number {i}" for i in range(4)]  # 4 unique prompts
    records = []
    for i in range(12):
        prompt_idx = i % 4
        label = i % 3  # cycles 0,1,2
        records.append(
            {
                "id": i,
                "prompt": prompts[prompt_idx],
                "response_a": f"Response A for row {i}",
                "response_b": f"Response B for row {i}",
                "winner_model_a": 1 if label == 0 else 0,
                "winner_model_b": 1 if label == 1 else 0,
                "winner_tie": 1 if label == 2 else 0,
            }
        )
    return pd.DataFrame(records)


@pytest.fixture()
def small_folds_df(small_train_df) -> pd.DataFrame:
    """Pre-computed 2-fold assignment for small_train_df."""
    from src.data import derive_label
    from src.folds import generate_folds
    from src.folds import FOLDS_PATH

    df = small_train_df.copy()
    df["label"] = derive_label(df)

    # Temporarily disable the overwrite guard for tests.
    original_exists = FOLDS_PATH.exists()
    tmp_path = None
    if original_exists:
        import shutil
        tmp_path = FOLDS_PATH.with_suffix(".bak")
        shutil.move(str(FOLDS_PATH), str(tmp_path))

    try:
        folds = generate_folds(df[["id", "prompt", "label"]], n_splits=2, seed=42)
    finally:
        # Restore original folds.csv if it was moved.
        if tmp_path and tmp_path.exists():
            import shutil
            if FOLDS_PATH.exists():
                FOLDS_PATH.unlink()
            shutil.move(str(tmp_path), str(FOLDS_PATH))
        elif FOLDS_PATH.exists() and not original_exists:
            FOLDS_PATH.unlink()

    return folds
