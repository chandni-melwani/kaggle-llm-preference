"""
tests/test_folds.py
===================
Unit tests for src/folds.py.

Synthetic tests run always.
Real-data tests (marked requires_real_data) skip if data/raw/ is missing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.folds import FOLDS_COLS, FOLDS_PATH, make_prompt_hash
from tests.conftest import requires_real_data


class TestMakePromptHash:
    """Tests for make_prompt_hash()."""

    def test_identical_prompts_hash_equal(self):
        s = pd.Series(["Hello World", "Hello World"])
        hashes = make_prompt_hash(s)
        assert hashes.iloc[0] == hashes.iloc[1]

    def test_case_insensitive(self):
        s = pd.Series(["Hello World", "hello world", "HELLO WORLD"])
        hashes = make_prompt_hash(s)
        assert hashes.nunique() == 1, "All case variants should hash the same."

    def test_whitespace_collapsed(self):
        s = pd.Series(["hello   world", "hello world", "hello\tworld"])
        hashes = make_prompt_hash(s)
        assert hashes.nunique() == 1, "Whitespace variants should hash the same."

    def test_list_like_and_plain_equivalent(self):
        """A list-like prompt and its joined plain form should hash identically."""
        s = pd.Series(["['Turn 1', 'Turn 2']", "Turn 1 Turn 2"])
        hashes = make_prompt_hash(s)
        assert hashes.iloc[0] == hashes.iloc[1]

    def test_different_prompts_hash_differently(self):
        s = pd.Series(["Prompt A", "Prompt B"])
        hashes = make_prompt_hash(s)
        assert hashes.iloc[0] != hashes.iloc[1]

    def test_hash_length(self):
        """SHA-256 hex digest should be 64 characters."""
        s = pd.Series(["test prompt"])
        h = make_prompt_hash(s).iloc[0]
        assert len(h) == 64


class TestGenerateFolds:
    """Tests for generate_folds() using the synthetic fixture."""

    def test_folds_df_has_required_columns(self, small_folds_df):
        for col in FOLDS_COLS:
            assert col in small_folds_df.columns, f"Missing column: {col}"

    def test_no_prompt_hash_in_two_folds(self, small_folds_df):
        """Core integrity check: each prompt_hash appears in exactly one fold."""
        hash_fold_counts = (
            small_folds_df.groupby("prompt_hash")["fold"].nunique()
        )
        leaked = (hash_fold_counts > 1).sum()
        assert leaked == 0, (
            f"{leaked} prompt hashes appear in more than one fold."
        )

    def test_fold_count(self, small_folds_df):
        """Number of distinct fold ids should equal n_splits (2 for fixture)."""
        assert small_folds_df["fold"].nunique() == 2

    def test_every_row_assigned(self, small_folds_df, small_train_df):
        """Every training row must be assigned to exactly one fold."""
        assert len(small_folds_df) == len(small_train_df)

    def test_fold_values_are_integers(self, small_folds_df):
        # Fold values must be whole numbers (0, 1, ...).
        # CSV round-trip may produce float64; check all values are integer-valued.
        fold_vals = small_folds_df["fold"]
        assert fold_vals.apply(lambda x: float(x).is_integer()).all(), (
            f"Fold values are not all integers: {fold_vals.tolist()}"
        )


    def test_overwrite_guard(self, small_train_df, tmp_path, monkeypatch):
        """generate_folds() must raise FileExistsError if folds.csv exists."""
        import src.folds as folds_module
        fake_folds_path = tmp_path / "folds.csv"
        fake_folds_path.touch()
        monkeypatch.setattr(folds_module, "FOLDS_PATH", fake_folds_path)

        from src.data import derive_label
        df = small_train_df.copy()
        df["label"] = derive_label(df)

        with pytest.raises(FileExistsError):
            folds_module.generate_folds(df[["id", "prompt", "label"]], n_splits=2)


# ── Real-data tests ────────────────────────────────────────────────────────────

@requires_real_data
class TestRealFolds:
    """Tests on the real folds.csv.  Skipped if data/raw/ or folds.csv missing."""

    @pytest.fixture(scope="class")
    @classmethod
    def folds_df(cls):
        if not FOLDS_PATH.exists():
            pytest.skip(
                f"{FOLDS_PATH} not found. Run scripts/make_folds.py first."
            )
        from src.folds import load_folds
        return load_folds()

    @pytest.fixture(scope="class")
    @classmethod
    def train_df(cls):
        from src.data import load_raw
        return load_raw("train")

    def test_folds_covers_every_train_id_exactly_once(self, folds_df, train_df):
        assert "id" in train_df.columns, "No 'id' column in train.csv"
        train_ids = set(train_df["id"].astype(str))
        fold_ids = set(folds_df["id"].astype(str))
        missing = train_ids - fold_ids
        extra = fold_ids - train_ids
        assert not missing and not extra, (
            f"{len(missing)} train ids missing from folds; "
            f"{len(extra)} fold ids not in train."
        )
        assert folds_df["id"].duplicated().sum() == 0, (
            "Some train ids appear more than once in folds.csv"
        )

    def test_exactly_5_folds(self, folds_df):
        n = folds_df["fold"].nunique()
        assert n == 5, f"Expected 5 folds, got {n}"

    def test_no_prompt_hash_in_two_folds(self, folds_df):
        hash_fold_counts = folds_df.groupby("prompt_hash")["fold"].nunique()
        leaked = (hash_fold_counts > 1).sum()
        assert leaked == 0, (
            f"{leaked} prompt hashes appear in more than one fold — "
            "grouping integrity violated."
        )

    def test_per_fold_class_balance_within_tolerance(self, folds_df, train_df):
        """Each fold's class distribution should not deviate more than ±5 pp
        from the overall distribution (StratifiedGroupKFold best-effort)."""
        from src.data import derive_label, WINNER_COLS
        label_ser = pd.Series(
            derive_label(train_df), name="label"
        )
        if "id" not in train_df.columns:
            pytest.skip("No 'id' column in train.csv")

        label_df = train_df[["id"]].copy()
        label_df["label"] = label_ser.values
        merged = folds_df.merge(label_df, on="id", how="left")

        overall = merged["label"].value_counts(normalize=True).sort_index()
        tol = 0.05  # ±5 pp tolerance

        for fold_id in sorted(merged["fold"].unique()):
            fold_rows = merged[merged["fold"] == fold_id]
            fold_dist = fold_rows["label"].value_counts(normalize=True).reindex(
                [0, 1, 2], fill_value=0
            )
            for label_idx in [0, 1, 2]:
                diff = abs(fold_dist[label_idx] - overall.get(label_idx, 0))
                assert diff <= tol, (
                    f"Fold {fold_id}, label {label_idx}: class proportion "
                    f"{fold_dist[label_idx]:.3f} deviates {diff:.3f} from overall "
                    f"{overall.get(label_idx, 0):.3f} (tolerance {tol})."
                )

    def test_recomputed_prompt_hashes_match_folds_csv(self, folds_df, train_df):
        """Recomputed prompt hashes with patched code must equal data/processed/folds.csv exactly."""
        from src.folds import make_prompt_hash
        assert "prompt" in train_df.columns, "No 'prompt' column in train.csv"
        # Align on ID
        merged = train_df[["id", "prompt"]].merge(folds_df[["id", "prompt_hash"]], on="id")
        recomputed = make_prompt_hash(merged["prompt"])
        mismatches = (recomputed != merged["prompt_hash"]).sum()
        assert mismatches == 0, (
            f"{mismatches} recomputed prompt hashes do not match folds.csv exactly!"
        )
