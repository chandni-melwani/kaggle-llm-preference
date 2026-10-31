"""
tests/test_data.py
==================
Unit tests for src/data.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import count_null_items, count_turns, derive_label, parse_text_column
from tests.conftest import requires_real_data


class TestParseTextColumn:
    """Tests for parse_text_column()."""

    def test_null_becomes_empty_string(self):
        s = pd.Series([None, float("nan"), pd.NA])
        result = parse_text_column(s)
        assert (result == "").all(), f"Expected all empty strings, got: {result.tolist()}"

    def test_empty_string_stays_empty(self):
        s = pd.Series(["", ""])
        result = parse_text_column(s)
        assert (result == "").all()

    def test_plain_string_passes_through(self):
        s = pd.Series(["Hello world", "foo bar"])
        result = parse_text_column(s)
        assert result.tolist() == ["Hello world", "foo bar"]

    def test_list_like_joined_with_double_newline(self):
        """A list literal or JSON array should be joined with double newlines."""
        s = pd.Series(["['Turn 1', 'Turn 2', 'Turn 3']"])
        result = parse_text_column(s)
        assert result.iloc[0] == "Turn 1\n\nTurn 2\n\nTurn 3"

    def test_preserves_internal_whitespace_and_newlines(self):
        """parse_text_column must preserve original spacing and newlines within turns."""
        s = pd.Series(["hello   world\t\tfoo\nsecond line"])
        result = parse_text_column(s)
        assert result.iloc[0] == "hello   world\t\tfoo\nsecond line"

    def test_numeric_value_becomes_string(self):
        # In a mixed-type pandas Series, integer 42 is stored as float64
        # and str(42.0) == '42.0'. parse_text_column preserves that faithfully.
        s = pd.Series([42, 3.14])
        result = parse_text_column(s)
        assert result.tolist() == ["42.0", "3.14"]

    def test_mixed_series(self):
        s = pd.Series([None, "plain text", "['multi', 'turn']", "  spaces  "])
        result = parse_text_column(s)
        assert result.tolist() == ["", "plain text", "multi\n\nturn", "  spaces  "]

    def test_list_with_null_items_maps_to_empty_string(self):
        s = pd.Series(['["hello", null, "world"]', "['foo', None, 'bar']"])
        result = parse_text_column(s)
        assert result.iloc[0] == "hello\n\n\n\nworld"
        assert result.iloc[1] == "foo\n\n\n\nbar"
        assert "None" not in result.iloc[0]
        assert "None" not in result.iloc[1]


class TestCountNullItems:
    """Tests for count_null_items() helper."""

    def test_count_null_items_in_lists(self):
        s = pd.Series(['["hello", null, "world"]', "['foo', None, None, 'bar']", '["plain"]'])
        assert count_null_items(s) == 3

    def test_no_null_items(self):
        s = pd.Series(['["a", "b"]', "plain text", None])
        assert count_null_items(s) == 0


class TestCountTurns:
    """Tests for count_turns() helper."""

    def test_null_and_empty(self):
        s = pd.Series([None, float("nan"), ""])
        assert count_turns(s).tolist() == [0, 0, 0]

    def test_plain_strings(self):
        s = pd.Series(["single turn", "turn with\nnewlines"])
        assert count_turns(s).tolist() == [1, 1]

    def test_multi_turn_list(self):
        s = pd.Series(["['turn 1', 'turn 2']", '["t1", "t2", "t3"]'])
        assert count_turns(s).tolist() == [2, 3]


class TestDeriveLabel:
    """Tests for derive_label()."""

    def _make_df(self, rows):
        return pd.DataFrame(
            rows,
            columns=["winner_model_a", "winner_model_b", "winner_tie"],
        )

    def test_model_a_wins(self):
        df = self._make_df([[1, 0, 0]])
        assert derive_label(df).tolist() == [0]

    def test_model_b_wins(self):
        df = self._make_df([[0, 1, 0]])
        assert derive_label(df).tolist() == [1]

    def test_tie(self):
        df = self._make_df([[0, 0, 1]])
        assert derive_label(df).tolist() == [2]

    def test_multiple_rows(self):
        df = self._make_df([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        assert derive_label(df).tolist() == [0, 1, 2]

    def test_zero_flags_raises(self):
        df = self._make_df([[0, 0, 0]])
        with pytest.raises(ValueError, match="exactly one winner flag"):
            derive_label(df)

    def test_two_flags_raises(self):
        df = self._make_df([[1, 1, 0]])
        with pytest.raises(ValueError, match="exactly one winner flag"):
            derive_label(df)

    def test_missing_column_raises(self):
        df = pd.DataFrame({"winner_model_a": [1], "winner_model_b": [0]})
        with pytest.raises(ValueError, match="missing"):
            derive_label(df)


# ── Real-data tests ────────────────────────────────────────────────────────────

@requires_real_data
class TestRealTrainData:
    """Tests on the actual train.csv.  Skipped if data/raw/ is not populated."""

    @pytest.fixture(scope="class")
    @classmethod
    def train_df(cls):
        from src.data import load_raw
        return load_raw("train")

    def test_all_rows_have_exactly_one_winner_flag(self, train_df):
        """Every row in train.csv must have exactly one winner flag = 1."""
        from src.data import WINNER_COLS
        flag_sum = train_df[WINNER_COLS].sum(axis=1)
        bad = (flag_sum != 1).sum()
        assert bad == 0, (
            f"{bad} rows do not have exactly one winner flag set to 1."
        )

    def test_train_ids_are_unique(self, train_df):
        """train.csv must have unique ids."""
        assert "id" in train_df.columns, "No 'id' column in train.csv"
        dup = train_df["id"].duplicated().sum()
        assert dup == 0, f"{dup} duplicate ids found in train.csv"


@requires_real_data
class TestRealSubmissionVsTest:
    """Cross-check sample_submission.csv against test.csv."""

    @pytest.fixture(scope="class")
    @classmethod
    def test_df(cls):
        from src.data import load_raw
        return load_raw("test")

    @pytest.fixture(scope="class")
    @classmethod
    def sub_df(cls):
        from src.data import load_raw
        return load_raw("sample_submission")

    def test_submission_ids_match_test_ids(self, test_df, sub_df):
        """sample_submission.csv ids must exactly match test.csv ids."""
        assert "id" in test_df.columns, "No 'id' column in test.csv"
        assert "id" in sub_df.columns, "No 'id' column in sample_submission.csv"
        test_ids = set(test_df["id"].astype(str))
        sub_ids = set(sub_df["id"].astype(str))
        only_test = test_ids - sub_ids
        only_sub = sub_ids - test_ids
        assert not only_test and not only_sub, (
            f"ID mismatch: {len(only_test)} ids only in test, "
            f"{len(only_sub)} ids only in sample_submission."
        )
