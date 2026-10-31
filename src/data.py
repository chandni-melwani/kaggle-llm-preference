"""
src/data.py
===========
Data loading and label derivation for the LLM preference project.

Label index order everywhere: [A=0, B=1, tie=2].

Public API
----------
RAW_DIR : Path
DATA_DIR : Path

WINNER_COLS : list[str]
    The three winner flag columns as derived from train.csv.
LABEL_MAP : dict[str, int]
    Maps each winner column name → integer label index.

load_raw(split) -> pd.DataFrame
    Read data/raw/{split}.csv with UTF-8 encoding.

parse_text_column(series) -> pd.Series
    Normalise a text column that may contain list-like strings (multi-turn).
    Nulls and empties → "".

derive_label(df) -> pd.Series
    Confirm exactly one winner flag per row; return integer label series.
"""

from __future__ import annotations

import ast
import json
import re
import warnings
from pathlib import Path

import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
RAW_DIR: Path = Path("data/raw")
DATA_DIR: Path = Path("data/processed")

# ── Expected winner columns (canonical order: A=0, B=1, tie=2) ────────────────
# These are the column names as found in train.csv.
# derive_label() verifies they all exist and that exactly one is 1 per row.
WINNER_COLS: list[str] = ["winner_model_a", "winner_model_b", "winner_tie"]

LABEL_MAP: dict[str, int] = {
    "winner_model_a": 0,  # A preferred
    "winner_model_b": 1,  # B preferred
    "winner_tie": 2,      # tie
}


# ── I/O ───────────────────────────────────────────────────────────────────────

def load_raw(split: str) -> pd.DataFrame:
    """Load data/raw/{split}.csv with UTF-8 encoding.

    Parameters
    ----------
    split : str
        One of "train", "test", "sample_submission".

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError if the file does not exist.
    """
    path = RAW_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {path}. "
            "Place the Kaggle CSV files in data/raw/ before running."
        )
    return pd.read_csv(path, encoding="utf-8")


# ── Text normalisation ────────────────────────────────────────────────────────

def _try_parse_list(value: str) -> list[str] | None:
    """Attempt to parse a JSON array or Python list literal from a string.

    Returns the list of strings if successful, else None.
    JSON null and Python None items are mapped to "" (never the string "None").
    """
    stripped = value.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return ["" if item is None else str(item) for item in parsed]
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", (SyntaxWarning, DeprecationWarning))
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                return ["" if item is None else str(item) for item in parsed]
    except (ValueError, SyntaxError, MemoryError):
        pass
    return None


def count_null_items(series: pd.Series) -> int:
    """Count the total number of JSON null / Python None items across all list cells."""
    null_count = 0
    for val in series:
        if pd.isna(val):
            continue
        text = str(val).strip()
        if not (text.startswith("[") and text.endswith("]")):
            continue
        try:
            parsed = json.loads(text)
        except Exception:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", (SyntaxWarning, DeprecationWarning))
                    parsed = ast.literal_eval(text)
            except Exception:
                continue
        if isinstance(parsed, list):
            for item in parsed:
                if item is None:
                    null_count += 1
    return null_count


def parse_text_column(series: pd.Series) -> pd.Series:
    """Normalise a text column that may contain list-like (multi-turn) strings.

    Treatment:
    - NaN / None → ""
    - Numeric values → str
    - String that parses as a Python list or JSON array → items joined with "\\n\\n"
    - Plain string → used as-is (preserves newlines and original spacing within turns)
    - No whitespace collapsing.

    Parameters
    ----------
    series : pd.Series

    Returns
    -------
    pd.Series of str, same index.
    """
    def _parse_val(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (int, float)):
            return str(value)
        text = str(value)
        parsed = _try_parse_list(text)
        if parsed is not None:
            return "\n\n".join(parsed)
        return text

    return series.map(_parse_val)


def count_turns(series: pd.Series) -> pd.Series:
    """Return the number of turns per cell in a text column.

    - Null / empty string -> 0
    - List-like string -> length of the parsed list
    - Plain non-empty string / scalar -> 1

    Parameters
    ----------
    series : pd.Series

    Returns
    -------
    pd.Series of int, same index.
    """
    def _count(value) -> int:
        if pd.isna(value):
            return 0
        if isinstance(value, (int, float)):
            return 1
        text = str(value)
        if not text:
            return 0
        parsed = _try_parse_list(text)
        if parsed is not None:
            return len(parsed)
        return 1

    return series.map(_count).astype(int)


# ── Label derivation ──────────────────────────────────────────────────────────

def derive_label(df: pd.DataFrame) -> pd.Series:
    """Derive integer label [0=A, 1=B, 2=tie] from winner flag columns.

    Validates:
    - All three winner columns are present.
    - Every row has exactly one flag equal to 1 (no ambiguous or missing labels).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: winner_model_a, winner_model_b, winner_tie.

    Returns
    -------
    pd.Series of int (0, 1, or 2), same index as df.

    Raises
    ------
    ValueError if any validation fails.
    """
    missing = [c for c in WINNER_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Winner columns missing from DataFrame: {missing}")

    flag_sum = df[WINNER_COLS].sum(axis=1)
    bad = (flag_sum != 1).sum()
    if bad > 0:
        raise ValueError(
            f"{bad} rows do not have exactly one winner flag set to 1. "
            "Check the data for nulls or multi-label rows."
        )

    # argmax gives the column index (0, 1, 2) corresponding to the 1 flag.
    return df[WINNER_COLS].values.argmax(axis=1)
