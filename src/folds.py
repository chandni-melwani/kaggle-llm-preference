"""
src/folds.py
============
Fold generation for the LLM preference project.

Design decisions (documented here per the brief)
-------------------------------------------------
1.  Prompt hashing is performed on the PARSED text (after parse_text_column),
    not on the raw CSV string.  This ensures that list-like multi-turn prompts
    and their plain-string equivalents hash to the same bucket.

2.  Normalisation applied BEFORE hashing:
        a. parse_text_column(series)  – flatten list-like, collapse whitespace
        b. .str.strip()               – remove any remaining leading/trailing space
        c. .str.lower()               – case-fold
        d. re.sub(r"\\s+", " ", ...)  – collapse any residual internal whitespace
    This means two prompts that differ only in case or surrounding whitespace
    are treated as the same prompt for grouping purposes.

3.  StratifiedGroupKFold with n_splits=5, random_state=42.
    - groups  = prompt_hash  →  tests generalisation to unseen prompts
    - y       = integer label [0=A, 1=B, 2=tie]
    This grouping is a deliberate design choice: if the same prompt appears in
    both train and validation it would inflate estimated generalisation.

4.  Folds are generated ONCE from the unaugmented training data and saved to
    data/processed/folds.csv.  Regeneration requires deleting folds.csv
    manually (guarded by generate_folds()).

Public API
----------
make_prompt_hash(prompt_series) -> pd.Series
    Return hex SHA-256 of the normalised prompt text.

generate_folds(df, n_splits=5, seed=42) -> pd.DataFrame
    Generate and save folds.csv; raises if file already exists.

load_folds() -> pd.DataFrame
    Load the saved folds.csv.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data import DATA_DIR, parse_text_column

FOLDS_PATH: Path = DATA_DIR / "folds.csv"
FOLDS_COLS: list[str] = ["id", "prompt_hash", "fold"]


def _normalise_for_hash(series: pd.Series) -> pd.Series:
    """Apply the canonical normalisation pipeline used before hashing.

    Normalisation steps (strictly performed here, not in parse_text_column):
        1. parse_text_column  – multi-turn turns joined with "\\n\\n"
        2. lower              – case-folding
        3. collapse & strip   – regex collapse runs of whitespace (spaces, tabs, newlines) to " ", then strip
    """
    parsed = parse_text_column(series)
    return parsed.str.lower().apply(
        lambda s: re.sub(r"\s+", " ", str(s)).strip()
    )


def make_prompt_hash(prompt_series: pd.Series) -> pd.Series:
    """Return a SHA-256 hex digest of the normalised prompt text.

    Hashing is performed AFTER applying the full normalisation pipeline
    (parse_text_column → strip → lower → whitespace-collapse) so that
    semantically identical prompts map to the same hash regardless of
    raw formatting.

    Parameters
    ----------
    prompt_series : pd.Series of str
        Raw prompt column from the DataFrame (may contain list-like strings).

    Returns
    -------
    pd.Series of str (64-char hex SHA-256 digests), same index.
    """
    normalised = _normalise_for_hash(prompt_series)
    return normalised.map(
        lambda s: hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()
    )


def generate_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate stratified group k-folds and save to data/processed/folds.csv.

    The function refuses to overwrite an existing folds.csv to ensure folds
    are generated exactly once.  Delete the file manually to regenerate.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: id (or index as id), prompt, label (int).
        'label' is the integer label [0=A, 1=B, 2=tie].
        'prompt' is the raw prompt column (before any normalisation).

    n_splits : int
        Number of folds.  Default 5.

    seed : int
        Random state for StratifiedGroupKFold.  Default 42.

    Returns
    -------
    pd.DataFrame with columns [id, prompt_hash, fold].

    Raises
    ------
    FileExistsError if data/processed/folds.csv already exists.
    ValueError if required columns are missing.
    """
    if FOLDS_PATH.exists():
        raise FileExistsError(
            f"{FOLDS_PATH} already exists. Delete it manually to regenerate folds."
        )

    required = {"id", "prompt", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    prompt_hash = make_prompt_hash(df["prompt"])
    y = df["label"].values
    groups = prompt_hash.values

    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_assignments = pd.Series(-1, index=df.index, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, y, groups)):
        fold_assignments.iloc[val_idx] = fold_idx

    folds_df = pd.DataFrame(
        {
            "id": df["id"].values,
            "prompt_hash": prompt_hash.values,
            "fold": fold_assignments.values,
        }
    )

    folds_df.to_csv(FOLDS_PATH, index=False, encoding="utf-8")
    return folds_df


def load_folds() -> pd.DataFrame:
    """Load data/processed/folds.csv.

    Returns
    -------
    pd.DataFrame with columns [id, prompt_hash, fold].

    Raises
    ------
    FileNotFoundError if folds.csv does not exist.
    """
    if not FOLDS_PATH.exists():
        raise FileNotFoundError(
            f"{FOLDS_PATH} not found. Run scripts/make_folds.py first."
        )
    return pd.read_csv(FOLDS_PATH, encoding="utf-8")
