"""
scripts/make_folds.py
=====================
Generate data/processed/folds.csv ONCE from the unaugmented training data.

This script refuses to overwrite an existing folds.csv.
To regenerate, delete data/processed/folds.csv manually first.

Usage
-----
    python scripts/make_folds.py

Reads:  data/raw/train.csv
Writes: data/processed/folds.csv  (columns: id, prompt_hash, fold)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import WINNER_COLS, derive_label, load_raw
from src.folds import FOLDS_PATH, generate_folds


def main() -> None:
    print("=== make_folds.py ===")

    # ── Load train ──────────────────────────────────────────────────────────
    print("Loading data/raw/train.csv …")
    train = load_raw("train")
    print(f"  Loaded {len(train):,} rows, {len(train.columns)} columns.")

    # ── Derive labels ────────────────────────────────────────────────────────
    print("Deriving labels …")
    train["label"] = derive_label(train)

    # ── Identify id column ───────────────────────────────────────────────────
    if "id" not in train.columns:
        print("  No 'id' column found; using row index as id.")
        train = train.reset_index().rename(columns={"index": "id"})

    # ── Check for prompt column ──────────────────────────────────────────────
    if "prompt" not in train.columns:
        raise RuntimeError(
            "Expected a 'prompt' column in train.csv. "
            f"Available columns: {list(train.columns)}"
        )

    # ── Generate folds ───────────────────────────────────────────────────────
    print("Generating StratifiedGroupKFold (5 folds, seed=42, groups=prompt_hash) …")
    folds_df = generate_folds(train[["id", "prompt", "label"]], n_splits=5, seed=42)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\nSaved: {FOLDS_PATH}")
    print(f"  Total rows : {len(folds_df):,}")
    print(f"  Folds      : {sorted(folds_df['fold'].unique())}")
    sizes = folds_df.groupby("fold").size()
    print("  Per-fold sizes:")
    for fold, size in sizes.items():
        print(f"    Fold {fold}: {size:,} rows")

    # Integrity check: no prompt_hash in two folds.
    hash_fold_counts = folds_df.groupby("prompt_hash")["fold"].nunique()
    leaked = (hash_fold_counts > 1).sum()
    if leaked:
        print(f"\nWARNING: {leaked} prompt hashes appear in more than one fold!")
    else:
        print("\n[OK] No prompt hash appears in more than one fold.")

    print("\nmake_folds.py complete.")


if __name__ == "__main__":
    main()
