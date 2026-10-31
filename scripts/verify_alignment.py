"""
scripts/verify_alignment.py
===========================
Verifies that ids.npy matches train.csv and that folds.csv aligns with ids.npy.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data import load_raw
from src.folds import load_folds

def main():
    train_df = load_raw("train")
    folds_df = load_folds()
    ids = np.load("outputs/emb/ids.npy")
    test_ids = np.load("outputs/emb/test_ids.npy")
    test_df = load_raw("test")

    # 1. ids.npy matches train.csv id column order
    assert len(ids) == len(train_df), f"Length mismatch: {len(ids)} vs {len(train_df)}"
    assert np.array_equal(ids, train_df["id"].values), "ids.npy does not match train.csv id column order!"
    print("[OK] ids.npy exactly matches train.csv id column order.")

    # 2. test_ids.npy matches test.csv
    assert len(test_ids) == len(test_df), f"Length mismatch: {len(test_ids)} vs {len(test_df)}"
    assert np.array_equal(test_ids, test_df["id"].values), "test_ids.npy does not match test.csv id column order!"
    print("[OK] test_ids.npy exactly matches test.csv id column order.")

    # 3. folds.csv ids are identical set and line up
    assert set(folds_df["id"]) == set(ids), "folds.csv id set does not match train ids!"
    # Check if folds.csv matches train row-for-row or need merge
    in_order = np.array_equal(folds_df["id"].values, ids)
    print(f"[INFO] folds.csv is row-for-row identical order: {in_order}")
    print("[OK] All alignment checks passed.")

if __name__ == "__main__":
    main()

