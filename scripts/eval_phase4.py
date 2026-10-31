"""
scripts/eval_phase4.py
======================
Evaluates DeBERTa-v3-small fold 0 OOF predictions against existing Phase 1-3 models
restricted to the EXACT same fold-0 rows (fair comparison).
Logs the result to results/experiments.csv labelled partial with real rows_covered.
No retraining is performed.
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.insert(0, ".")
from src.data import WINNER_COLS, derive_label, load_raw
from src.folds import load_folds
from src.metrics import log_loss_score

EXPERIMENTS_CSV = Path("results/experiments.csv")
OOF_DIR = Path("outputs/oof")
KAGGLE_DIR = Path("outputs/kaggle")


def find_deberta_oof(custom_path: str | None = None) -> Path:
    if custom_path:
        p = Path(custom_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified path does not exist: {custom_path}")

    candidates = [
        KAGGLE_DIR / "deberta_fold0_oof.csv",
        OOF_DIR / "deberta_fold0_oof.csv",
        Path("deberta_fold0_oof.csv"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Could not find deberta_fold0_oof.csv! Place the Kaggle output in outputs/kaggle/ or specify --path."
    )


def evaluate_models_on_fold0(deberta_path: Path):
    print(f"Loading DeBERTa fold-0 OOF predictions from: {deberta_path}")
    train_df = load_raw("train")
    folds_df = load_folds()

    fold0_mask = (folds_df["fold"] == 0)
    fold0_ids = folds_df.loc[fold0_mask, "id"].values
    n_fold0 = len(fold0_ids)
    print(f"Fold 0 size derived from folds.csv: {n_fold0:,} rows.")

    # Match ground truth
    train_fold0 = train_df[train_df["id"].isin(fold0_ids)].set_index("id").loc[fold0_ids].reset_index()
    y_true_fold0 = derive_label(train_fold0)

    # 1. Load DeBERTa OOF
    deberta_df = pd.read_csv(deberta_path)
    # Check header
    ref_header = pd.read_csv(OOF_DIR / "lgbm_emb.csv", nrows=1).columns.tolist()
    assert list(deberta_df.columns) == ref_header, (
        f"Header mismatch: {list(deberta_df.columns)} vs expected {ref_header}"
    )

    # Align IDs
    assert len(deberta_df) == n_fold0, f"Row count mismatch: {len(deberta_df)} vs {n_fold0}"
    assert set(deberta_df["id"]) == set(fold0_ids), "DeBERTa OOF IDs do not match fold-0 IDs!"
    deberta_aligned = deberta_df.set_index("id").loc[fold0_ids].reset_index()

    deberta_probs = deberta_aligned[WINNER_COLS].values
    deberta_loss = log_loss_score(y_true_fold0, deberta_probs)
    deberta_acc = float(accuracy_score(y_true_fold0, np.argmax(deberta_probs, axis=1)))

    print(f"\nDeBERTa-v3-small (Fold 0 held-out): Log Loss = {deberta_loss:.6f} | Accuracy = {deberta_acc:.6f}")

    # 2. Score existing models on EXACT SAME fold-0 rows
    models_to_check = [
        ("lr_tfidf", OOF_DIR / "lr_tfidf.csv"),
        ("lgbm_numeric", OOF_DIR / "lgbm_numeric.csv"),
        ("lgbm_emb", OOF_DIR / "lgbm_emb.csv"),
        ("mlp_emb", OOF_DIR / "mlp_emb.csv"),
        ("equal_weight_blend_p3_preview", OOF_DIR / "equal_weight_blend_p3_preview.csv"),
    ]

    print("\n" + "=" * 70)
    print(f"{'Model (Fold 0 Slice)':<35} | {'Log Loss':<12} | {'Accuracy':<10}")
    print("-" * 70)

    results = []
    for m_name, m_path in models_to_check:
        if m_path.exists():
            df = pd.read_csv(m_path).set_index("id").loc[fold0_ids].reset_index()
            probs = df[WINNER_COLS].values
            loss = log_loss_score(y_true_fold0, probs)
            acc = float(accuracy_score(y_true_fold0, np.argmax(probs, axis=1)))
            print(f"{m_name:<35} | {loss:<12.6f} | {acc:<10.6f}")
            results.append((m_name, loss, acc))

    print(f"{'deberta_v3_small (Phase 4)':<35} | {deberta_loss:<12.6f} | {deberta_acc:<10.6f}")
    print("=" * 70)

    # 3. Log to results/experiments.csv
    exp_df = pd.read_csv(EXPERIMENTS_CSV)
    new_row = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": "deberta_v3_small_fold0_partial",
        "cv_mean": deberta_loss,
        "cv_std": 0.0,
        "accuracy": deberta_acc,
        "fold_0": deberta_loss,
        "fold_1": np.nan,
        "fold_2": np.nan,
        "fold_3": np.nan,
        "fold_4": np.nan,
        "rows_covered": n_fold0,
        "notes": f"DeBERTa-v3-small fine-tuned on folds 1-4; evaluated on fold 0 ({n_fold0} rows, partial OOF)",
    }
    exp_df = pd.concat([exp_df, pd.DataFrame([new_row])], ignore_index=True)
    exp_df.to_csv(EXPERIMENTS_CSV, index=False)
    print(f"\nLogged deberta_v3_small_fold0_partial ({n_fold0} rows) to {EXPERIMENTS_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default=None, help="Path to deberta_fold0_oof.csv")
    args = parser.parse_args()
    try:
        p = find_deberta_oof(args.path)
        evaluate_models_on_fold0(p)
    except FileNotFoundError as e:
        print(f"[INFO] {e}")
        print("Run scripts/eval_phase4.py --path <path> once Kaggle outputs are downloaded.")

