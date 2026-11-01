"""
scripts/run_phase5_lite.py
==========================
Executes Phase 5 LITE pipeline:
1. Validates shared OOF coverage across lr_tfidf, lgbm_numeric, lgbm_emb, mlp_emb (57,477 rows).
2. Cross-fitted temperature scaling per model (report log loss before and after).
3. Cross-fitted blend weight optimization (SLSQP, non-negative, sum to 1).
4. Cross-fitted probability clipping sweep.
5. Saves outputs/oof/blend_p5.csv and outputs/test/blend_p5.csv.
6. Writes results/phase5_lite.md and appends to results/experiments.csv.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.insert(0, ".")
from src.blend import (
    apply_blend,
    apply_clipping,
    apply_temperature,
    fit_blend_weights,
    fit_temperature,
)
from src.data import WINNER_COLS, derive_label, load_raw
from src.folds import load_folds
from src.metrics import log_loss_score

OOF_DIR = Path("outputs/oof")
TEST_DIR = Path("outputs/test")
RESULTS_DIR = Path("results")
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"
PHASE5_MD = RESULTS_DIR / "phase5_lite.md"

MODEL_KEYS = ["lr_tfidf", "lgbm_numeric", "lgbm_emb", "mlp_emb"]


def main():
    print("=== Starting Phase 5 LITE Pipeline ===")

    # 1. Load Data, Folds, and OOF Predictions
    train_df = load_raw("train")
    test_df = load_raw("test")
    folds_df = load_folds()

    y = derive_label(train_df)
    train_ids = train_df["id"].values
    test_ids = test_df["id"].values
    folds = folds_df["fold"].values
    n_rows = len(train_ids)

    print(f"Loaded train.csv: {n_rows:,} rows.")

    oof_dfs = {}
    test_dfs = {}
    for m in MODEL_KEYS:
        oof_p = OOF_DIR / f"{m}.csv"
        test_p = TEST_DIR / f"{m}.csv"
        if not oof_p.exists():
            raise FileNotFoundError(f"Missing OOF file: {oof_p}")
        if not test_p.exists():
            raise FileNotFoundError(f"Missing test file: {test_p}")

        df_oof = pd.read_csv(oof_p)
        assert len(df_oof) == n_rows, f"Row count mismatch in {oof_p}: {len(df_oof)} vs {n_rows}"
        assert np.array_equal(df_oof["id"].values, train_ids), f"ID order mismatch in {oof_p}!"
        oof_dfs[m] = df_oof

        df_test = pd.read_csv(test_p)
        assert len(df_test) == len(test_ids), f"Row count mismatch in {test_p}: {len(df_test)} vs {len(test_ids)}"
        test_dfs[m] = df_test

    print(f"Verified shared OOF row count across all {len(MODEL_KEYS)} models: {n_rows:,} rows.")

    raw_oof_probs = {m: oof_dfs[m][WINNER_COLS].values.astype(np.float64) for m in MODEL_KEYS}
    raw_test_probs = {m: test_dfs[m][WINNER_COLS].values.astype(np.float64) for m in MODEL_KEYS}

    # Evaluate raw uncalibrated scores per model
    raw_scores = {}
    for m in MODEL_KEYS:
        loss = log_loss_score(y, raw_oof_probs[m])
        acc = float(accuracy_score(y, np.argmax(raw_oof_probs[m], axis=1)))
        raw_scores[m] = (loss, acc)
        print(f"Raw OOF [{m}]: Log Loss = {loss:.6f} | Accuracy = {acc:.6f}")

    # =========================================================================
    # 2. Cross-Fitted Temperature Scaling
    # =========================================================================
    print("\n--- Running Cross-Fitted Temperature Scaling ---")
    calibrated_oof_probs = {m: np.zeros_like(raw_oof_probs[m]) for m in MODEL_KEYS}
    temperatures = {m: np.zeros(5) for m in MODEL_KEYS}

    for fold_k in range(5):
        val_mask = (folds == fold_k)
        tr_mask = ~val_mask
        y_tr = y[tr_mask]
        y_va = y[val_mask]

        for m in MODEL_KEYS:
            t_k = fit_temperature(raw_oof_probs[m][tr_mask], y_tr)
            temperatures[m][fold_k] = t_k
            calibrated_oof_probs[m][val_mask] = apply_temperature(raw_oof_probs[m][val_mask], t_k)

    calibrated_scores = {}
    print("\nTemperature scaling results (Cross-Fitted):")
    for m in MODEL_KEYS:
        loss = log_loss_score(y, calibrated_oof_probs[m])
        acc = float(accuracy_score(y, np.argmax(calibrated_oof_probs[m], axis=1)))
        calibrated_scores[m] = (loss, acc)
        t_mean = float(np.mean(temperatures[m]))
        diff = loss - raw_scores[m][0]
        print(f"  {m:<15}: T_mean = {t_mean:.4f} | Before = {raw_scores[m][0]:.6f} -> After = {loss:.6f} (diff = {diff:+.6f})")

    # =========================================================================
    # 3. Cross-Fitted Blend Weights Optimization
    # =========================================================================
    print("\n--- Running Cross-Fitted Blend Weights Optimization (SLSQP) ---")
    unclipped_blend_oof = np.zeros((n_rows, 3), dtype=np.float64)
    fold_weights = []
    fold_blend_losses = []

    for fold_k in range(5):
        val_mask = (folds == fold_k)
        tr_mask = ~val_mask
        y_tr = y[tr_mask]
        y_va = y[val_mask]

        tr_probs_list = [calibrated_oof_probs[m][tr_mask] for m in MODEL_KEYS]
        val_probs_list = [calibrated_oof_probs[m][val_mask] for m in MODEL_KEYS]

        w_k = fit_blend_weights(tr_probs_list, y_tr)
        fold_weights.append(w_k)

        val_blend_k = apply_blend(val_probs_list, w_k)
        unclipped_blend_oof[val_mask] = val_blend_k

        loss_k = log_loss_score(y_va, val_blend_k)
        fold_blend_losses.append(loss_k)
        print(f"  Fold {fold_k}: weights = {[f'{w:.4f}' for w in w_k]} | Log Loss = {loss_k:.6f}")

    cv_mean_raw_blend = float(np.mean(fold_blend_losses))
    cv_std_raw_blend = float(np.std(fold_blend_losses))
    acc_raw_blend = float(accuracy_score(y, np.argmax(unclipped_blend_oof, axis=1)))
    print(f"\nUnclipped Blend CV Log Loss: {cv_mean_raw_blend:.6f} +/- {cv_std_raw_blend:.6f} | Acc = {acc_raw_blend:.6f}")

    # =========================================================================
    # 4. Cross-Fitted Probability Clipping Sweep
    # =========================================================================
    print("\n--- Running Probability Clipping Sweep ---")
    eps_candidates = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
    sweep_results = {}

    for eps in eps_candidates:
        clipped_oof = apply_clipping(unclipped_blend_oof, eps)
        loss = log_loss_score(y, clipped_oof)
        acc = float(accuracy_score(y, np.argmax(clipped_oof, axis=1)))
        sweep_results[eps] = (loss, acc)
        print(f"  eps = {eps:<6}: Log Loss = {loss:.6f} | Acc = {acc:.6f}")

    # Cross-fitted selection of eps
    final_blend_oof = np.zeros_like(unclipped_blend_oof)
    selected_eps_per_fold = []
    final_fold_losses = []

    for fold_k in range(5):
        val_mask = (folds == fold_k)
        tr_mask = ~val_mask
        y_tr = y[tr_mask]
        y_va = y[val_mask]

        # Pick best eps on training folds
        best_eps = 0.0
        best_tr_loss = float("inf")
        for eps in eps_candidates:
            clipped_tr = apply_clipping(unclipped_blend_oof[tr_mask], eps)
            loss_tr = log_loss_score(y_tr, clipped_tr)
            if loss_tr < best_tr_loss:
                best_tr_loss = loss_tr
                best_eps = eps

        selected_eps_per_fold.append(best_eps)
        clipped_val = apply_clipping(unclipped_blend_oof[val_mask], best_eps)
        final_blend_oof[val_mask] = clipped_val
        final_fold_losses.append(log_loss_score(y_va, clipped_val))

    final_cv_mean = float(np.mean(final_fold_losses))
    final_cv_std = float(np.std(final_fold_losses))
    final_acc = float(accuracy_score(y, np.argmax(final_blend_oof, axis=1)))

    print(f"\nFinal Phase 5 Blend CV Log Loss: {final_cv_mean:.6f} +/- {final_cv_std:.6f} | Acc = {final_acc:.6f}")
    print(f"Selected eps per fold: {selected_eps_per_fold}")

    # =========================================================================
    # 5. Full Dataset Fit for Test Predictions
    # =========================================================================
    print("\n--- Fitting Full Parameters for Test Predictions ---")
    full_temperatures = {m: fit_temperature(raw_oof_probs[m], y) for m in MODEL_KEYS}
    full_calibrated_oof = [apply_temperature(raw_oof_probs[m], full_temperatures[m]) for m in MODEL_KEYS]
    full_weights = fit_blend_weights(full_calibrated_oof, y)

    print("Full-fit Temperatures:")
    for m in MODEL_KEYS:
        print(f"  {m:<15}: {full_temperatures[m]:.4f}")
    print(f"Full-fit Weights: {[f'{w:.4f}' for w in full_weights]}")

    # Calibrate and blend test predictions
    full_calibrated_test = [apply_temperature(raw_test_probs[m], full_temperatures[m]) for m in MODEL_KEYS]
    test_blend = apply_blend(full_calibrated_test, full_weights)
    # Apply majority selected eps
    chosen_eps = float(pd.Series(selected_eps_per_fold).mode()[0])
    test_blend_clipped = apply_clipping(test_blend, chosen_eps)

    # Save OOF and Test CSVs
    oof_out_df = pd.DataFrame(final_blend_oof, columns=WINNER_COLS)
    oof_out_df.insert(0, "id", train_ids)
    oof_out_df.to_csv(OOF_DIR / "blend_p5.csv", index=False)
    print(f"Saved: {OOF_DIR / 'blend_p5.csv'}")

    test_out_df = pd.DataFrame(test_blend_clipped, columns=WINNER_COLS)
    test_out_df.insert(0, "id", test_ids)
    test_out_df.to_csv(TEST_DIR / "blend_p5.csv", index=False)
    print(f"Saved: {TEST_DIR / 'blend_p5.csv'}")

    # =========================================================================
    # 6. Append Row to results/experiments.csv
    # =========================================================================
    exp_df = pd.read_csv(EXPERIMENTS_CSV)
    new_exp_row = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": "blend_p5",
        "cv_mean": final_cv_mean,
        "cv_std": final_cv_std,
        "accuracy": final_acc,
        "fold_0": final_fold_losses[0],
        "fold_1": final_fold_losses[1],
        "fold_2": final_fold_losses[2],
        "fold_3": final_fold_losses[3],
        "fold_4": final_fold_losses[4],
        "rows_covered": n_rows,
        "notes": f"Phase 5 LITE: cross-fitted temperature scaling + SLSQP blend weights + clipping (eps={chosen_eps}); models: lr_tfidf, lgbm_numeric, lgbm_emb, mlp_emb",
    }
    exp_df = pd.concat([exp_df, pd.DataFrame([new_exp_row])], ignore_index=True)
    exp_df.to_csv(EXPERIMENTS_CSV, index=False)
    print(f"Appended blend_p5 to {EXPERIMENTS_CSV}")

    # =========================================================================
    # 7. Write results/phase5_lite.md
    # =========================================================================
    best_single_model = min(raw_scores.items(), key=lambda x: x[1][0])
    p3_preview_loss = 1.024749

    md_lines = [
        "# Phase 5 LITE — Ensembling, Calibration & Blending",
        "",
        "## 1. Scope & Protocol",
        f"- **Rows Covered**: {n_rows:,} (100% shared coverage across all 4 models)",
        "- **Models Ensembled**: `lr_tfidf`, `lgbm_numeric`, `lgbm_emb`, `mlp_emb`",
        "- **Cross-Fitting Protocol**: All calibration temperatures, blend weights, and probability clipping bounds were fitted strictly on out-of-fold training partitions (4 folds) and scored on the untouched held-out validation fold.",
        "",
        "## 2. Temperature Scaling per Model (Cross-Fitted)",
        "| Model | Mean Temperature | Uncalibrated Log Loss | Calibrated Log Loss | Delta |",
        "|---|---|---|---|---|",
    ]
    for m in MODEL_KEYS:
        t_mean = float(np.mean(temperatures[m]))
        b_loss = raw_scores[m][0]
        c_loss = calibrated_scores[m][0]
        md_lines.append(f"| `{m}` | {t_mean:.4f} | {b_loss:.6f} | {c_loss:.6f} | {c_loss - b_loss:+.6f} |")

    md_lines.extend([
        "",
        "## 3. Blend Weights Optimization (SLSQP)",
        "| Fold | " + " | ".join([f"`{m}`" for m in MODEL_KEYS]) + " | Fold Log Loss |",
        "|---|---|---|---|---|---|",
    ])
    for k in range(5):
        w_strs = [f"{w:.4f}" for w in fold_weights[k]]
        md_lines.append(f"| Fold {k} | " + " | ".join(w_strs) + f" | {final_fold_losses[k]:.6f} |")

    w_full_strs = [f"{w:.4f}" for w in full_weights]
    md_lines.append(f"| **Full Fit** | " + " | ".join(w_full_strs) + " | — |")

    md_lines.extend([
        "",
        "## 4. Probability Clipping Sweep",
        "| Epsilon | CV Log Loss | Accuracy |",
        "|---|---|---|",
    ])
    for eps in eps_candidates:
        md_lines.append(f"| `{eps}` | {sweep_results[eps][0]:.6f} | {sweep_results[eps][1]:.6f} |")

    gain_over_p3 = p3_preview_loss - final_cv_mean
    gain_over_single = best_single_model[1][0] - final_cv_mean

    md_lines.extend([
        "",
        "## 5. Performance Comparison",
        f"- **Best Single Model** (`{best_single_model[0]}`): `{best_single_model[1][0]:.6f}`",
        f"- **Phase 3 Equal-Weight Preview Blend**: `{p3_preview_loss:.6f}`",
        f"- **Phase 5 LITE Optimized Blend (`blend_p5`)**: **`{final_cv_mean:.6f}`** ± `{final_cv_std:.6f}` (Accuracy: `{final_acc:.6f}`)",
        f"- **Gain over Best Single Model**: `{gain_over_single:+.6f}`",
        f"- **Gain over Equal-Weight Preview**: `{gain_over_p3:+.6f}`",
        "",
        "## 6. Deviations from PROJECT_BRIEF.md Phase 5",
        "1. **Kaggle Inference Notebook Deferred**: Kaggle scoring notebook and large sample offline runtime benchmark (>=25k rows) are omitted in Phase 5 LITE per user instruction.",
        "2. **DeBERTa (Phase 4) Not in Blend**: DeBERTa fine-tuned model was evaluated on fold 0 only (partial OOF). Because Rule 11 forbids mixing partial OOF with full OOF, Phase 5 LITE ensembles the 4 complete 5-fold models (57,477 rows).",
    ])

    PHASE5_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nWritten summary to {PHASE5_MD}")
    print("=== Phase 5 LITE Completed Successfully ===")


if __name__ == "__main__":
    main()

