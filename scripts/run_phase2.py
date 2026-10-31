"""
scripts/run_phase2.py
=====================
Phase 2 Execution Driver:
1. Cumulative feature ablations (length -> +structure -> +lexical -> +prompt -> +TF-IDF)
2. Full inner-split tuned final models: lr_tfidf and lgbm_numeric
3. Fixed 50/50 probability blend (blend_50_50)
4. Export of pure-NumPy and native LightGBM artifacts
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import derive_label, load_raw, parse_text_column
from src.features import compute_features, get_feature_names, swap_numeric_features
from src.folds import load_folds
from src.metrics import log_loss_score
from src.models.tabular import (
    pure_numpy_lr_predict,
    run_inner_lgbm_tuning,
    run_inner_lr_tuning,
    swap_labels,
)

OOF_DIR = Path("outputs/oof")
TEST_DIR = Path("outputs/test")
ARTIFACTS_DIR = Path("outputs/artifacts")
RESULTS_DIR = Path("results")
EXP_LOG_PATH = RESULTS_DIR / "experiments.csv"


def log_experiment(
    model_name: str,
    fold_scores: list[float],
    accuracy: float,
    rows_covered: int,
    notes: str,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_mean = float(np.mean(fold_scores))
    cv_std = float(np.std(fold_scores))
    row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "model_name": model_name,
        "cv_mean": f"{cv_mean:.6f}",
        "cv_std": f"{cv_std:.6f}",
        "accuracy": f"{accuracy:.6f}",
        "fold_0": f"{fold_scores[0]:.6f}",
        "fold_1": f"{fold_scores[1]:.6f}",
        "fold_2": f"{fold_scores[2]:.6f}",
        "fold_3": f"{fold_scores[3]:.6f}",
        "fold_4": f"{fold_scores[4]:.6f}",
        "rows_covered": rows_covered,
        "notes": notes,
    }
    df_row = pd.DataFrame([row])
    if EXP_LOG_PATH.exists():
        df_row.to_csv(EXP_LOG_PATH, mode="a", header=False, index=False)
    else:
        df_row.to_csv(EXP_LOG_PATH, mode="w", header=True, index=False)


def save_pred_dfs(name: str, oof_probs: np.ndarray, test_probs: np.ndarray, train_ids: Sequence, test_ids: Sequence) -> None:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    oof_df = pd.DataFrame({
        "id": train_ids,
        "winner_model_a": oof_probs[:, 0],
        "winner_model_b": oof_probs[:, 1],
        "winner_tie": oof_probs[:, 2],
    })
    test_df = pd.DataFrame({
        "id": test_ids,
        "winner_model_a": test_probs[:, 0],
        "winner_model_b": test_probs[:, 1],
        "winner_tie": test_probs[:, 2],
    })
    oof_df.to_csv(OOF_DIR / f"{name}.csv", index=False)
    test_df.to_csv(TEST_DIR / f"{name}.csv", index=False)


def run_ablations(
    merged: pd.DataFrame,
    y_true: np.ndarray,
    folds: list[int],
) -> None:
    print("\n--- Running Cumulative Feature Ablations ---")
    stages = [
        ("ablation_length", ["length"]),
        ("ablation_length_struct", ["length", "structure"]),
        ("ablation_length_struct_lex", ["length", "structure", "lexical"]),
        ("ablation_all_numeric", ["length", "structure", "lexical", "prompt"]),
    ]

    for stage_name, groups in stages:
        feat_df = compute_features(merged, include_groups=groups)
        feat_names = get_feature_names(include_groups=groups)
        X_num = feat_df[feat_names].values

        # 1. Logistic Regression fixed config C=0.2
        lr_scores = []
        lr_preds = np.zeros((len(merged), 3))
        for fold in folds:
            tr_mask = (merged["fold"] != fold).values
            va_mask = (merged["fold"] == fold).values

            X_tr, y_tr = X_num[tr_mask], y_true[tr_mask]
            X_va, y_va = X_num[va_mask], y_true[va_mask]

            X_tr_sw = swap_numeric_features(X_tr, feat_names)
            X_tr_aug = np.vstack([X_tr, X_tr_sw])
            y_tr_aug = np.concatenate([y_tr, swap_labels(y_tr)])

            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr_aug)
            X_va_sc = scaler.transform(X_va)

            clf = LogisticRegression(C=0.2, max_iter=400, random_state=42)
            clf.fit(X_tr_sc, y_tr_aug)

            # Swap-averaged validation prediction
            X_va_sw_sc = scaler.transform(swap_numeric_features(X_va, feat_names))
            p1 = clf.predict_proba(X_va_sc)
            p2 = clf.predict_proba(X_va_sw_sc)[:, [1, 0, 2]]
            p_val = 0.5 * (p1 + p2)

            lr_preds[va_mask] = p_val
            lr_scores.append(log_loss_score(y_va, p_val))

        lr_acc = accuracy_score(y_true, np.argmax(lr_preds, axis=1))
        log_experiment(
            f"lr_{stage_name}",
            lr_scores,
            lr_acc,
            len(merged),
            f"Ablation LR (C=0.2) on {groups}",
        )
        print(f"LR {stage_name}: CV={np.mean(lr_scores):.6f} Acc={lr_acc:.4f}")

        # 2. LightGBM fixed config
        lgb_scores = []
        lgb_preds = np.zeros((len(merged), 3))
        for fold in folds:
            tr_mask = (merged["fold"] != fold).values
            va_mask = (merged["fold"] == fold).values

            X_tr, y_tr = X_num[tr_mask], y_true[tr_mask]
            X_va, y_va = X_num[va_mask], y_true[va_mask]

            X_tr_sw = swap_numeric_features(X_tr, feat_names)
            X_tr_aug = np.vstack([X_tr, X_tr_sw])
            y_tr_aug = np.concatenate([y_tr, swap_labels(y_tr)])

            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                num_leaves=31,
                min_child_samples=50,
                learning_rate=0.05,
                n_estimators=200,
                random_state=42,
                n_jobs=4,
                verbosity=-1,
            )
            clf.fit(X_tr_aug, y_tr_aug)

            p1 = clf.predict_proba(X_va)
            p2 = clf.predict_proba(swap_numeric_features(X_va, feat_names))[:, [1, 0, 2]]
            p_val = 0.5 * (p1 + p2)

            lgb_preds[va_mask] = p_val
            lgb_scores.append(log_loss_score(y_va, p_val))

        lgb_acc = accuracy_score(y_true, np.argmax(lgb_preds, axis=1))
        log_experiment(
            f"lgbm_{stage_name}",
            lgb_scores,
            lgb_acc,
            len(merged),
            f"Ablation LightGBM on {groups}",
        )
        print(f"LGBM {stage_name}: CV={np.mean(lgb_scores):.6f} Acc={lgb_acc:.4f}")


def run_phase2_full() -> None:
    print("=== Running Phase 2 Tabular Models ===")
    train_df = load_raw("train")
    test_df = load_raw("test")
    folds_df = load_folds()

    merged = train_df.merge(folds_df[["id", "fold", "prompt_hash"]], on="id")
    y_true = derive_label(merged)
    n_rows = len(merged)
    n_test = len(test_df)
    folds = sorted(merged["fold"].unique())

    # Pre-parse response texts once
    resp_a_train = parse_text_column(merged["response_a"])
    resp_b_train = parse_text_column(merged["response_b"])
    resp_a_test = parse_text_column(test_df["response_a"])
    resp_b_test = parse_text_column(test_df["response_b"])

    # Extract all 39 numeric features
    feat_train = compute_features(merged)
    feat_test = compute_features(test_df)
    feat_names = get_feature_names()
    X_num_train = feat_train[feat_names].values
    X_num_test = feat_test[feat_names].values

    # Run feature ablations first
    run_ablations(merged, y_true, folds)

    # ─────────────────────────────────────────────────────────────────────────
    # Model 1: lr_tfidf (with full inner-split tuning and artifact exports)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Training lr_tfidf with inner tuning ---")
    lr_oof_probs = np.zeros((n_rows, 3))
    lr_test_probs = np.zeros((n_test, 3))
    lr_fold_scores = []

    for fold in folds:
        fold_artifact_dir = ARTIFACTS_DIR / "lr_tfidf" / f"fold_{fold}"
        fold_artifact_dir.mkdir(parents=True, exist_ok=True)

        tr_mask = (merged["fold"] != fold).values
        va_mask = (merged["fold"] == fold).values

        # TF-IDF fit on concatenated training responses A and B only
        tr_texts = pd.concat([resp_a_train[tr_mask], resp_b_train[tr_mask]], ignore_index=True)
        vec = TfidfVectorizer(max_features=5000, sublinear_tf=True, ngram_range=(1, 2), min_df=2)
        vec.fit(tr_texts)
        joblib.dump(vec, fold_artifact_dir / "vectorizer.joblib")

        # Compute TF-IDF diff
        tfidf_tr_a = vec.transform(resp_a_train[tr_mask])
        tfidf_tr_b = vec.transform(resp_b_train[tr_mask])
        tfidf_tr_diff = tfidf_tr_a - tfidf_tr_b

        tfidf_va_a = vec.transform(resp_a_train[va_mask])
        tfidf_va_b = vec.transform(resp_b_train[va_mask])
        tfidf_va_diff = tfidf_va_a - tfidf_va_b

        tfidf_te_a = vec.transform(resp_a_test)
        tfidf_te_b = vec.transform(resp_b_test)
        tfidf_te_diff = tfidf_te_a - tfidf_te_b

        # Inner tuning for C
        X_tr_num = X_num_train[tr_mask]
        y_tr = y_true[tr_mask]
        prompt_hashes_tr = merged["prompt_hash"].values[tr_mask]

        best_c = run_inner_lr_tuning(X_tr_num, tfidf_tr_diff, y_tr, prompt_hashes_tr, feat_names)
        print(f"  Fold {fold}: Best C = {best_c}")

        # Swap augment outer training partition
        X_tr_num_sw = swap_numeric_features(X_tr_num, feat_names)
        y_tr_sw = swap_labels(y_tr)
        tfidf_tr_diff_sw = -tfidf_tr_diff

        X_tr_num_aug = np.vstack([X_tr_num, X_tr_num_sw])
        y_tr_aug = np.concatenate([y_tr, y_tr_sw])
        tfidf_tr_diff_aug = vstack([tfidf_tr_diff, tfidf_tr_diff_sw])

        # Scaler fit inside fold after swap-aug
        scaler = StandardScaler()
        X_tr_num_scaled = scaler.fit_transform(X_tr_num_aug)
        np.save(fold_artifact_dir / "scaler_mean.npy", scaler.mean_)
        np.save(fold_artifact_dir / "scaler_scale.npy", scaler.scale_)

        X_tr_full = hstack([X_tr_num_scaled, tfidf_tr_diff_aug], format="csr")

        clf = LogisticRegression(C=best_c, max_iter=800, random_state=42)
        clf.fit(X_tr_full, y_tr_aug)
        np.save(fold_artifact_dir / "lr_coef.npy", clf.coef_)
        np.save(fold_artifact_dir / "lr_intercept.npy", clf.intercept_)

        # Validation swap-averaged inference
        X_va_num = X_num_train[va_mask]
        p1 = pure_numpy_lr_predict(
            X_va_num, tfidf_va_diff, scaler.mean_, scaler.scale_, clf.coef_, clf.intercept_
        )
        p2 = pure_numpy_lr_predict(
            swap_numeric_features(X_va_num, feat_names),
            -tfidf_va_diff,
            scaler.mean_,
            scaler.scale_,
            clf.coef_,
            clf.intercept_,
        )[:, [1, 0, 2]]
        p_val = 0.5 * (p1 + p2)
        lr_oof_probs[va_mask] = p_val
        lr_fold_scores.append(log_loss_score(y_true[va_mask], p_val))

        # Test inference
        p_te1 = pure_numpy_lr_predict(
            X_num_test, tfidf_te_diff, scaler.mean_, scaler.scale_, clf.coef_, clf.intercept_
        )
        p_te2 = pure_numpy_lr_predict(
            swap_numeric_features(X_num_test, feat_names),
            -tfidf_te_diff,
            scaler.mean_,
            scaler.scale_,
            clf.coef_,
            clf.intercept_,
        )[:, [1, 0, 2]]
        lr_test_probs += 0.5 * (p_te1 + p_te2) / len(folds)

    lr_acc = accuracy_score(y_true, np.argmax(lr_oof_probs, axis=1))
    save_pred_dfs("lr_tfidf", lr_oof_probs, lr_test_probs, merged["id"], test_df["id"])
    log_experiment(
        "lr_tfidf",
        lr_fold_scores,
        lr_acc,
        n_rows,
        "StratifiedGroupKFold by prompt hash; swap-aug on train only; TF-IDF diff + tuned C",
    )
    print(f"lr_tfidf CV: {np.mean(lr_fold_scores):.6f} +/- {np.std(lr_fold_scores):.6f} | Acc: {lr_acc:.4f}")

    # ─────────────────────────────────────────────────────────────────────────
    # Model 2: lgbm_numeric (with inner tuning and native booster export)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Training lgbm_numeric with inner tuning ---")
    lgb_oof_probs = np.zeros((n_rows, 3))
    lgb_test_probs = np.zeros((n_test, 3))
    lgb_fold_scores = []

    for fold in folds:
        fold_artifact_dir = ARTIFACTS_DIR / "lgbm" / f"fold_{fold}"
        fold_artifact_dir.mkdir(parents=True, exist_ok=True)

        tr_mask = (merged["fold"] != fold).values
        va_mask = (merged["fold"] == fold).values

        X_tr = X_num_train[tr_mask]
        y_tr = y_true[tr_mask]
        prompt_hashes_tr = merged["prompt_hash"].values[tr_mask]

        best_cfg, best_iter = run_inner_lgbm_tuning(X_tr, y_tr, prompt_hashes_tr, feat_names)
        print(f"  Fold {fold}: Best config={best_cfg}, best_iter={best_iter}")

        # Swap-augmented outer training
        X_tr_sw = swap_numeric_features(X_tr, feat_names)
        y_tr_sw = swap_labels(y_tr)
        X_tr_aug = np.vstack([X_tr, X_tr_sw])
        y_tr_aug = np.concatenate([y_tr, y_tr_sw])

        booster_params = {
            "objective": "multiclass",
            "num_class": 3,
            "learning_rate": 0.05,
            "random_state": 42,
            "n_jobs": 4,
            "verbosity": -1,
            **best_cfg,
        }
        dtrain = lgb.Dataset(X_tr_aug, label=y_tr_aug)
        booster = lgb.train(booster_params, dtrain, num_boost_round=best_iter)
        booster.save_model(str(fold_artifact_dir / "lgbm_model.txt"))

        # Validation swap-averaged inference
        X_va = X_num_train[va_mask]
        p1 = booster.predict(X_va)
        p2 = booster.predict(swap_numeric_features(X_va, feat_names))[:, [1, 0, 2]]
        p_val = 0.5 * (p1 + p2)
        lgb_oof_probs[va_mask] = p_val
        lgb_fold_scores.append(log_loss_score(y_true[va_mask], p_val))

        # Test inference
        p_te1 = booster.predict(X_num_test)
        p_te2 = booster.predict(swap_numeric_features(X_num_test, feat_names))[:, [1, 0, 2]]
        lgb_test_probs += 0.5 * (p_te1 + p_te2) / len(folds)

    lgb_acc = accuracy_score(y_true, np.argmax(lgb_oof_probs, axis=1))
    save_pred_dfs("lgbm_numeric", lgb_oof_probs, lgb_test_probs, merged["id"], test_df["id"])
    log_experiment(
        "lgbm_numeric",
        lgb_fold_scores,
        lgb_acc,
        n_rows,
        "StratifiedGroupKFold by prompt hash; swap-aug on train only; LightGBM tuned",
    )
    print(f"lgbm_numeric CV: {np.mean(lgb_fold_scores):.6f} +/- {np.std(lgb_fold_scores):.6f} | Acc: {lgb_acc:.4f}")

    # ─────────────────────────────────────────────────────────────────────────
    # Model 3: blend_50_50
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- Evaluating blend_50_50 ---")
    blend_oof_probs = 0.5 * lr_oof_probs + 0.5 * lgb_oof_probs
    blend_test_probs = 0.5 * lr_test_probs + 0.5 * lgb_test_probs

    blend_fold_scores = []
    for fold in folds:
        va_mask = (merged["fold"] == fold).values
        score = log_loss_score(y_true[va_mask], blend_oof_probs[va_mask])
        blend_fold_scores.append(score)

    blend_acc = accuracy_score(y_true, np.argmax(blend_oof_probs, axis=1))
    save_pred_dfs("blend_50_50", blend_oof_probs, blend_test_probs, merged["id"], test_df["id"])
    log_experiment(
        "blend_50_50",
        blend_fold_scores,
        blend_acc,
        n_rows,
        "StratifiedGroupKFold by prompt hash; 50/50 probability blend of lr_tfidf and lgbm_numeric",
    )
    print(f"blend_50_50 CV: {np.mean(blend_fold_scores):.6f} +/- {np.std(blend_fold_scores):.6f} | Acc: {blend_acc:.4f}")

    print("\nPhase 2 training complete.")


if __name__ == "__main__":
    run_phase2_full()
