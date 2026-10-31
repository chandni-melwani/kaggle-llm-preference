"""
scripts/run_phase3.py
=====================
Executes Phase 3 training and evaluation:
1. lgbm_emb: LightGBM on 810 embedding + numeric features with inner tuning over num_leaves in {15, 31}
2. mlp_emb: 2-layer MLP on 810 features with inner grouped early stopping for epoch selection
3. Saves OOF and test predictions for both models
4. Computes equal_weight_blend_p3_preview (4-model blend of lr_tfidf, lgbm_numeric, lgbm_emb, mlp_emb)
5. Exports all model artifacts (native LightGBM text format, pure NumPy MLP weights + scaler)
6. Appends results to results/experiments.csv
"""

import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.data import WINNER_COLS, derive_label, load_raw
from src.emb_features import build_full_feature_matrix, swap_all_features
from src.features import compute_features
from src.folds import load_folds
from src.metrics import log_loss_score
from src.models.tabular import softmax, swap_labels

SEED = 42
TOTAL_TRAIN_ROWS = 57477
OOF_DIR = Path("outputs/oof")
TEST_DIR = Path("outputs/test")
ARTIFACTS_DIR = Path("outputs/artifacts")
EXPERIMENTS_CSV = Path("results/experiments.csv")

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def log_msg(msg: str):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)

class MLP(nn.Module):
    def __init__(self, in_features=810, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 256)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, 64)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.drop1(self.relu1(self.fc1(x)))
        x = self.drop2(self.relu2(self.fc2(x)))
        return self.fc3(x)

def unswap_predictions(p: np.ndarray) -> np.ndarray:
    """Unswap predictions: column 0 (A) <-> 1 (B), column 2 (tie) unchanged."""
    return p[:, [1, 0, 2]]

def train_mlp_epoch(model, loader, optimizer, criterion):
    model.train()
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        out = model(batch_x)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()

def eval_mlp(model, X_scaled: np.ndarray, y: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        logits = model(x_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    return log_loss_score(y, probs)

def predict_mlp_swap_averaged(model, X: np.ndarray, scaler: StandardScaler, feature_names: list[str]) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        # Forward original
        X_scaled = scaler.transform(X)
        p_orig = torch.softmax(model(torch.tensor(X_scaled, dtype=torch.float32)), dim=1).cpu().numpy()

        # Forward swapped
        X_sw = swap_all_features(X, feature_names)
        X_sw_scaled = scaler.transform(X_sw)
        p_sw = torch.softmax(model(torch.tensor(X_sw_scaled, dtype=torch.float32)), dim=1).cpu().numpy()

    p_sw_unsw = unswap_predictions(p_sw)
    return 0.5 * (p_orig + p_sw_unsw)

def run_phase3():
    set_seed(SEED)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "lgbm_emb").mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "mlp_emb").mkdir(parents=True, exist_ok=True)

    log_msg("=== Starting Phase 3 Training Pipeline ===")

    # 1. Load Data, Folds, and Embeddings
    log_msg("Loading train and test raw data...")
    train_df = load_raw("train")
    test_df = load_raw("test")
    folds_df = load_folds()

    y = derive_label(train_df)
    train_ids = train_df["id"].values
    test_ids = test_df["id"].values
    folds = folds_df["fold"].values
    prompt_hashes = folds_df["prompt_hash"].values

    log_msg("Loading precomputed embeddings from outputs/emb/...")
    emb_p = np.load("outputs/emb/prompt.npy")
    emb_a = np.load("outputs/emb/response_a.npy")
    emb_b = np.load("outputs/emb/response_b.npy")
    test_emb_p = np.load("outputs/emb/test_prompt.npy")
    test_emb_a = np.load("outputs/emb/test_response_a.npy")
    test_emb_b = np.load("outputs/emb/test_response_b.npy")

    # Compute Phase 2 numeric features
    log_msg("Computing Phase 2 numeric features for train and test...")
    train_num_df = compute_features(train_df)
    test_num_df = compute_features(test_df)

    log_msg("Building 810-dimensional feature matrices...")
    X_train, feature_names = build_full_feature_matrix(emb_p, emb_a, emb_b, train_num_df)
    X_test, _ = build_full_feature_matrix(test_emb_p, test_emb_a, test_emb_b, test_num_df)
    log_msg(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

    # =========================================================================
    # Model 1: lgbm_emb
    # =========================================================================
    log_msg("\n==========================================")
    log_msg("--- Training Model 1: lgbm_emb ---")
    log_msg("==========================================")

    lgbm_oof = np.zeros((len(train_df), 3), dtype=np.float64)
    lgbm_test = np.zeros((len(test_df), 3), dtype=np.float64)
    lgbm_fold_losses = []
    lgbm_fold_times = []
    force_num_leaves_15 = False

    for fold in range(5):
        t_fold_start = time.time()
        log_msg(f"\n--- [lgbm_emb] Fold {fold} ---")

        val_mask = (folds == fold)
        tr_mask = ~val_mask

        X_tr = X_train[tr_mask]
        y_tr = y[tr_mask]
        hashes_tr = prompt_hashes[tr_mask]

        X_va = X_train[val_mask]
        y_va = y[val_mask]

        # Inner grouped 80/20 split on outer train
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        in_tr_idx, in_va_idx = next(sgkf.split(X_tr, y_tr, groups=hashes_tr))

        X_in_tr = X_tr[in_tr_idx]
        y_in_tr = y_tr[in_tr_idx]
        X_in_tr_sw = swap_all_features(X_in_tr, feature_names)
        y_in_tr_sw = swap_labels(y_in_tr)
        X_in_tr_aug = np.vstack([X_in_tr, X_in_tr_sw])
        y_in_tr_aug = np.concatenate([y_in_tr, y_in_tr_sw])

        X_in_va = X_tr[in_va_idx]
        y_in_va = y_tr[in_va_idx]

        candidates = [15] if force_num_leaves_15 else [15, 31]
        best_num_leaves = 15
        best_iter = 300
        best_in_loss = float("inf")

        for nl in candidates:
            params = {
                "objective": "multiclass",
                "num_class": 3,
                "learning_rate": 0.05,
                "colsample_bytree": 0.3,
                "min_child_samples": 50,
                "num_leaves": nl,
                "n_estimators": 1000,
                "random_state": SEED,
                "n_jobs": 4,
                "verbosity": -1,
            }
            clf = lgb.LGBMClassifier(**params)
            callbacks = [lgb.early_stopping(stopping_rounds=30, verbose=False)]
            clf.fit(
                X_in_tr_aug,
                y_in_tr_aug,
                eval_set=[(X_in_va, y_in_va)],
                callbacks=callbacks,
            )
            val_probs = clf.predict_proba(X_in_va)
            in_loss = log_loss_score(y_in_va, val_probs)
            log_msg(f"[lgbm_emb] Fold {fold} num_leaves={nl}: inner loss={in_loss:.6f}, best_iter={clf.best_iteration_}")
            if in_loss < best_in_loss:
                best_in_loss = in_loss
                best_num_leaves = nl
                best_iter = clf.best_iteration_ or 300

        log_msg(f"[lgbm_emb] Fold {fold} selected num_leaves={best_num_leaves}, best_iter={best_iter}")

        # Refit on full outer train (swap-augmented)
        X_tr_sw = swap_all_features(X_tr, feature_names)
        y_tr_sw = swap_labels(y_tr)
        X_tr_aug = np.vstack([X_tr, X_tr_sw])
        y_tr_aug = np.concatenate([y_tr, y_tr_sw])

        refit_params = {
            "objective": "multiclass",
            "num_class": 3,
            "learning_rate": 0.05,
            "colsample_bytree": 0.3,
            "min_child_samples": 50,
            "num_leaves": best_num_leaves,
            "n_estimators": best_iter,
            "random_state": SEED,
            "n_jobs": 4,
            "verbosity": -1,
        }
        booster = lgb.LGBMClassifier(**refit_params)
        booster.fit(X_tr_aug, y_tr_aug)

        # Export native LightGBM model text format
        fold_dir = ARTIFACTS_DIR / "lgbm_emb" / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        model_path = fold_dir / "lgbm_model.txt"
        booster.booster_.save_model(str(model_path))
        log_msg(f"Saved native LightGBM booster to {model_path}")

        # Validation prediction (swap-averaged)
        p_orig = booster.predict_proba(X_va)
        X_va_sw = swap_all_features(X_va, feature_names)
        p_sw = booster.predict_proba(X_va_sw)
        p_va = 0.5 * (p_orig + unswap_predictions(p_sw))
        lgbm_oof[val_mask] = p_va

        fold_loss = log_loss_score(y_va, p_va)
        lgbm_fold_losses.append(fold_loss)

        # Test prediction (swap-averaged)
        t_orig = booster.predict_proba(X_test)
        X_test_sw = swap_all_features(X_test, feature_names)
        t_sw = booster.predict_proba(X_test_sw)
        t_pred = 0.5 * (t_orig + unswap_predictions(t_sw))
        lgbm_test += t_pred / 5.0

        t_fold_end = time.time()
        elapsed = t_fold_end - t_fold_start
        lgbm_fold_times.append(elapsed)
        log_msg(f"[lgbm_emb] Fold {fold} finished in {elapsed:.1f}s | Val Log Loss: {fold_loss:.6f}")

        # Amendment 1 rule check after fold 0
        if fold == 0:
            proj_total = elapsed * 5.0
            log_msg(f"[lgbm_emb] Fold 0 time: {elapsed:.1f}s. Projected 5 folds: {proj_total/60.0:.2f} min.")
            if proj_total > 3600:
                force_num_leaves_15 = True
                log_msg("[WARNING] Projected total > 60 min! Fixing num_leaves=15 for remaining folds (no grid).")

    lgbm_cv_mean = float(np.mean(lgbm_fold_losses))
    lgbm_cv_std = float(np.std(lgbm_fold_losses))
    lgbm_acc = float(accuracy_score(y, np.argmax(lgbm_oof, axis=1)))
    log_msg(f"\n[lgbm_emb] CV Log Loss: {lgbm_cv_mean:.6f} +/- {lgbm_cv_std:.6f} | Accuracy: {lgbm_acc:.6f}")
    log_msg(f"[lgbm_emb] Per-fold times: {[f'{t:.1f}s' for t in lgbm_fold_times]}")

    # Save OOF & Test CSVs
    oof_df = pd.DataFrame(lgbm_oof, columns=WINNER_COLS)
    oof_df.insert(0, "id", train_ids)
    oof_df.to_csv(OOF_DIR / "lgbm_emb.csv", index=False)

    test_df_sub = pd.DataFrame(lgbm_test, columns=WINNER_COLS)
    test_df_sub.insert(0, "id", test_ids)
    test_df_sub.to_csv(TEST_DIR / "lgbm_emb.csv", index=False)

    # =========================================================================
    # Model 2: mlp_emb
    # =========================================================================
    log_msg("\n==========================================")
    log_msg("--- Training Model 2: mlp_emb ---")
    log_msg("==========================================")

    mlp_oof = np.zeros((len(train_df), 3), dtype=np.float64)
    mlp_test = np.zeros((len(test_df), 3), dtype=np.float64)
    mlp_fold_losses = []

    criterion = nn.CrossEntropyLoss()

    for fold in range(5):
        t_fold_start = time.time()
        log_msg(f"\n--- [mlp_emb] Fold {fold} ---")

        val_mask = (folds == fold)
        tr_mask = ~val_mask

        X_tr = X_train[tr_mask]
        y_tr = y[tr_mask]
        hashes_tr = prompt_hashes[tr_mask]

        X_va = X_train[val_mask]
        y_va = y[val_mask]

        # Inner split
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        in_tr_idx, in_va_idx = next(sgkf.split(X_tr, y_tr, groups=hashes_tr))

        X_in_tr = X_tr[in_tr_idx]
        y_in_tr = y_tr[in_tr_idx]
        X_in_tr_sw = swap_all_features(X_in_tr, feature_names)
        y_in_tr_sw = swap_labels(y_in_tr)
        X_in_tr_aug = np.vstack([X_in_tr, X_in_tr_sw])
        y_in_tr_aug = np.concatenate([y_in_tr, y_in_tr_sw])

        X_in_va = X_tr[in_va_idx]
        y_in_va = y_tr[in_va_idx]

        # Inner scaler fit on inner-train (augmented)
        inner_scaler = StandardScaler()
        X_in_tr_scaled = inner_scaler.fit_transform(X_in_tr_aug)
        X_in_va_scaled = inner_scaler.transform(X_in_va)

        # DataLoader
        dataset_in = TensorDataset(
            torch.tensor(X_in_tr_scaled, dtype=torch.float32),
            torch.tensor(y_in_tr_aug, dtype=torch.long),
        )
        loader_in = DataLoader(dataset_in, batch_size=512, shuffle=True)

        set_seed(SEED)
        model_in = MLP(in_features=810, num_classes=3)
        optimizer_in = torch.optim.Adam(model_in.parameters(), lr=1e-3, weight_decay=1e-4)

        best_in_loss = float("inf")
        best_epoch = 1
        wait = 0

        for epoch in range(1, 51):
            train_mlp_epoch(model_in, loader_in, optimizer_in, criterion)
            loss_ep = eval_mlp(model_in, X_in_va_scaled, y_in_va)
            if loss_ep < best_in_loss:
                best_in_loss = loss_ep
                best_epoch = epoch
                wait = 0
            else:
                wait += 1
                if wait >= 5:
                    break

        log_msg(f"[mlp_emb] Fold {fold} selected best_epoch={best_epoch} (inner val loss={best_in_loss:.6f})")

        # Refit on full outer train (swap-augmented)
        X_tr_sw = swap_all_features(X_tr, feature_names)
        y_tr_sw = swap_labels(y_tr)
        X_tr_aug = np.vstack([X_tr, X_tr_sw])
        y_tr_aug = np.concatenate([y_tr, y_tr_sw])

        outer_scaler = StandardScaler()
        X_tr_scaled = outer_scaler.fit_transform(X_tr_aug)

        dataset_out = TensorDataset(
            torch.tensor(X_tr_scaled, dtype=torch.float32),
            torch.tensor(y_tr_aug, dtype=torch.long),
        )
        loader_out = DataLoader(dataset_out, batch_size=512, shuffle=True)

        set_seed(SEED)
        model_out = MLP(in_features=810, num_classes=3)
        optimizer_out = torch.optim.Adam(model_out.parameters(), lr=1e-3, weight_decay=1e-4)

        for epoch in range(1, best_epoch + 1):
            train_mlp_epoch(model_out, loader_out, optimizer_out, criterion)

        # Validation prediction (swap-averaged)
        p_va = predict_mlp_swap_averaged(model_out, X_va, outer_scaler, feature_names)
        mlp_oof[val_mask] = p_va
        fold_loss = log_loss_score(y_va, p_va)
        mlp_fold_losses.append(fold_loss)

        # Test prediction (swap-averaged)
        t_pred = predict_mlp_swap_averaged(model_out, X_test, outer_scaler, feature_names)
        mlp_test += t_pred / 5.0

        # Export artifacts
        fold_dir = ARTIFACTS_DIR / "mlp_emb" / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        np.save(fold_dir / "weights_W1.npy", model_out.fc1.weight.detach().cpu().numpy())
        np.save(fold_dir / "weights_b1.npy", model_out.fc1.bias.detach().cpu().numpy())
        np.save(fold_dir / "weights_W2.npy", model_out.fc2.weight.detach().cpu().numpy())
        np.save(fold_dir / "weights_b2.npy", model_out.fc2.bias.detach().cpu().numpy())
        np.save(fold_dir / "weights_W3.npy", model_out.fc3.weight.detach().cpu().numpy())
        np.save(fold_dir / "weights_b3.npy", model_out.fc3.bias.detach().cpu().numpy())
        np.save(fold_dir / "scaler_mean.npy", outer_scaler.mean_)
        np.save(fold_dir / "scaler_scale.npy", outer_scaler.scale_)
        with open(fold_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump({"in_features": 810, "hidden1": 256, "hidden2": 64, "classes": 3, "best_epoch": best_epoch}, f, indent=2)

        elapsed = time.time() - t_fold_start
        log_msg(f"[mlp_emb] Fold {fold} finished in {elapsed:.1f}s | Val Log Loss: {fold_loss:.6f}")

    mlp_cv_mean = float(np.mean(mlp_fold_losses))
    mlp_cv_std = float(np.std(mlp_fold_losses))
    mlp_acc = float(accuracy_score(y, np.argmax(mlp_oof, axis=1)))
    log_msg(f"\n[mlp_emb] CV Log Loss: {mlp_cv_mean:.6f} +/- {mlp_cv_std:.6f} | Accuracy: {mlp_acc:.6f}")

    # Save OOF & Test CSVs
    oof_df = pd.DataFrame(mlp_oof, columns=WINNER_COLS)
    oof_df.insert(0, "id", train_ids)
    oof_df.to_csv(OOF_DIR / "mlp_emb.csv", index=False)

    test_df_sub = pd.DataFrame(mlp_test, columns=WINNER_COLS)
    test_df_sub.insert(0, "id", test_ids)
    test_df_sub.to_csv(TEST_DIR / "mlp_emb.csv", index=False)

    # =========================================================================
    # Model 3: Equal-Weight Preview Blend (4 models)
    # =========================================================================
    log_msg("\n==========================================")
    log_msg("--- Computing Equal-Weight Preview Blend (4 models) ---")
    log_msg("==========================================")

    p_lr = pd.read_csv(OOF_DIR / "lr_tfidf.csv")[WINNER_COLS].values
    p_lgbm_num = pd.read_csv(OOF_DIR / "lgbm_numeric.csv")[WINNER_COLS].values
    p_lgbm_emb = lgbm_oof
    p_mlp_emb = mlp_oof

    blend_oof = 0.25 * (p_lr + p_lgbm_num + p_lgbm_emb + p_mlp_emb)
    # Row sums exactly 1
    blend_oof = blend_oof / blend_oof.sum(axis=1, keepdims=True)

    blend_losses = []
    for fold in range(5):
        val_mask = (folds == fold)
        blend_losses.append(log_loss_score(y[val_mask], blend_oof[val_mask]))
    blend_cv_mean = float(np.mean(blend_losses))
    blend_cv_std = float(np.std(blend_losses))
    blend_acc = float(accuracy_score(y, np.argmax(blend_oof, axis=1)))

    log_msg(f"[equal_weight_blend_p3_preview] CV Log Loss: {blend_cv_mean:.6f} +/- {blend_cv_std:.6f} | Accuracy: {blend_acc:.6f}")

    # Save Blend OOF & Test
    blend_oof_df = pd.DataFrame(blend_oof, columns=WINNER_COLS)
    blend_oof_df.insert(0, "id", train_ids)
    blend_oof_df.to_csv(OOF_DIR / "equal_weight_blend_p3_preview.csv", index=False)

    t_lr = pd.read_csv(TEST_DIR / "lr_tfidf.csv")[WINNER_COLS].values
    t_lgbm_num = pd.read_csv(TEST_DIR / "lgbm_numeric.csv")[WINNER_COLS].values
    t_lgbm_emb = lgbm_test
    t_mlp_emb = mlp_test
    blend_test = 0.25 * (t_lr + t_lgbm_num + t_lgbm_emb + t_mlp_emb)
    blend_test = blend_test / blend_test.sum(axis=1, keepdims=True)

    blend_test_df = pd.DataFrame(blend_test, columns=WINNER_COLS)
    blend_test_df.insert(0, "id", test_ids)
    blend_test_df.to_csv(TEST_DIR / "equal_weight_blend_p3_preview.csv", index=False)

    # =========================================================================
    # Append to results/experiments.csv
    # =========================================================================
    log_msg("\nAppending results to results/experiments.csv...")
    exp_df = pd.read_csv(EXPERIMENTS_CSV)

    new_rows = [
        {
            "model_name": "lgbm_emb",
            "cv_mean": lgbm_cv_mean,
            "cv_std": lgbm_cv_std,
            "accuracy": lgbm_acc,
            "rows_covered": len(train_df),
            "notes": "LightGBM on 810 emb+numeric features; nested inner tuning; swap-aug on train only",
        },
        {
            "model_name": "mlp_emb",
            "cv_mean": mlp_cv_mean,
            "cv_std": mlp_cv_std,
            "accuracy": mlp_acc,
            "rows_covered": len(train_df),
            "notes": "2-layer MLP (256/64) on 810 features; inner grouped ES; swap-aug on train only",
        },
        {
            "model_name": "equal_weight_blend_p3_preview",
            "cv_mean": blend_cv_mean,
            "cv_std": blend_cv_std,
            "accuracy": blend_acc,
            "rows_covered": len(train_df),
            "notes": "Equal-weight blend: (lr_tfidf + lgbm_numeric + lgbm_emb + mlp_emb) / 4",
        },
    ]

    exp_df = pd.concat([exp_df, pd.DataFrame(new_rows)], ignore_index=True)
    exp_df.to_csv(EXPERIMENTS_CSV, index=False)
    log_msg("Pipeline finished successfully!")

if __name__ == "__main__":
    run_phase3()
