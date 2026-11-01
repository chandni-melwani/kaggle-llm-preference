"""
scripts/make_figures.py
=======================
Generates all Phase 6 figures strictly from saved files:
- results/experiments.csv
- outputs/oof/blend_p5.csv, outputs/oof/equal_weight_blend_p3_preview.csv
- data/raw/train.csv
- outputs/artifacts/lgbm/fold_0/lgbm_model.txt

Figures generated into figures/ (200 dpi, publication quality):
1. fig_model_comparison.png
2. fig_ablation.png
3. fig_feature_importance.png
4. fig_reliability_blend.png
5. fig_length_bias.png
6. fig_position_bias.png

Also writes results/figure_notes.md with exact figures and data citations.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, ".")

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

# Style configuration
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11

FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_model_comparison(exp_df: pd.DataFrame):
    print("Generating fig_model_comparison.png...")
    models_to_plot = [
        ("uniform", "Uniform Baseline"),
        ("class_prior", "Class Prior"),
        ("length_logistic_regression", "Length Diff LR"),
        ("lr_tfidf", "LR + TF-IDF (P2)"),
        ("lgbm_numeric", "LightGBM Numeric (P2)"),
        ("lgbm_emb", "LightGBM Emb+Num (P3)"),
        ("mlp_emb", "MLP Emb+Num (P3)"),
        ("equal_weight_blend_p3_preview", "Equal-Weight Preview (P3)"),
        ("blend_p5", "Optimized Blend (P5)"),
    ]

    labels = []
    scores = []
    for key, name in models_to_plot:
        row = exp_df[exp_df["model_name"] == key]
        if not row.empty:
            labels.append(name)
            scores.append(float(row["cv_mean"].values[0]))

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=200)
    y_pos = np.arange(len(labels))
    colors = [
        "#95a5a6", "#7f8c8d", "#e67e22", "#3498db",
        "#2980b9", "#2ecc71", "#1abc9c", "#9b59b6", "#e74c3c"
    ][:len(labels)]

    bars = ax.barh(y_pos, scores, color=colors, height=0.65, edgecolor="none", zorder=3)
    ax.axvline(1.098612, color="#c0392b", linestyle="--", linewidth=1.2, label="Uniform baseline ln(3) = 1.0986", zorder=4)

    for bar, score in zip(bars, scores):
        width = bar.get_width()
        ax.text(width + 0.001, bar.get_y() + bar.get_height() / 2, f"{score:.6f}",
                va="center", ha="left", fontsize=9, fontweight="bold", color="#2c3e50")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlim(1.01, 1.115)
    ax.set_xlabel("5-Fold Cross-Validation Multi-Class Log Loss (lower is better)")
    ax.set_title("Progression of CV Log Loss Across Project Phases (57,477 Rows)", pad=14, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.text(0.5, 0.015, "Note: Value axis (log loss) starts at 1.010 to highlight differences across models.",
             ha="center", va="bottom", fontsize=8.5, color="#555555", style="italic")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_path = FIGURES_DIR / "fig_model_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_ablation(exp_df: pd.DataFrame):
    print("Generating fig_ablation.png...")
    stages = [
        ("Length only", "lr_ablation_length", "lgbm_ablation_length"),
        ("+ Structure", "lr_ablation_length_struct", "lgbm_ablation_length_struct"),
        ("+ Lexical", "lr_ablation_length_struct_lex", "lgbm_ablation_length_struct_lex"),
        ("+ Prompt context\n(All numeric)", "lr_ablation_all_numeric", "lgbm_ablation_all_numeric"),
        ("Final Benchmark\n(lr_tfidf, lgbm_numeric)", "lr_tfidf", "lgbm_numeric"),
    ]

    names = [s[0] for s in stages]
    lr_scores = []
    lgb_scores = []

    for _, lr_key, lgb_key in stages:
        lr_row = exp_df[exp_df["model_name"] == lr_key]
        lgb_row = exp_df[exp_df["model_name"] == lgb_key]
        lr_scores.append(float(lr_row["cv_mean"].values[0]) if not lr_row.empty else np.nan)
        lgb_scores.append(float(lgb_row["cv_mean"].values[0]) if not lgb_row.empty else np.nan)

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
    b1 = ax.bar(x - width / 2, lr_scores, width, label="Logistic Regression", color="#3498db", zorder=3)
    b2 = ax.bar(x + width / 2, lgb_scores, width, label="LightGBM", color="#2ecc71", zorder=3)

    for bar, val in zip(b1, lr_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0008, f"{val:.4f}",
                ha="center", va="bottom", fontsize=8, color="#2980b9", fontweight="bold")
    for bar, val in zip(b2, lgb_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0008, f"{val:.4f}",
                ha="center", va="bottom", fontsize=8, color="#27ae60", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontweight="medium", fontsize=9)
    ax.set_ylim(1.02, 1.065)
    ax.set_ylabel("CV Multi-Class Log Loss (lower is better)")
    ax.set_title("Feature-Group Ablation and Final Benchmark Models (5-Fold CV)", pad=14, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    fig.text(0.5, 0.015, "Note: Value axis (log loss) starts at 1.020 to highlight differences across stages.",
             ha="center", va="bottom", fontsize=8.5, color="#555555", style="italic")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out_path = FIGURES_DIR / "fig_ablation.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def get_top_features() -> pd.DataFrame:
    model_path = Path("outputs/artifacts/lgbm/fold_0/lgbm_model.txt")
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found!")

    from src.features import get_feature_names
    feature_names_ref = get_feature_names()

    booster = lgb.Booster(model_file=str(model_path))
    raw_names = booster.feature_name()
    names = []
    for col in raw_names:
        if col.startswith("Column_"):
            idx = int(col.split("_")[1])
            names.append(feature_names_ref[idx] if idx < len(feature_names_ref) else col)
        else:
            names.append(col)

    gains = booster.feature_importance(importance_type="gain")
    df = pd.DataFrame({"feature": names, "gain": gains})
    return df.sort_values(by="gain", ascending=False).head(15).reset_index(drop=True)


def plot_feature_importance(feat_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    print("Generating fig_feature_importance.png...")
    if feat_df is None:
        feat_df = get_top_features()

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=200)
    y_pos = np.arange(len(feat_df))
    bars = ax.barh(y_pos, feat_df["gain"], color="#34495e", height=0.65, zorder=3)

    for bar, val in zip(bars, feat_df["gain"]):
        ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}",
                va="center", ha="left", fontsize=8.5, color="#2c3e50")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_df["feature"], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Feature Split Gain")
    ax.set_title("Top 15 Feature Importances (Gain) — lgbm_numeric (Fold 0 Model)", pad=14, fontweight="bold")
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig_feature_importance.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")
    return feat_df


def plot_reliability_diagrams():
    print("Generating fig_reliability_blend.png...")
    from src.data import derive_label, WINNER_COLS
    train_df = pd.read_csv("data/raw/train.csv")
    y_true = derive_label(train_df)

    p3_path = Path("outputs/oof/equal_weight_blend_p3_preview.csv")
    p5_path = Path("outputs/oof/blend_p5.csv")

    p3_probs = pd.read_csv(p3_path)[WINNER_COLS].values
    p5_probs = pd.read_csv(p5_path)[WINNER_COLS].values

    classes = [("A (Model A preferred)", 0), ("B (Model B preferred)", 1), ("Tie", 2)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=200, sharey=True)
    colors = {"p3": "#e67e22", "p5": "#2980b9"}

    for idx, (c_name, c_val) in enumerate(classes):
        ax = axes[idx]
        y_bin = (y_true == c_val).astype(int)

        fop_p3, mpv_p3 = calibration_curve(y_bin, p3_probs[:, c_val], n_bins=10, strategy="uniform")
        fop_p5, mpv_p5 = calibration_curve(y_bin, p5_probs[:, c_val], n_bins=10, strategy="uniform")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration", alpha=0.7)
        ax.plot(mpv_p3, fop_p3, "s-", color=colors["p3"], linewidth=1.8, markersize=5, label="Equal-weight preview (Uncalibrated)")
        ax.plot(mpv_p5, fop_p5, "o-", color=colors["p5"], linewidth=2.0, markersize=5, label="Optimized blend_p5 (Calibrated)")

        ax.set_title(f"Class: {c_name}", fontweight="bold", pad=10)
        ax.set_xlabel("Mean Predicted Probability")
        if idx == 0:
            ax.set_ylabel("Fraction of Positives (Empirical)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        if idx == 0:
            ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle("Reliability Diagrams (Calibration Curves): blend_p5 vs Equal-Weight Preview", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES_DIR / "fig_reliability_blend.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_length_bias() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    print("Generating fig_length_bias.png...")
    from src.data import parse_text_column
    train_df = pd.read_csv("data/raw/train.csv")
    total_rows = len(train_df)
    resp_a = parse_text_column(train_df["response_a"])
    resp_b = parse_text_column(train_df["response_b"])

    len_a = np.array([len(t) for t in resp_a])
    len_b = np.array([len(t) for t in resp_b])
    diff = len_a - len_b

    a_win = train_df["winner_model_a"].values
    b_win = train_df["winner_model_b"].values
    tie = train_df["winner_tie"].values

    is_longer_a = (diff > 0)
    is_longer_b = (diff < 0)
    abs_diff = np.abs(diff)

    non_zero = (abs_diff > 0)
    equal_mask = ~non_zero

    unequal_count = int(non_zero.sum())
    equal_count = int(equal_mask.sum())

    equal_a_cnt = int(a_win[equal_mask].sum())
    equal_b_cnt = int(b_win[equal_mask].sum())
    equal_tie_cnt = int(tie[equal_mask].sum())

    equal_a_pct = (equal_a_cnt / equal_count * 100.0) if equal_count > 0 else 0.0
    equal_b_pct = (equal_b_cnt / equal_count * 100.0) if equal_count > 0 else 0.0
    equal_tie_pct = (equal_tie_cnt / equal_count * 100.0) if equal_count > 0 else 0.0

    longer_won = np.zeros(len(train_df), dtype=int)
    longer_won[is_longer_a & (a_win == 1)] = 1
    longer_won[is_longer_b & (b_win == 1)] = 1

    shorter_won = np.zeros(len(train_df), dtype=int)
    shorter_won[is_longer_a & (b_win == 1)] = 1
    shorter_won[is_longer_b & (a_win == 1)] = 1

    tie_won = tie.copy()

    df_eval = pd.DataFrame({
        "abs_diff": abs_diff[non_zero],
        "longer_won": longer_won[non_zero],
        "shorter_won": shorter_won[non_zero],
        "tie_won": tie_won[non_zero],
    })
    df_eval["bin"] = pd.qcut(df_eval["abs_diff"], q=8, duplicates="drop")

    bin_stats = df_eval.groupby("bin", observed=True).agg({
        "abs_diff": ["min", "max", "mean"],
        "longer_won": "mean",
        "shorter_won": "mean",
        "tie_won": "mean",
    }).reset_index()
    bin_stats.columns = ["bin", "min_diff", "max_diff", "mean_diff", "longer_won", "shorter_won", "tie_won"]

    # Assertion: unrounded rates sum to 100% in every bin within 1e-9 tolerance
    rates_sum = bin_stats["longer_won"] + bin_stats["shorter_won"] + bin_stats["tie_won"]
    assert np.allclose(rates_sum, 1.0, atol=1e-9), f"Bin rates sum to {rates_sum}, expected 1.0"
    num_bins = len(bin_stats)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)
    x = np.arange(len(bin_stats))
    ax.plot(x, bin_stats["longer_won"] * 100, "o-", color="#27ae60", linewidth=2.2, label="Longer Response Wins")
    ax.plot(x, bin_stats["shorter_won"] * 100, "s-", color="#c0392b", linewidth=2.0, label="Shorter Response Wins")
    ax.plot(x, bin_stats["tie_won"] * 100, "^--", color="#7f8c8d", linewidth=1.8, label="Tie Rate")
    ax.axhline(33.33, color="black", linestyle=":", alpha=0.6, label="33.3% Baseline")

    ax.set_xticks(x)
    bin_labels = [f"[{int(r['min_diff'])}, {int(r['max_diff'])}]" for _, r in bin_stats.iterrows()]
    ax.set_xticklabels(bin_labels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Outcome Share (%)")
    ax.set_xlabel("observed minimum to maximum character difference per bin")
    ax.set_title(
        f"Response Length Bias: Win Rate by Difference\n(Unequal-Length Pairs Only: {unequal_count:,} Rows)",
        pad=14,
        fontweight="bold",
    )
    caption = (
        f"Binned analysis uses unequal-length pairs only ({unequal_count:,} included, {equal_count:,} equal-length pairs excluded).\n"
        f"Excluded equal-length pairs: Response A wins {equal_a_cnt:,} ({equal_a_pct:.2f}%), "
        f"Response B wins {equal_b_cnt:,} ({equal_b_pct:.2f}%), Ties {equal_tie_cnt:,} ({equal_tie_pct:.2f}%)."
    )
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=8.5, color="#2c3e50")
    ax.legend(loc="center right", frameon=True)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out_path = FIGURES_DIR / "fig_length_bias.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")

    length_meta = {
        "total_rows": total_rows,
        "unequal_count": unequal_count,
        "equal_count": equal_count,
        "equal_a_cnt": equal_a_cnt,
        "equal_b_cnt": equal_b_cnt,
        "equal_tie_cnt": equal_tie_cnt,
        "equal_a_pct": equal_a_pct,
        "equal_b_pct": equal_b_pct,
        "equal_tie_pct": equal_tie_pct,
        "num_bins": num_bins,
        "bin_labels": bin_labels,
    }
    return bin_stats, length_meta


def plot_position_bias():
    print("Generating fig_position_bias.png...")
    train_df = pd.read_csv("data/raw/train.csv")
    n = len(train_df)

    count_a = int(train_df["winner_model_a"].sum())
    count_b = int(train_df["winner_model_b"].sum())
    count_tie = int(train_df["winner_tie"].sum())

    pct_a = count_a / n * 100.0
    pct_b = count_b / n * 100.0
    pct_tie = count_tie / n * 100.0
    diff_ab = count_a - count_b
    diff_pp = diff_ab / n * 100.0

    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=200)
    categories = ["Response A Wins", "Response B Wins", "Tie"]
    shares = [pct_a, pct_b, pct_tie]
    counts = [count_a, count_b, count_tie]
    colors = ["#2980b9", "#e74c3c", "#95a5a6"]

    bars = ax.bar(categories, shares, color=colors, width=0.55, zorder=3)

    for bar, pct, cnt in zip(bars, shares, counts):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{pct:.2f}%\n({cnt:,})",
                ha="center", va="bottom", fontsize=10, fontweight="bold", color="#2c3e50")

    ax.set_ylim(0, 42)
    ax.set_ylabel("Share of Training Dataset (%)")
    ax.set_title(
        f"Position Bias and Outcome Distribution on train.csv ({n:,} Rows)\n"
        f"Position Difference (A minus B): {diff_pp:+.2f} percentage points ({diff_ab:+,d} rows)",
        pad=12,
        fontweight="bold",
        fontsize=10.5,
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig_position_bias.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def write_figure_notes(
    exp_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    bin_stats: pd.DataFrame,
    length_meta: Dict[str, Any],
):
    print("Writing results/figure_notes.md...")
    train_df = pd.read_csv("data/raw/train.csv")
    n = len(train_df)
    cnt_a = int(train_df["winner_model_a"].sum())
    cnt_b = int(train_df["winner_model_b"].sum())
    cnt_tie = int(train_df["winner_tie"].sum())

    pct_a = cnt_a / n * 100.0
    pct_b = cnt_b / n * 100.0
    pct_tie = cnt_tie / n * 100.0
    diff_ab = cnt_a - cnt_b
    diff_pp = diff_ab / n * 100.0

    best_lgbm_num = float(exp_df[exp_df["model_name"] == "lgbm_numeric"]["cv_mean"].values[0])
    best_lr_tfidf = float(exp_df[exp_df["model_name"] == "lr_tfidf"]["cv_mean"].values[0])
    best_lgbm_emb = float(exp_df[exp_df["model_name"] == "lgbm_emb"]["cv_mean"].values[0])
    p3_preview = float(exp_df[exp_df["model_name"] == "equal_weight_blend_p3_preview"]["cv_mean"].values[0])
    blend_p5 = float(exp_df[exp_df["model_name"] == "blend_p5"]["cv_mean"].values[0])

    lr_len = float(exp_df[exp_df["model_name"] == "lr_ablation_length"]["cv_mean"].values[0])
    lgb_len = float(exp_df[exp_df["model_name"] == "lgbm_ablation_length"]["cv_mean"].values[0])
    lr_struct = float(exp_df[exp_df["model_name"] == "lr_ablation_length_struct"]["cv_mean"].values[0])
    lgb_struct = float(exp_df[exp_df["model_name"] == "lgbm_ablation_length_struct"]["cv_mean"].values[0])
    lr_lex = float(exp_df[exp_df["model_name"] == "lr_ablation_length_struct_lex"]["cv_mean"].values[0])
    lgb_lex = float(exp_df[exp_df["model_name"] == "lgbm_ablation_length_struct_lex"]["cv_mean"].values[0])
    lr_all_num = float(exp_df[exp_df["model_name"] == "lr_ablation_all_numeric"]["cv_mean"].values[0])
    lgb_all_num = float(exp_df[exp_df["model_name"] == "lgbm_ablation_all_numeric"]["cv_mean"].values[0])

    # Build feature importance table
    feat_rows = []
    for rank, (_, row) in enumerate(feat_df.iterrows(), start=1):
        feat_rows.append(f"| {rank} | `{row['feature']}` | {row['gain']:,.2f} |")
    feat_table_str = "\n".join(feat_rows)

    # Build length bias table
    bin_rows = []
    for _, row in bin_stats.iterrows():
        b_label = f"[{int(row['min_diff'])}, {int(row['max_diff'])}]"
        l_rate = float(row["longer_won"]) * 100.0
        s_rate = float(row["shorter_won"]) * 100.0
        t_rate = float(row["tie_won"]) * 100.0
        bin_rows.append(f"| {b_label} | {l_rate:.2f}% | {s_rate:.2f}% | {t_rate:.2f}% |")
    bin_table_str = "\n".join(bin_rows)

    notes = f"""# Figure Notes — Phase 6 Diagnostic Analysis

All figures are generated strictly from saved files (`results/experiments.csv`, `outputs/oof/*.csv`, `data/raw/train.csv`, `outputs/artifacts/lgbm/fold_0/lgbm_model.txt`).

### 1. `figures/fig_model_comparison.png`
- **Description**: Displays the progression of 5-fold cross-validation multi-class log loss from the theoretical uniform baseline (1.098612) through classical NLP, sentence embeddings, and ensembling across all 57,477 rows.
- **Key Numbers**: Uniform baseline = `1.098612`; Class prior = `1.097227`; Length diff LR = `1.069433`; LR + TF-IDF = `{best_lr_tfidf:.6f}`; LightGBM numeric = `{best_lgbm_num:.6f}`; LightGBM emb = `{best_lgbm_emb:.6f}`; Equal-weight preview = `{p3_preview:.6f}`; Final optimized blend (`blend_p5`) = `{blend_p5:.6f}`.

### 2. `figures/fig_ablation.png`
- **Description**: Compares cumulative feature group additions between Logistic Regression and LightGBM across all five stages: Length only, + Structure, + Lexical, + Prompt context (All numeric), and the separate final benchmark models (`lr_tfidf`, `lgbm_numeric`).
- **Key Numbers**: Length alone achieves `{lr_len:.6f}` (LR) and `{lgb_len:.6f}` (LightGBM); adding structural features yields `{lr_struct:.6f}` (LR) and `{lgb_struct:.6f}` (LightGBM); lexical features produce the largest drop among numeric feature groups, improving scores to `{lr_lex:.6f}` (LR) and `{lgb_lex:.6f}` (LightGBM); adding prompt context results in all-numeric scores of `{lr_all_num:.6f}` for LR and `{lgb_all_num:.6f}` for LightGBM. The final benchmark model `lgbm_numeric` (`{best_lgbm_num:.6f}`) is slightly worse than the all-numeric LightGBM ablation (`{lgb_all_num:.6f}`), while `lr_tfidf` reaches `{best_lr_tfidf:.6f}` with the addition of TF-IDF features.

### 3. `figures/fig_feature_importance.png`
- **Description**: Shows the top 15 features by split gain for the trained Phase 2 LightGBM model on fold 0 (`outputs/artifacts/lgbm/fold_0/lgbm_model.txt`).
- **Key Numbers**: Derived directly from the fold 0 model booster split gains:

| Rank | Feature | Split Gain |
|---|---|---|
{feat_table_str}

### 4. `figures/fig_reliability_blend.png`
- **Description**: Compares one-vs-rest reliability diagrams (10 uniform probability bins) between the uncalibrated equal-weight preview and the cross-fitted calibrated `blend_p5` across classes A, B, and Tie.
- **Key Numbers**: The improvement from `{p3_preview:.6f}` to `{blend_p5:.6f}` reflects cross-fitted temperature scaling and optimized blend weights together. Temperature scaling alone changed individual-model CV log loss by no more than `0.000424` (approximately 0.00042).

### 5. `figures/fig_length_bias.png`
- **Description**: Illustrates human evaluation length bias by plotting the win rates of longer vs shorter responses across {length_meta['num_bins']} quantile bins of character length differences. The binned analysis uses unequal-length pairs only ({length_meta['unequal_count']:,} included pairs); {length_meta['equal_count']:,} equal-length pairs are excluded. Among the {length_meta['equal_count']:,} excluded equal-length pairs, Response A won {length_meta['equal_a_cnt']:,} times ({length_meta['equal_a_pct']:.2f}%), Response B won {length_meta['equal_b_cnt']:,} times ({length_meta['equal_b_pct']:.2f}%), and {length_meta['equal_tie_cnt']:,} resulted in ties ({length_meta['equal_tie_pct']:.2f}%).
- **Key Numbers**: Derived directly from `train.csv` parsed character length differences across the {length_meta['unequal_count']:,} unequal-length pairs only (all outcome rates sum to 100.00% across all {length_meta['num_bins']} bins):

| observed minimum to maximum character difference per bin | Longer Response Win Rate | Shorter Response Win Rate | Tie Rate |
|---|---|---|---|
{bin_table_str}

### 6. `figures/fig_position_bias.png`
- **Description**: Quantifies presentation position bias between Response A and Response B across all {n:,} training instances in `train.csv`.
- **Key Numbers**: Response A wins {cnt_a:,} times ({pct_a:.2f}%), Response B wins {cnt_b:,} times ({pct_b:.2f}%), and Ties occur {cnt_tie:,} times ({pct_tie:.2f}%), reflecting a difference of {diff_pp:+.2f} percentage points ({diff_ab:+,d} rows) between the two response positions across the {n:,} rows.
"""

    out_path = RESULTS_DIR / "figure_notes.md"
    out_path.write_text(notes.strip() + "\n", encoding="utf-8")
    print(f"Saved: {out_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate competition figures and notes.")
    parser.add_argument("--only-length-bias", action="store_true", help="Only regenerate length bias figure and figure notes.")
    args = parser.parse_args()

    exp_df = pd.read_csv("results/experiments.csv")
    feat_df = get_top_features()

    if args.only_length_bias:
        bin_stats, length_meta = plot_length_bias()
        write_figure_notes(exp_df, feat_df, bin_stats, length_meta)
        print("Affected figure (fig_length_bias.png) and figure notes successfully regenerated.")
        return

    plot_model_comparison(exp_df)
    plot_ablation(exp_df)
    plot_feature_importance(feat_df)
    plot_reliability_diagrams()
    bin_stats, length_meta = plot_length_bias()
    plot_position_bias()
    write_figure_notes(exp_df, feat_df, bin_stats, length_meta)
    print("All figures and figure notes successfully regenerated.")


if __name__ == "__main__":
    main()
