# Figure Notes — Phase 6 Diagnostic Analysis

All figures are generated strictly from saved files (`results/experiments.csv`, `outputs/oof/*.csv`, `data/raw/train.csv`, `outputs/artifacts/lgbm/fold_0/lgbm_model.txt`).

### 1. `figures/fig_model_comparison.png`
- **Description**: Displays the progression of 5-fold cross-validation multi-class log loss from the theoretical uniform baseline (1.098612) through classical NLP, sentence embeddings, and ensembling across all 57,477 rows.
- **Key Numbers**: Uniform baseline = `1.098612`; Class prior = `1.097227`; Length diff LR = `1.069433`; LR + TF-IDF = `1.031308`; LightGBM numeric = `1.032747`; LightGBM emb = `1.029262`; Equal-weight preview = `1.024749`; Final optimized blend (`blend_p5`) = `1.024109`.

### 2. `figures/fig_ablation.png`
- **Description**: Compares cumulative feature group additions between Logistic Regression and LightGBM across all five stages: Length only, + Structure, + Lexical, + Prompt context (All numeric), and the separate final benchmark models (`lr_tfidf`, `lgbm_numeric`).
- **Key Numbers**: Length alone achieves `1.057335` (LR) and `1.050966` (LightGBM); adding structural features yields `1.056105` (LR) and `1.049895` (LightGBM); lexical features produce the largest drop among numeric feature groups, improving scores to `1.045955` (LR) and `1.034363` (LightGBM); adding prompt context results in all-numeric scores of `1.045979` for LR and `1.032591` for LightGBM. The final benchmark model `lgbm_numeric` (`1.032747`) is slightly worse than the all-numeric LightGBM ablation (`1.032591`), while `lr_tfidf` reaches `1.031308` with the addition of TF-IDF features.

### 3. `figures/fig_feature_importance.png`
- **Description**: Shows the top 15 features by split gain for the trained Phase 2 LightGBM model on fold 0 (`outputs/artifacts/lgbm/fold_0/lgbm_model.txt`).
- **Key Numbers**: Derived directly from the fold 0 model booster split gains:

| Rank | Feature | Split Gain |
|---|---|---|
| 1 | `lines_asym_diff` | 40,977.82 |
| 2 | `chars_asym_diff` | 15,908.29 |
| 3 | `chars_sym_mean` | 14,472.24 |
| 4 | `refusal_phrases_asym_diff` | 12,508.81 |
| 5 | `chars_sym_abs_diff` | 8,815.90 |
| 6 | `lines_sym_abs_diff` | 6,703.73 |
| 7 | `refusal_phrases_sym_mean` | 5,669.56 |
| 8 | `words_sym_abs_diff` | 5,514.70 |
| 9 | `digits_sym_mean` | 5,413.60 |
| 10 | `prompt_chars` | 4,907.19 |
| 11 | `prompt_overlap_sym_abs_diff` | 4,683.86 |
| 12 | `words_sym_mean` | 4,341.30 |
| 13 | `prompt_overlap_sym_mean` | 4,058.58 |
| 14 | `prompt_words` | 3,744.90 |
| 15 | `prompt_overlap_asym_diff` | 3,630.20 |

### 4. `figures/fig_reliability_blend.png`
- **Description**: Compares one-vs-rest reliability diagrams (10 uniform probability bins) between the uncalibrated equal-weight preview and the cross-fitted calibrated `blend_p5` across classes A, B, and Tie.
- **Key Numbers**: The improvement from `1.024749` to `1.024109` reflects cross-fitted temperature scaling and optimized blend weights together. Temperature scaling alone changed individual-model CV log loss by no more than `0.000424` (approximately 0.00042).

### 5. `figures/fig_length_bias.png`
- **Description**: Illustrates human evaluation length bias by plotting the win rates of longer vs shorter responses across 8 quantile bins of character length differences. The binned analysis uses unequal-length pairs only (57,060 included pairs); 417 equal-length pairs are excluded. Among the 417 excluded equal-length pairs, Response A won 60 times (14.39%), Response B won 45 times (10.79%), and 312 resulted in ties (74.82%).
- **Key Numbers**: Derived directly from `train.csv` parsed character length differences across the 57,060 unequal-length pairs only (all outcome rates sum to 100.00% across all 8 bins):

| observed minimum to maximum character difference per bin | Longer Response Win Rate | Shorter Response Win Rate | Tie Rate |
|---|---|---|---|
| [1, 62] | 30.44% | 29.12% | 40.44% |
| [63, 151] | 33.18% | 30.89% | 35.93% |
| [152, 266] | 36.74% | 29.25% | 34.02% |
| [267, 413] | 38.95% | 28.39% | 32.66% |
| [414, 602] | 43.68% | 27.35% | 28.97% |
| [603, 873] | 47.79% | 24.66% | 27.56% |
| [874, 1320] | 52.79% | 23.10% | 24.11% |
| [1321, 51223] | 58.81% | 20.34% | 20.86% |

### 6. `figures/fig_position_bias.png`
- **Description**: Quantifies presentation position bias between Response A and Response B across all 57,477 training instances in `train.csv`.
- **Key Numbers**: Response A wins 20,064 times (34.91%), Response B wins 19,652 times (34.19%), and Ties occur 17,761 times (30.90%), reflecting a difference of +0.72 percentage points (+412 rows) between the two response positions across the 57,477 rows.
