# Final Project Summary — Kaggle LLM Preference Prediction

Generated automatically by `scripts/make_final_summary.py` from verified saved artifacts:
- `results/experiments.csv`
- `results/phase5_lite.md`
- `results/figure_notes.md`
- `outputs/kaggle/run_log.json`

---

## 1. Executive Summary & Objective

The objective of this competition is to predict human preferences between pairs of LLM responses (`winner_model_a`, `winner_model_b`, `winner_tie`) given a user prompt from the LMSYS Chatbot Arena. The evaluation metric is **multi-class log loss** (lower is better), where a uniform random guess achieves the theoretical baseline of $\ln(3) \sim 1.098612$.

Across 7 project phases, we engineered a rigorous machine learning pipeline progressing from classical NLP and tabular tree-based models to sentence embeddings and transformer fine-tuning:
- **Phase 2 Scored Kaggle Submission**: Public Leaderboard **1.029380** (5-Fold CV: **1.026843**), ensembling Logistic Regression on TF-IDF word n-grams and LightGBM on engineered tabular features.
- **Phase 3 Sentence Embeddings**: Precomputed `all-MiniLM-L6-v2` 384-d dense embeddings trained with LightGBM and a 2-layer MLP, dropping single-model CV log loss to **1.029262**.
- **Phase 3 Clean Ensemble Benchmark**: An unweighted equal-weight blend of the four diverse models (`lr_tfidf`, `lgbm_numeric`, `lgbm_emb`, `mlp_emb`) achieved **1.024749** across all 57,477 rows.
- **Phase 4 Transformer Fine-Tuning**: Fine-tuned `microsoft/deberta-v3-small` on Kaggle GPU across folds 1–4, achieving fold 0 out-of-fold log loss of **1.057181** (11,497 rows).
- **Phase 5 Calibration & Blending**: Cross-fitted temperature scaling and SLSQP blend weights reached **1.024109** across all 57,477 rows.

---

## 2. Dataset & Grouped Validation Protocol

- **Dataset Size**: 57,477 training instances in `data/raw/train.csv`.
- **Validation Scheme**: **5-Fold StratifiedGroupKFold**, grouped strictly by the SHA-256 hash of the normalized prompt (`data/processed/folds.csv`).
- **Design Rationale**: Grouping by prompt guarantees that no prompt observed in training appears in the validation fold, evaluating generalization to unseen prompt groups.
- **Data Integrity & Augmentation**:
  - Response position swap augmentation ($A \leftrightarrow B$, with labels swapped) was applied exclusively to training partitions.
  - Validation partitions remained untouched original rows.
  - Test-time inference uses bidirectional swap-averaging: $\hat{P} = \frac{1}{2} (P(A, B) + \text{unswap}(P(B, A)))$.

---

## 3. Comprehensive Model Benchmark

The complete five-fold models and their corresponding blends are evaluated using the shared five-fold protocol. DeBERTa is reported separately as a partial fold-0 evaluation. The four complete models (and their blends and baselines) have 57,477-row five-fold OOF coverage, whereas DeBERTa-v3-small was evaluated exclusively on fold 0 with 11,497 rows.

| Model / Strategy | Phase | CV Log Loss | CV Std | Accuracy | Rows Covered | Description / Pipeline |
|---|---|---|---|---|---|---|
| `uniform` | P1 | 1.098612 | 0.000000 | 0.3491 | 57,477 | Theoretical baseline $P = [1/3, 1/3, 1/3]$ |
| `class_prior` | P1 | 1.097227 | 0.000005 | 0.3491 | 57,477 | Empirical marginal prior probabilities |
| `length_logistic_regression` | P1 | 1.069433 | 0.002201 | 0.4330 | 57,477 | Single-feature logistic regression on character length diff |
| `lr_ablation_length` | P2 | 1.057335 | 0.003063 | 0.4518 | 57,477 | LR ($C=0.2$) on length features |
| `lgbm_ablation_length` | P2 | 1.050966 | 0.003593 | 0.4517 | 57,477 | LightGBM on length features |
| `lr_ablation_length_struct` | P2 | 1.056105 | 0.002873 | 0.4500 | 57,477 | LR on length + structural features |
| `lgbm_ablation_length_struct` | P2 | 1.049895 | 0.003063 | 0.4523 | 57,477 | LightGBM on length + structural features |
| `lr_ablation_length_struct_lex` | P2 | 1.045955 | 0.002422 | 0.4607 | 57,477 | LR on length + structure + lexical features |
| `lgbm_ablation_length_struct_lex` | P2 | 1.034363 | 0.003089 | 0.4650 | 57,477 | LightGBM on length + structure + lexical features |
| `lr_ablation_all_numeric` | P2 | 1.045979 | 0.002368 | 0.4607 | 57,477 | LR on all 39 numeric features (+ prompt context) |
| `lgbm_ablation_all_numeric` | P2 | 1.032591 | 0.003164 | 0.4668 | 57,477 | LightGBM on all 39 numeric features (+ prompt context) |
| `lr_tfidf` | P2 | 1.031308 | 0.002858 | 0.4712 | 57,477 | LR on TF-IDF word n-grams (1-2) + tuned $C$ |
| `lgbm_numeric` | P2 | 1.032747 | 0.002422 | 0.4667 | 57,477 | Tuned LightGBM on 39 engineered numeric features |
| `blend_50_50` | P2 | **1.026843** | 0.002362 | 0.4747 | 57,477 | 50/50 blend of `lr_tfidf` + `lgbm_numeric` (**LB: 1.029380**) |
| `lgbm_emb` | P3 | 1.029262 | 0.002519 | 0.4689 | 57,477 | LightGBM on 810 features (384-d emb diff, abs diff, cos + num) |
| `mlp_emb` | P3 | 1.034968 | 0.003894 | 0.4659 | 57,477 | 2-layer MLP (256/64) on 810 features with inner ES |
| `equal_weight_blend_p3_preview` | P3 | **1.024749** | 0.002339 | 0.4764 | 57,477 | **Cleaner Benchmark**: Equal weight $(M_1 + M_2 + M_3 + M_4)/4$ |
| `blend_p5` | P5 | **1.024109** | 0.002338 | 0.4763 | 57,477 | Cross-fitted temperature scaling + SLSQP weights |
| `deberta_v3_small_fold0_partial` | P4 | 1.057181 | 0.000000 | 0.4499 | 11,497 | DeBERTa-v3-small fine-tuned on folds 1-4; **Fold 0 only** |

---

## 4. Kaggle Submission vs. Cross-Validation Distinction

It is critical to distinguish between official Kaggle Leaderboard scores and local cross-validation:
1. **Official Kaggle Submission (Phase 2)**:
   - Notebook: `notebooks/kaggle/phase2_inference.ipynb`
   - Model: 50/50 probability blend of `lr_tfidf` and `lgbm_numeric`.
   - **Kaggle Public Leaderboard Score**: **`1.029380`**
   - **Local 5-Fold CV Score**: **`1.026843`**
   - The close agreement (approx 0.0025 gap) confirms high fidelity of the local grouped validation protocol to the hidden test distribution.
2. **Subsequent Research Phases (Phases 3–6)**:
   - Evaluated strictly within local 5-fold cross-validation (or fold 0 for DeBERTa on Kaggle GPU).
   - Local CV improvements (e.g. `blend_eq` at `1.024749` and `blend_p5` at `1.024109`) represent genuine offline gains but were not submitted to the public leaderboard.

---

## 5. DeBERTa-v3 Fine-Tuning Status (Phase 4)

- **Model**: `microsoft/deberta-v3-small` (3-class sequence classification head).
- **Execution Environment**: Kaggle GPU (Tesla T4, PyTorch 2.11.0+cu128).
- **Token Budget**: 512 total tokens ([CLS] prompt [SEP] response A [SEP] response B [SEP]), allocated with prompt $\le 96$ tokens and responses $\le 192$ tokens via head+tail truncation.
- **Training Protocol**: Trained across folds 1–4 (45,980 rows) for 2 epochs with fp16 compute, float32 master weights, linear warm-up/decay, and swap augmentation.
- **Progressive Epoch Loss**: Epoch 1: `1.079497` $\rightarrow$ Epoch 2: `1.057181`.
- **Partial OOF Status**: Evaluated exclusively on held-out **fold 0** (11,497 rows), reaching **1.057181**. Per competition Rule 11, this partial fold-0 prediction is preserved for diagnostic benchmarking but excluded from the full 57,477-row Phase 5 ensemble.

---

## 6. Validation Caveat & Ensemble Integrity

### Indirect Validation-Label Dependency in Phase 5
- In Phase 5 LITE, temperature scaling and SLSQP blend weights were cross-fitted (parameters fitted on 4 folds, evaluated on the 5th fold).
- However, all four constituent models (`lr_tfidf`, `lgbm_numeric`, `lgbm_emb`, `mlp_emb`) were tuned, early-stopped, and selected using the full 5-fold OOF dataset.
- Post-processing decisions (selecting temperature scaling, tuning clipping thresholds, and ensembling model classes) were guided by evaluating against these OOF predictions.
- Consequently, `blend_p5` (1.024109) carries an **indirect meta-level validation-label dependency**.
- **Important**: Because the exact magnitude of this indirect leakage effect has not been measured, **we do not claim that the leakage effect is negligible**.

### Phase 3 Equal-Weight Blend as the Cleaner Benchmark
- In contrast, the **Phase 3 Equal-Weight Blend** (`equal_weight_blend_p3_preview` = **1.024749**) avoids fitted temperature calibration and optimized blend weights:
  - Simple unweighted average: $(M_1 + M_2 + M_3 + M_4) / 4$ with fixed $0.25$ weights.
  - Avoids parameter fitting on out-of-fold predictions at the ensembling stage.
  - While this eliminates post-processing optimization bias, it does not imply that the upstream model selection and architecture choices were entirely free of validation feedback.

---

## 7. Key Empirical Findings (from Diagnostic Phase 6)

1. **Position Bias**:
   - Across all 57,477 training examples, Model A wins 20,064 times (34.91%), Model B wins 19,652 times (34.19%), and Ties occur 17,761 times (30.90%).
   - Model A holds a descriptive advantage of **+0.72 percentage points (+412 rows)** over Model B.
2. **Length Bias**:
   - Analysis of 57,060 unequal-length pairs reveals that win rate correlates monotonically with length difference: when $|\text{len}_A - \text{len}_B| \le 62$, the longer response wins 30.44% of the time; when $|\text{len}_A - \text{len}_B| > 1,320$, the longer response win rate surges to **58.81%**.
   - Among the 417 excluded equal-length pairs, ties account for **74.82%** (312 pairs), confirming that perceived difference is heavily driven by length.
3. **Feature Gains**:
   - Tabular booster gain is overwhelmingly dominated by length and structure differences: `lines_asym_diff` (gain: 40,977.82) and `chars_asym_diff` (gain: 15,908.29).
4. **Calibration**:
   - Temperature scaling alone shifted individual CV log losses by at most 0.000424, confirming that raw probability ranks from tree ensembles and linear models were already reasonably calibrated.
