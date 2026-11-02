# Kaggle LMSYS Chatbot Arena - LLM Preference Prediction

Predict human preference probabilities for pairs of LLM responses given a user prompt: $P(\text{Model A preferred})$, $P(\text{Model B preferred})$, and $P(\text{Tie})$.

- **Metric**: Multi-class Log Loss (lower is better).
- **Theoretical Baseline**: Uniform random guess $\ln(3) \approx 1.098612$.
- **Kaggle Public Leaderboard Scored Entry (Phase 2)**: **`1.029380`** (5-Fold CV: `1.026843`).
- **Clean Ensemble Offline Benchmark (Phase 3)**: **`1.024749`** (5-Fold CV across all 57,477 rows).
- **Optimized Ensemble Offline Result (Phase 5)**: **`1.024109`** (5-Fold CV across all 57,477 rows).

---

## Table of Contents
1. [Project Overview & Kaggle Task](#project-overview--kaggle-task)
2. [Dataset & Validation Strategy](#dataset--validation-strategy)
3. [Model Progression & Benchmark Results](#model-progression--benchmark-results)
4. [Validation Caveats & Benchmark Integrity](#validation-caveats--benchmark-integrity)
5. [Repository Structure](#repository-structure)
6. [Local Environment & Reproduction Setup](#local-environment--reproduction-setup)
7. [Kaggle Submission Workflow](#kaggle-submission-workflow)
8. [Phase Summaries](#phase-summaries)

---

## Project Overview & Kaggle Task

In the LMSYS Chatbot Arena, users converse with two anonymous language models simultaneously and judge which response is superior or declare a tie. This Kaggle code competition challenges participants to predict these preference distributions across three classes:
1. `winner_model_a` ($y = 0$)
2. `winner_model_b` ($y = 1$)
3. `winner_tie` ($y = 2$)

### Competition Format & Constraints
- **Code Competition**: Submissions are evaluated by committing a Kaggle Notebook that executes inference on a hidden test dataset (~25,000 rows).
- **Execution Constraints**: Scoring environment runs with **Internet OFF**, within a 9-hour timeout limit on a Kaggle container.
- **Self-Contained Artifacts**: All model weights, vocabulary files, feature extractors, and dependencies must be pre-packaged into Kaggle Datasets mounted under `/kaggle/input/`.

---

## Dataset & Validation Strategy

### Dataset Specifications
- **Source**: `data/raw/train.csv` (57,477 rows, 55,752 unique prompts).
- **Label Balance**:
  - Response A wins: 20,064 rows (34.91%)
  - Response B wins: 19,652 rows (34.19%)
  - Ties: 17,761 rows (30.90%)
  - Position bias gap: +0.72 percentage points (+412 rows) favoring Response A.

### Grouped 5-Fold Validation Protocol
To reliably predict performance on unseen conversations, the validation scheme enforces strict group isolation:
- **Splitting Scheme**: `StratifiedGroupKFold` ($k = 5$), grouped by the SHA-256 hash of the normalized prompt (`data/processed/folds.csv`).
- **Zero Leakage**: No prompt appears in both training and validation sets. This evaluates generalization to unseen prompt groups.
- **Symmetric Augmentation**: Response position swap augmentation ($A \leftrightarrow B$ with labels swapped) is applied exclusively to training partitions. Validation sets remain unaugmented original rows.
- **Swap-Averaged Inference**: At test time, predictions are generated bidirectionally and averaged:
  $$\hat{P} = \frac{1}{2} \Big( P(A, B) + \text{unswap}(P(B, A)) \Big)$$

---

## Model Progression & Benchmark Results

Every reported number is derived from saved out-of-fold predictions in `results/experiments.csv`. The four complete models (and their blends and baselines) have 57,477-row five-fold OOF coverage, while DeBERTa-v3-small was evaluated exclusively on fold 0 with 11,497 rows.

| Model / Pipeline | Phase | 5-Fold CV Log Loss | CV Std | Accuracy | Rows Covered | Key Highlights |
|---|---|---|---|---|---|---|
| `uniform` | P1 | 1.098612 | 0.000000 | 0.3491 | 57,477 | Flat baseline $P=[1/3, 1/3, 1/3]$ |
| `class_prior` | P1 | 1.097227 | 0.000005 | 0.3491 | 57,477 | Marginal class distribution prior |
| `length_logistic_regression` | P1 | 1.069433 | 0.002201 | 0.4330 | 57,477 | Single feature: character length diff |
| `lr_ablation_length` | P2 | 1.057335 | 0.003063 | 0.4518 | 57,477 | Logistic Regression on length features |
| `lgbm_ablation_length` | P2 | 1.050966 | 0.003593 | 0.4517 | 57,477 | LightGBM on length features |
| `lr_ablation_length_struct` | P2 | 1.056105 | 0.002873 | 0.4500 | 57,477 | LR on length + structure |
| `lgbm_ablation_length_struct` | P2 | 1.049895 | 0.003063 | 0.4523 | 57,477 | LightGBM on length + structure |
| `lr_ablation_length_struct_lex` | P2 | 1.045955 | 0.002422 | 0.4607 | 57,477 | LR on length + structure + lexical |
| `lgbm_ablation_length_struct_lex` | P2 | 1.034363 | 0.003089 | 0.4650 | 57,477 | LightGBM on length + structure + lexical (largest drop) |
| `lr_ablation_all_numeric` | P2 | 1.045979 | 0.002368 | 0.4607 | 57,477 | LR on all 39 numeric features |
| `lgbm_ablation_all_numeric` | P2 | 1.032591 | 0.003164 | 0.4668 | 57,477 | LightGBM on all 39 numeric features |
| `lr_tfidf` | P2 | 1.031308 | 0.002858 | 0.4712 | 57,477 | LR on TF-IDF word n-grams (1-2) + tuned $C$ |
| `lgbm_numeric` | P2 | 1.032747 | 0.002422 | 0.4667 | 57,477 | Tuned LightGBM on 39 tabular features |
| **`blend_50_50`** | **P2** | **1.026843** | **0.002362** | **0.4747** | **57,477** | **Official Scored Entry (Public LB: 1.029380)** |
| `lgbm_emb` | P3 | 1.029262 | 0.002519 | 0.4689 | 57,477 | LightGBM on 810 emb+numeric features |
| `mlp_emb` | P3 | 1.034968 | 0.003894 | 0.4659 | 57,477 | 2-layer MLP (256/64) on 810 features |
| **`equal_weight_blend_p3_preview`** | **P3** | **1.024749** | **0.002339** | **0.4764** | **57,477** | **Clean Benchmark**: Equal weight $(M_1+M_2+M_3+M_4)/4$ |
| **`blend_p5`** | **P5** | **1.024109** | **0.002338** | **0.4763** | **57,477** | Cross-fitted temperature scaling + SLSQP weights |
| `deberta_v3_small_fold0_partial` | P4 | 1.057181 | N/A | 0.4499 | 11,497 | DeBERTa-v3-small fine-tune (**Fold 0 only; not in blends**) |

### Kaggle Public Leaderboard vs. Cross-Validation
- **Phase 2 Scored Entry (`blend_50_50`)**:
  - The only scored Kaggle submission across all project phases is the Phase 2 50/50 blend (`lr_tfidf` + `lgbm_numeric`), achieving public log loss **`1.029380`** (local 5-fold CV: **`1.026843`**).
  - Tracking delta approx 0.0025, confirming strong CV-to-LB alignment.
- **Offline Benchmark Progression (Never Submitted)**:
  - Subsequent gains (`lgbm_emb` at `1.029262`, equal-weight blend at `1.024749`, and `blend_p5` at `1.024109`) reflect local cross-validation experiments only and were never submitted to the Kaggle public leaderboard. We never predict an unsubmitted leaderboard score.
  - An integrated four-model inference notebook for Phase 5 was not built and remains future work.

### DeBERTa-v3 Fine-Tuning Status (Phase 4)
- **Model**: `microsoft/deberta-v3-small` trained on Kaggle GPU (Tesla T4, PyTorch 2.11.0+cu128).
- **Token Budget**: 512 total tokens ([CLS] prompt <= 96 [SEP] response A <= 192 [SEP] response B <= 192 [SEP]).
- **Scope**: Trained across folds 1-4 (45,980 rows) for 2 epochs; evaluated exclusively on held-out **fold 0** (11,497 rows, log loss 1.057181, accuracy 44.99%, fold std N/A, not included in any blend).
- **Run Outcome**: Kaggle Version #3 training ran successfully and generated out-of-fold predictions, but failed on a post-training smoke-test check cell due to a FileNotFoundError. Fold 0 OOF predictions, test predictions, and run_log.json were downloaded. The final_model/ directory was listed in the Kaggle Output tab (containing config.json, model.safetensors, tokenizer_config.json, and tokenizer.json), but these model files were not downloaded or independently verified locally.
- **Ensemble Exclusion**: Because DeBERTa has only partial out-of-fold coverage (fold 0 only), it is preserved as an independent diagnostic benchmark and excluded from the 57,477-row Phase 3 and Phase 5 blends.

---

## Validation Caveats & Benchmark Integrity

### Indirect Validation-Label Dependency in Phase 5
- The Phase 5 optimized blend (`blend_p5` = **`1.024109`**) applies cross-fitted temperature scaling and SLSQP blend weights across 5 folds.
- Outer-fold evaluation of Phase 5 is not fully nested because temperatures were fitted on data that included the outer held-out fold, indirectly influencing blend-weight fitting. The constituent models (`lr_tfidf`, `lgbm_numeric`, `lgbm_emb`, `mlp_emb`) were also tuned, feature-selected, and early-stopped using the full 5-fold OOF dataset.
- Post-processing pipeline choices (selecting temperature scaling, probability clipping, and model inclusion) were explored and decided on these same OOF predictions.
- **Important**: This introduces an indirect meta-level validation-label dependency. The effect on CV has not been measured and may be optimistic; do not compare the 0.0006 delta with fold standard deviation as a significance test, and we do not claim that the leakage effect is negligible.
- Full-fit Phase 5 temperatures were printed by the original training script but not saved as a dedicated artifact.

### Phase 3 Equal-Weight Blend as the Cleaner Benchmark
- For rigorous evaluation, the **Phase 3 Equal-Weight Blend** (`equal_weight_blend_p3_preview` = **`1.024749`**) serves as the cleaner benchmark:
  - Has no fitted parameters, avoiding fitted temperature calibration and optimized blend weights.
  - Simple unweighted average: 0.25 * (P_lr_tfidf + P_lgbm_numeric + P_lgbm_emb + P_mlp_emb) with fixed 0.25 weights.
  - While avoiding post-processing parameter fitting on out-of-fold predictions, this does not imply that the overall model-selection process is entirely free of validation bias.

---

## Repository Structure

```
kaggle-llm-preference/
├── data/
│   ├── raw/                   # Competition inputs (train.csv, test.csv, sample_submission.csv)
│   └── processed/             # folds.csv (StratifiedGroupKFold prompt-hash split)
├── src/
│   ├── data.py                # Text parsing, label derivation, cleaning utilities
│   ├── folds.py               # Prompt-hash StratifiedGroupKFold generator
│   ├── metrics.py             # Multi-class log loss with strict edge clipping
│   ├── features.py            # 39 engineered tabular features (length, struct, lexical)
│   ├── tokenization.py        # Tokenizer budget parsing for DeBERTa (head+tail truncation)
│   ├── blend.py               # Ensembling, SLSQP optimization, temperature calibration
│   └── models/
│       ├── classical.py       # Logistic Regression TF-IDF & LightGBM tabular pipelines
│       ├── embeddings.py      # all-MiniLM-L6-v2 dense embedding generators & diff features
│       └── neural.py          # PyTorch 2-layer MLP classifier with inner early stopping
├── notebooks/kaggle/
│   ├── phase2_inference.ipynb # Official Kaggle scoring notebook (LB: 1.029380)
│   ├── phase3_gpu_embeddings.ipynb # Fallback sentence embedding extraction notebook
│   └── phase4_deberta_train.ipynb  # Self-contained Kaggle GPU DeBERTa fine-tuning
├── outputs/
│   ├── oof/                   # Out-of-fold prediction CSVs for all 5 folds (57,477 rows)
│   ├── test/                  # Local test set predictions
│   ├── artifacts/             # Serialized models, vectorizers, scalers for Kaggle upload
│   └── kaggle/                # Kaggle GPU execution logs (run_log.json)
├── results/
│   ├── experiments.csv        # Centralized experiment registry across all phases
│   ├── final_summary.md       # Dynamically generated comprehensive project report
│   ├── phase5_lite.md         # Calibration, SLSQP weights, and clipping analysis
│   └── figure_notes.md        # Exact empirical stats cited in diagnostic figures
├── figures/                   # 200 DPI diagnostic plots
│   ├── fig_model_comparison.png    # Horizontal CV progression bar chart
│   ├── fig_ablation.png            # 5-stage feature group ablation
│   ├── fig_feature_importance.png  # Top 15 LightGBM split gain features
│   ├── fig_reliability_blend.png   # 10-bin calibration curves (equal vs blend_p5)
│   ├── fig_length_bias.png         # Win rates by length diff across 8 quantiles
│   └── fig_position_bias.png       # Response A vs B distribution and gap callout
├── scripts/
│   ├── make_folds.py          # Generates folds.csv
│   ├── run_audit.py           # Dataset audit and label balance verification
│   ├── run_baselines.py       # Phase 1 baseline execution
│   ├── run_phase2.py          # Phase 2 feature extraction & classical model training
│   ├── run_phase3.py          # Phase 3 sentence embeddings, LightGBM, MLP training
│   ├── eval_phase4.py         # Evaluates DeBERTa fold 0 partial OOF
│   ├── run_phase5_lite.py     # Cross-fitted temperature scaling & SLSQP blending
│   ├── make_figures.py        # Generates publication figures and figure notes
│   └── make_final_summary.py  # Generates results/final_summary.md from saved artifacts
├── tests/                     # 76-test pytest test suite
├── requirements.txt           # Exact frozen environment (41 pinned packages)
├── requirements-core.txt      # Direct unpinned dependencies
└── PROJECT_BRIEF.md           # Master competition specification and rules
```

---

## Local Environment & Reproduction Setup

### System Requirements
- OS: Windows 10/11 (or Linux / macOS)
- Python: `3.12`
- Compute: CPU-only locally (8+ cores, 16+ GB RAM recommended)

### Environment Setup (PowerShell)
```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 3. Install dependencies
# Option A: Exact frozen dependencies (Windows CPU PyTorch wheel)
.\.venv\Scripts\pip.exe install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Option B: Core direct dependencies
.\.venv\Scripts\pip.exe install -r requirements-core.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

> **Note on PyTorch (`torch==2.15.0+cpu`)**:
> PyPI does not host wheels with the `+cpu` local version identifier. To install PyTorch for CPU on Windows, you must provide the `--extra-index-url https://download.pytorch.org/whl/cpu` flag.

### Running Tests
To verify pipeline integrity, run the complete unit test suite:
```powershell
.\.venv\Scripts\python.exe -m pytest -q
# Expected: 76 passed
```

### Full Pipeline Reproduction Steps
```powershell
# 1. Create 5-fold prompt-isolated split
.\.venv\Scripts\python.exe scripts/make_folds.py

# 2. Verify data integrity and audit distributions
.\.venv\Scripts\python.exe scripts/run_audit.py

# 3. Run baselines (Uniform, Class Prior, Length Diff LR)
.\.venv\Scripts\python.exe scripts/run_baselines.py

# 4. Extract features, train classical models & generate Phase 2 artifacts
.\.venv\Scripts\python.exe scripts/run_phase2.py

# 5. Extract MiniLM sentence embeddings, train LightGBM & MLP
.\.venv\Scripts\python.exe scripts/run_phase3.py

# 6. Execute Phase 5 cross-fitted calibration and SLSQP blending
.\.venv\Scripts\python.exe scripts/run_phase5_lite.py

# 7. Generate diagnostic figures and notes
.\.venv\Scripts\python.exe scripts/make_figures.py

# 8. Generate final summary report
.\.venv\Scripts\python.exe scripts/make_final_summary.py
```

---

## Kaggle Submission Workflow

The official competition submission was performed in Phase 2 via `notebooks/kaggle/phase2_inference.ipynb`:

1. **Package Artifacts for Upload**:
   The fitted models and preprocessors from `outputs/artifacts/` are packaged and uploaded as a Kaggle Dataset:
   - `outputs/artifacts/lr/` (`tfidf_vectorizer.joblib`, `scaler.joblib`, `lr_model.joblib`)
   - `outputs/artifacts/lgbm/` (LightGBM booster text models per fold)
   - `src/` modules needed for runtime feature extraction (`src/data.py`, `src/features.py`)
2. **Attach Kaggle Dataset**:
   In the Kaggle Notebook settings:
   - Attach the competition dataset (`lmsys-chatbot-arena`).
   - Attach the uploaded model dataset under `/kaggle/input/kaggle-phase2-artifacts/`.
3. **Inference Execution**:
   - Set **Internet OFF**.
   - The notebook parses the hidden test set in memory, extracts all 39 tabular features and TF-IDF representations dynamically, and computes swap-averaged predictions:
     $$\hat{P} = 0.50 \cdot P_{\text{lr}} + 0.50 \cdot P_{\text{lgbm}}$$
   - Writes `submission.csv` with columns: `id,winner_model_a,winner_model_b,winner_tie`.
4. **Commit & Submit**:
   - The notebook is committed and scored on Kaggle, achieving **`1.029380`** on the public leaderboard.

---

## Phase Summaries

- **Phase 0 (Setup & Audit)**: Verified label consistency, schema, multi-turn characteristics, and created `data/processed/folds.csv`.
- **Phase 1 (Baselines)**: Established benchmarks: Uniform (1.098612), Class Prior (1.097227), Length Diff LR (1.069433).
- **Phase 2 (Classical Models)**: Extracted 39 features across length, structure, lexical, and prompt context. Trained `lr_tfidf` (1.031308), `lgbm_numeric` (1.032747), and `blend_50_50` (1.026843; LB 1.029380).
- **Phase 3 (Dense Embeddings)**: Generated 384-d sentence embeddings with `all-MiniLM-L6-v2`. Trained `lgbm_emb` (1.029262) and `mlp_emb` (1.034968). Preview equal-weight blend reached 1.024749.
- **Phase 4 (Transformer Fine-Tuning)**: Fine-tuned `microsoft/deberta-v3-small` on Kaggle GPU across folds 1-4, achieving fold 0 out-of-fold log loss of 1.057181.
- **Phase 5 (Calibration & Blending)**: Cross-fitted temperature scaling and SLSQP optimization over 4 full-coverage models to reach 1.024109.
- **Phase 6 (Diagnostic Analysis)**: Produced 6 publication-quality figures investigating length bias, position bias, feature gains, and reliability curves.
- **Phase 7 (Packaging)**: Prepared presentation-ready documentation, core dependency specifications, and automated summary generators.
