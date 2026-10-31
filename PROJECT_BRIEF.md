# PROJECT_BRIEF.md: Kaggle "LLM Classification Finetuning" (v2)

3. Truncation will hit hard in Phase 4. The median response is about 169 words, roughly 220 tokens, which is over the 192-token per-response budget. That means roughly half of responses get cut, and some are cut heavily. So the transformer never sees the full length, and your length features stay useful in the final blend. That is a good point for the analysis.
Predict P(A preferred), P(B preferred), P(tie) for Chatbot Arena response pairs.
Metric: multi-class log loss (lower is better). Uniform baseline = ln(3) = 1.0986.
Deliverables: reproducible repo, a scored Kaggle notebook submission, results tables and figures.
Out of scope for now: report, slides, website.

## This is a CODE COMPETITION (verified)
- The scored submission MUST be a committed Kaggle Notebook that writes submission.csv.
- During scoring: internet OFF, 9-hour limit, and Kaggle swaps in the hidden test set (~25k rows). The visible test.csv is only a tiny sample, so never assume its row count.
- A locally generated submission.csv is for format validation only. It is NOT a competition entry.
- Everything the inference notebook needs (fitted models, vectorizers, scalers, calibration parameters, tokenizer and model weights, project source code) must be uploaded as Kaggle datasets and loaded from /kaggle/input. No downloads at scoring time.
   14. NEVER use model_a or model_b as features in any phase: they do not exist in test.csv. They may be used only in Phase 6 analysis (e.g., per-model win rates).
## Hard rules
1. Work only inside this project folder. Never delete files. Use .venv only.
2. Never look for or use Kaggle credentials. I download data manually into data/raw/, run Kaggle notebooks manually, and submit manually.
3. Inspect the real files before coding. Never assume the schema. Derive the label mapping (winner_model_a, winner_model_b, winner_tie) and the submission columns from train.csv and sample_submission.csv. Verify that every training row has exactly one winner label.
4. Every number you report must come from a saved file in results/. Never use remembered or invented numbers.
5. Never tune on the public leaderboard. All selection uses cross-validation.
6. Seed 42 everywhere. One shared folds file for all models.
7. Do ONLY the phase I name. Begin each phase with an implementation plan and wait for my approval. End each phase with a walkthrough (what was done, files, metrics, problems) and stop until I say "approved".
8. No dependencies beyond the lists below without asking and justifying.
9. Validation integrity: never use an outer validation fold for early stopping, calibration fitting, feature selection, or hyperparameter choice. Use inner splits or cross-fitting. Fit every vectorizer, scaler and encoder on the training partition only.
10. Augmentation integrity: assign original rows to folds first. A/B swap augmentation applies to the TRAINING partition only. Validation rows are never augmented; they are scored on originals (optionally with swap-averaged test-time prediction).
11. OOF coverage: every model records which rows have genuine OOF predictions. Never treat partial OOF as full OOF. Calibration, blending and any model comparison use only rows covered by every model involved, and the shared row count is recorded next to every such result.
12. Unexpected scores (suspiciously good or bad) are triggers to audit the pipeline, not proof of a bug or leakage. Log the split protocol, class distribution, baseline scores and coverage with every reported result.
13. Default pairings: sparse TF-IDF with linear models; engineered numeric features with LightGBM; sentence embeddings with LightGBM or a small MLP. Try other combinations only after measuring memory use and CV gain.

## Environment
Python 3.12, Windows/PowerShell, 16 GB RAM, CPU only locally.
Local packages: pandas, numpy, scipy, scikit-learn, lightgbm, matplotlib, seaborn, joblib, pyyaml, pytest, nbformat.
GPU phases run as Kaggle notebooks (I run them manually). Kaggle-only packages: torch, transformers, sentence-transformers, datasets, accelerate.
Notebooks save outputs to files; I copy them into outputs/kaggle/.

## Repo layout
data/raw, data/processed | src/ (data.py, folds.py, metrics.py, features.py, models/, blend.py, inference.py, analysis.py)
notebooks/kaggle/ (training and inference notebooks) | outputs/oof, outputs/test, outputs/kaggle, outputs/artifacts (fitted models to upload as Kaggle datasets)
results/ (experiments.csv, metrics json, tables) | figures/ | tests/ | README.md | requirements.txt
Keep inference logic in src/inference.py so the same code runs locally and in the Kaggle scoring notebook.

## Data and CV protocol
- Parse text columns into clean strings (multi-turn fields may be list-like). Handle nulls and empties.
- Label index order everywhere: [A, B, tie].
- Folds: StratifiedGroupKFold, 5 folds, groups = hash of normalized prompt. Generate ONCE from the unaugmented training data and save to data/processed/folds.csv with columns: row id, prompt_hash, fold. Reused by every model.
- Grouping by prompt tests generalization to unseen prompts; this is a deliberate choice and must be stated in every results summary.
- Save OOF predictions as outputs/oof/<model>.npy (n x 3, with a companion file listing covered row ids) and test predictions as outputs/test/<model>.npy.
- Log every run to results/experiments.csv: model, folds used, rows covered, CV log loss mean and std, accuracy.
- Early stopping for boosted models: inside each outer training partition, hold out an inner validation split, choose the iteration count there, refit on the full outer training partition, then score the untouched outer validation fold once.

## Phases

P0 Setup and audit
 Do: venv, requirements.txt, layout, data audit (schema, rows, label balance, nulls, duplicate prompts, length stats, multi-turn share) -> results/data_audit.md; folds.csv; metrics.py with unit tests.
 Gate: pytest passes; test confirms no prompt hash appears in two folds; uniform predictions give ln(3) and match sklearn log_loss; label mapping and sample_submission columns documented from the real files.

P1 Baselines
 Do: uniform, class prior, length-difference logistic regression.
 Gate: all logged in experiments.csv with 5-fold CV.

P2 Features + classical models + first scored entry
 Do: engineered numeric features (length and word diffs, line and list counts, markdown, code blocks, refusal phrases, lexical overlap with prompt). Models: Logistic Regression on TF-IDF (per response, fit inside folds) plus numeric features; LightGBM on numeric features only; nested early stopping per the protocol. Feature-group ablation and importance plot. Save all fitted artifacts needed for inference. Build the Kaggle inference notebook for the classical blend (loads artifacts from /kaggle/input, no internet, any row count). Validate its output format locally with a sample.
 Gate: 5-fold OOF saved; ablation table; local submission.csv format-validated (row count, ids, columns, rows sum to 1, no NaN); inference notebook ready for me to commit and submit as the first scored entry.

P3 Embeddings
 Do: Kaggle notebook embeds prompt, A, B with sentence-transformers all-MiniLM-L6-v2 and saves .npy. First check and record the model's max sequence length and the truncation rule used; long responses must not be silently cut without documentation (use head+tail or chunk-and-average, whichever is documented and tested). Locally train LightGBM and a small MLP on [emb_A - emb_B, |emb_A - emb_B|, cosine(prompt, A), cosine(prompt, B)] plus P2 numeric features.
 Gate: 5-fold OOF for both models; truncation policy documented.

P4 DeBERTa fine-tune (Kaggle)
 Do: notebook for microsoft/deberta-v3-small first. Try deberta-v3-base only if small works and GPU quota allows. Input: prompt, response A, response B with ONE aggregate token budget that includes separator and special tokens (suggested: prompt <=96, each response <=192, head+tail truncation; assert total <=512). 3-class head. fp16, effective batch 16, 2 epochs, encoder LR 2e-5 and head LR 1e-4, 10% warm-up with linear decay. Train on fold 0 (fold 1 only if quota allows) with swap augmentation on training rows only; swap-averaged test-time prediction; checkpoint each epoch and support resume. Save test predictions for every trained checkpoint and package the final checkpoint for upload as a Kaggle dataset.
 Gate: OOF for trained fold(s) only, clearly labelled as partial; classical models reported on the same rows for a fair comparison.
 NOT in scope: LoRA on large LLMs, unless I explicitly approve.

P5 Calibrate, blend, final scored notebook
 Do: use only rows where all models have OOF (record the count); temperature scaling and blend weights fitted with cross-fitting so no row is scored by parameters fitted on itself; probability clipping sweep. Extend the inference notebook to run the final pipeline end to end (features, models, calibration, blend, swap-averaging) within the 9-hour limit with internet off. Test it on a large sample (>=25k rows, drawn from training data for timing and memory only).
 Gate: blend CV score with std and shared row count; inference notebook runs with internet off and writes a valid submission.csv; estimated runtime recorded.

P6 Analysis and ablations
 Do: length bias, position bias (A vs B win rate, swap consistency), error analysis by prompt length and multi-turn, reliability diagrams before and after calibration, model comparison chart, final results tables.
 Gate: all figures and tables generated from saved files.

P7 Packaging
 Do: README with exact reproduction steps (local and Kaggle), pinned requirements, results/final_summary.md generated from saved files, smoke test of the pipeline on a 500-row sample in a fresh venv.
 Gate: smoke test passes.
