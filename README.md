# Kaggle LLM Classification Finetuning

Predict P(A preferred), P(B preferred), P(tie) for Chatbot Arena response pairs.
Metric: multi-class log loss. Uniform baseline = ln(3) ≈ 1.0986.

See PROJECT_BRIEF.md for full specification and phase plan.

## Repo layout
```
data/raw/            ← train.csv, test.csv, sample_submission.csv (placed manually)
data/processed/      ← folds.csv (generated once by scripts/make_folds.py)
src/                 ← Python package (data, folds, metrics, features, models, ...)
scripts/             ← one-off driver scripts
notebooks/kaggle/    ← Kaggle training and inference notebooks
outputs/oof/         ← OOF predictions (*.npy + companion id files)
outputs/test/        ← Test predictions (*.npy)
outputs/artifacts/   ← Fitted models for Kaggle dataset upload
results/             ← experiments.csv, data_audit.md, tables
figures/             ← plots
tests/               ← pytest suite
```

## Environment
Python 3.12, Windows/PowerShell, CPU-only locally.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -r requirements.txt
```

## Running tests
```powershell
.venv\Scripts\pytest
```

## Generating folds (run once after placing data)
```powershell
.venv\Scripts\python scripts/make_folds.py
```

## Running the data audit
```powershell
.venv\Scripts\python scripts/run_audit.py
```
