# Kaggle Dataset Package: Phase 2 Tabular Models

## Upload Instructions
1. Zip this entire directory or create a Kaggle Dataset directly:
   `kaggle datasets create -p outputs/kaggle_package -u`
2. Title the dataset: `phase2-tabular-artifacts`
3. Attach this dataset to your Kaggle inference notebook under `/kaggle/input/phase2-tabular-artifacts`.

## Contents
- `src/`: Self-contained Python source code for data parsing, feature extraction, and pure-NumPy inference.
- `artifacts/`: 5-fold pure-NumPy Logistic Regression parameters, JSON TF-IDF parameters, and native LightGBM boosters.
- `artifacts/reference_ids.npy` & `reference_probs.npy`: 300-row cross-environment parity verification arrays.
