"""
scripts/package_for_kaggle.py
=============================
Assembles outputs/kaggle_package/ containing:
1. Minimal required src modules (src/__init__.py, src/data.py, src/features.py, src/models/tabular.py, src/inference.py)
2. Version-neutral artifacts (JSON vocabularies, NumPy arrays, native LightGBM model.txt files)
3. Reference parity check arrays (reference_ids.npy, reference_probs.npy)
4. README.md with concise Kaggle upload and run instructions.
5. Builds outputs/kaggle_package.zip and asserts ZERO .joblib or .pkl files exist.
"""

from __future__ import annotations

import shutil
from pathlib import Path

PKG_DIR = Path("outputs/kaggle_package")
ARTIFACTS_DIR = Path("outputs/artifacts")
ZIP_BASE = Path("outputs/kaggle_package")


def package() -> Path:
    print(f"Creating Kaggle package at: {PKG_DIR} ...")
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    PKG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Copy src code
    src_dst = PKG_DIR / "src"
    src_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy("src/__init__.py", src_dst / "__init__.py")
    shutil.copy("src/data.py", src_dst / "data.py")
    shutil.copy("src/features.py", src_dst / "features.py")
    shutil.copy("src/metrics.py", src_dst / "metrics.py")
    shutil.copy("src/inference.py", src_dst / "inference.py")

    models_dst = src_dst / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy("src/models/__init__.py", models_dst / "__init__.py")
    shutil.copy("src/models/tabular.py", models_dst / "tabular.py")

    # 2. Copy artifacts
    art_dst = PKG_DIR / "artifacts"
    if ARTIFACTS_DIR.exists():
        shutil.copytree(ARTIFACTS_DIR, art_dst)
        print(f"  Copied artifacts from {ARTIFACTS_DIR}")
    else:
        raise FileNotFoundError(f"Missing artifacts directory: {ARTIFACTS_DIR}")

    # 3. Assert zero .joblib or .pkl files
    forbidden = list(PKG_DIR.rglob("*.joblib")) + list(PKG_DIR.rglob("*.pkl"))
    assert len(forbidden) == 0, f"Found forbidden pickle/joblib files in package: {forbidden}"
    print("  Assertion passed: zero .joblib or .pkl files in package.")

    # 4. Create short README with upload steps
    readme_content = """# Kaggle Dataset Package: Phase 2 Tabular Models

## Upload Instructions
1. Zip this entire directory or create a Kaggle Dataset directly:
   `kaggle datasets create -p outputs/kaggle_package -u`
2. Title the dataset: `phase2-tabular-artifacts`
3. Attach this dataset to your Kaggle inference notebook under `/kaggle/input/phase2-tabular-artifacts`.

## Contents
- `src/`: Self-contained Python source code for data parsing, feature extraction, and pure-NumPy inference.
- `artifacts/`: 5-fold pure-NumPy Logistic Regression parameters, JSON TF-IDF parameters, and native LightGBM boosters.
- `artifacts/reference_ids.npy` & `reference_probs.npy`: 300-row cross-environment parity verification arrays.
"""
    (PKG_DIR / "README.md").write_text(readme_content, encoding="utf-8")

    # 5. Build zip archive
    zip_path = Path(shutil.make_archive(str(ZIP_BASE), "zip", root_dir=str(PKG_DIR)))
    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Zip archive successfully created: {zip_path.resolve()} ({zip_size_mb:.2f} MB)")
    return zip_path


if __name__ == "__main__":
    package()
