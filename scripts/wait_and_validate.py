"""
scripts/wait_and_validate.py
============================
Batch orchestration script:
1. Waits for detached Phase 3 training pipeline to complete.
2. Runs the full pytest test suite.
3. Formats and prints the exact final deliverables.
"""

import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

LOG_FILE = Path("logs/train_phase3.log")
EXP_FILE = Path("results/experiments.csv")

def main():
    print("Waiting for Phase 3 training pipeline to complete...", flush=True)
    t0 = time.time()
    
    while True:
        if LOG_FILE.exists():
            text = LOG_FILE.read_text(encoding="utf-8", errors="ignore")
            if "Pipeline finished successfully!" in text:
                print("Phase 3 pipeline completed successfully!", flush=True)
                break
            if "Traceback (most recent call last)" in text:
                # Check if it was an active crash at the end of the log
                lines = text.strip().split("\n")
                last_20 = "\n".join(lines[-20:])
                if "Traceback" in last_20 and not "=== Starting Phase 3 Training Pipeline ===" in last_20:
                    print("Error detected in pipeline log:\n", last_20, flush=True)
                    sys.exit(1)
        time.sleep(15)

    # Run full pytest suite
    print("\nRunning full test suite: pytest -rs -q ...", flush=True)
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-rs", "-q"],
        capture_output=True,
        text=True,
    )
    pytest_output = res.stdout.strip()
    pytest_summary_line = [l for l in pytest_output.split("\n") if "passed" in l][-1] if "passed" in pytest_output else pytest_output

    # Read experiments.csv
    exp_df = pd.read_csv(EXP_FILE)
    p3_rows = exp_df[exp_df["model_name"].isin(["lgbm_emb", "mlp_emb", "equal_weight_blend_p3_preview"])]

    # Parse fold times from log
    log_text = LOG_FILE.read_text(encoding="utf-8", errors="ignore")
    fold_time_lines = [l for l in log_text.split("\n") if "[lgbm_emb] Fold " in l and "finished in " in l]
    
    print("\n=== FINAL DELIVERABLES ===")
    print(f"PYTEST SUMMARY: {pytest_summary_line}")
    print("\nEXPERIMENTS.CSV ROWS:")
    print(p3_rows.to_string(index=False))
    print("\nLGBM EMB FOLD TIMES:")
    for l in fold_time_lines:
        print(l.strip())

if __name__ == "__main__":
    main()

