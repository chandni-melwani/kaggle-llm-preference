"""
scripts/benchmark_inference.py
==============================
Benchmark 25,000-row offline inference for timing and peak memory.
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_raw
from src.inference import Phase2InferencePipeline


def benchmark_25k() -> tuple[float, float]:
    print("Loading train.csv for 25k benchmark sample...")
    train = load_raw("train")
    sample = train.sample(n=25000, random_state=42).copy()
    print(f"Sample ready ({len(sample):,} rows). Loading pipeline...")

    pipeline = Phase2InferencePipeline()

    tracemalloc.start()
    t0 = time.perf_counter()

    sub = pipeline.predict_submission(sample)

    elapsed_sec = time.perf_counter() - t0
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mb = peak_mem / (1024 * 1024)
    print(f"25k inference complete in {elapsed_sec:.2f} seconds. Peak memory: {peak_mb:.1f} MB.")
    return elapsed_sec, peak_mb


if __name__ == "__main__":
    benchmark_25k()
