"""
scripts/benchmark_embeddings.py
===============================
Benchmark embedding 500 texts sampled from short/medium/long tertiles of train data.
Report model load time, throughput (texts/sec), projected total time for ~172k texts, peak RAM.
"""

import os
import sys
import time
import tracemalloc
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data import load_raw, parse_text_column
from src.embeddings import load_model, embed_texts

def main():
    print("Loading data...")
    train_df = load_raw("train")
    # Parse texts
    responses = parse_text_column(train_df["response_a"])
    
    # Sort texts by length to split into short, medium, long tertiles
    lengths = np.array([len(t) for t in responses])
    sorted_indices = np.argsort(lengths)
    n = len(sorted_indices)
    
    t1 = sorted_indices[: n // 3]
    t2 = sorted_indices[n // 3 : 2 * n // 3]
    t3 = sorted_indices[2 * n // 3 :]
    
    rng = np.random.RandomState(42)
    s1 = rng.choice(t1, size=166, replace=False)
    s2 = rng.choice(t2, size=167, replace=False)
    s3 = rng.choice(t3, size=167, replace=False)
    sample_indices = np.concatenate([s1, s2, s3])
    rng.shuffle(sample_indices)
    
    sampled_texts = [responses[i] for i in sample_indices]
    assert len(sampled_texts) == 500
    
    tracemalloc.start()
    t0 = time.time()
    tokenizer, model = load_model("models/minilm")
    t_load = time.time() - t0
    
    t0 = time.time()
    embeddings = embed_texts(sampled_texts, tokenizer, model, batch_size=64, device="cpu")
    t_embed = time.time() - t0
    
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    throughput = len(sampled_texts) / t_embed
    total_texts = len(train_df) * 3  # prompt, response_a, response_b
    projected_seconds = total_texts / throughput
    projected_minutes = projected_seconds / 60.0
    
    print(f"Model load time: {t_load:.2f} s")
    print(f"Embedding 500 texts time: {t_embed:.2f} s")
    print(f"Throughput: {throughput:.2f} texts/s")
    print(f"Total texts to embed: {total_texts}")
    print(f"Projected total time: {projected_minutes:.2f} minutes ({projected_seconds:.1f} s)")
    print(f"Peak RAM: {peak_mem / (1024 * 1024):.2f} MB")
    
    if projected_minutes > 60.0:
        print("[WARNING] Projected time > 60 minutes! GPU notebook required.")
    else:
        print("[OK] Projected time <= 60 minutes.")

if __name__ == "__main__":
    main()

