"""
scripts/run_phase3_embeddings.py
================================
Run full CPU embeddings for prompt, response_a, response_b across train and test datasets.
- sentence-transformers/all-MiniLM-L6-v2 via transformers.AutoModel
- Head+tail truncation (max 254 content tokens: first 127 + last 127)
- Mean pooling + L2 normalization
- Saved as float16 numpy arrays
- Resumable from checkpoints per chunk of rows
- Length-sorted batching with original row order restored
- Logs progress every chunk / interval to ensure frequent updates
"""

import os
import sys
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data import load_raw, parse_text_column
from src.embeddings import load_model, embed_texts

EMB_DIR = Path("outputs/emb")
CHK_DIR = EMB_DIR / "checkpoints"
CHUNK_SIZE = 2500
TOTAL_TRAIN_ROWS = 57477
TOTAL_TEXTS = TOTAL_TRAIN_ROWS * 3

def log_msg(msg: str):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line, flush=True)

def process_column(col_name: str, texts: list, tokenizer, model, progress_tracker: dict):
    final_file = EMB_DIR / f"{col_name}.npy"
    if final_file.exists():
        arr = np.load(final_file)
        if arr.shape == (len(texts), 384):
            log_msg(f"Column '{col_name}' already completed ({arr.shape}). Skipping.")
            progress_tracker["done"] += len(texts)
            log_msg(f"Progress: done {progress_tracker['done']}/{TOTAL_TEXTS} ({progress_tracker['done']/TOTAL_TEXTS*100:.1f}%)")
            return arr
    
    n = len(texts)
    n_chunks = math.ceil(n / CHUNK_SIZE)
    chunk_files = []
    
    for c_idx in range(n_chunks):
        c_file = CHK_DIR / f"{col_name}_chunk_{c_idx:03d}.npy"
        chunk_files.append(c_file)
        start_idx = c_idx * CHUNK_SIZE
        end_idx = min((c_idx + 1) * CHUNK_SIZE, n)
        chunk_len = end_idx - start_idx
        
        if c_file.exists():
            c_arr = np.load(c_file)
            if len(c_arr) == chunk_len:
                progress_tracker["done"] += chunk_len
                continue
        
        t0 = time.time()
        chunk_texts = texts[start_idx:end_idx]
        emb = embed_texts(chunk_texts, tokenizer, model, batch_size=64, device="cpu")
        np.save(c_file, emb)
        elapsed = time.time() - t0
        
        progress_tracker["done"] += chunk_len
        log_msg(
            f"Col '{col_name}' chunk {c_idx+1}/{n_chunks} ({chunk_len} texts in {elapsed:.1f}s) | "
            f"done {progress_tracker['done']}/{TOTAL_TEXTS} ({progress_tracker['done']/TOTAL_TEXTS*100:.1f}%)"
        )
    
    # Assemble chunks
    all_chunks = [np.load(f) for f in chunk_files]
    full_arr = np.concatenate(all_chunks, axis=0)
    assert full_arr.shape == (n, 384)
    assert full_arr.dtype == np.float16
    np.save(final_file, full_arr)
    log_msg(f"Successfully assembled and saved {final_file} shape {full_arr.shape}")
    return full_arr

def main():
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    CHK_DIR.mkdir(parents=True, exist_ok=True)
    
    log_msg("Starting Phase 3 full CPU embedding job...")
    log_msg("Loading train and test raw data...")
    train_df = load_raw("train")
    test_df = load_raw("test")
    
    # Save ids.npy and test_ids.npy
    train_ids = train_df["id"].values
    test_ids = test_df["id"].values
    np.save(EMB_DIR / "ids.npy", train_ids)
    np.save(EMB_DIR / "test_ids.npy", test_ids)
    log_msg(f"Saved ids.npy ({len(train_ids)} rows) and test_ids.npy ({len(test_ids)} rows)")
    
    log_msg("Loading MiniLM tokenizer and model...")
    t_start_load = time.time()
    tokenizer, model = load_model("models/minilm")
    log_msg(f"Model loaded in {time.time() - t_start_load:.1f}s")
    
    progress = {"done": 0}
    
    # Embed train columns
    for col in ["prompt", "response_a", "response_b"]:
        log_msg(f"Parsing train column '{col}'...")
        texts = parse_text_column(train_df[col]).tolist()
        process_column(col, texts, tokenizer, model, progress)
        
    # Embed test columns
    for col in ["prompt", "response_a", "response_b"]:
        test_file = EMB_DIR / f"test_{col}.npy"
        if not test_file.exists():
            test_texts = parse_text_column(test_df[col]).tolist()
            test_emb = embed_texts(test_texts, tokenizer, model, batch_size=64, device="cpu")
            np.save(test_file, test_emb)
            log_msg(f"Saved test_{col}.npy shape {test_emb.shape}")
        else:
            log_msg(f"test_{col}.npy already exists. Skipping.")
            
    log_msg("All CPU embeddings successfully generated and saved to outputs/emb/!")

if __name__ == "__main__":
    main()
