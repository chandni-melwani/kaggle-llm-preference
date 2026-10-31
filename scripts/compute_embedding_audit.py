"""
scripts/compute_embedding_audit.py
==================================
Compute truncation counts and percentages for train texts under max 254 content tokens
(all-MiniLM-L6-v2, 256 total tokens with [CLS] and [SEP]).
Writes results/embedding_audit.md and prints summary.
"""

import sys
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, ".")
from src.data import load_raw, parse_text_column

MAX_CONTENT_TOKENS = 254

def main():
    tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", cache_dir="models/minilm")
    train_df = load_raw("train")
    n_rows = len(train_df)
    
    audit_data = {}
    for col in ["prompt", "response_a", "response_b"]:
        texts = parse_text_column(train_df[col]).tolist()
        # Fast batch tokenization in chunks
        trunc_count = 0
        batch_size = 5000
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encoded = tokenizer(batch, add_special_tokens=False, truncation=False, return_attention_mask=False)
            trunc_count += sum(1 for ids in encoded["input_ids"] if len(ids) > MAX_CONTENT_TOKENS)
        pct = (trunc_count / n_rows) * 100.0
        audit_data[col] = (trunc_count, n_rows, pct)

    md_content = f"""# Embedding Truncation Audit

- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Max sequence length**: 256 tokens total (254 content tokens + `[CLS]` + `[SEP]`)
- **Truncation strategy**: Head + Tail (keep first 127 + last 127 content tokens when length > 254)
- **Dataset**: `train.csv` ({n_rows:,} rows)

| Column | Total Rows | Truncated Count | Truncation % | Strategy |
|---|---|---|---|---|
| `prompt` | {n_rows:,} | {audit_data['prompt'][0]:,} | {audit_data['prompt'][2]:.2f}% | Head 127 + Tail 127 |
| `response_a` | {n_rows:,} | {audit_data['response_a'][0]:,} | {audit_data['response_a'][2]:.2f}% | Head 127 + Tail 127 |
| `response_b` | {n_rows:,} | {audit_data['response_b'][0]:,} | {audit_data['response_b'][2]:.2f}% | Head 127 + Tail 127 |
"""
    Path("results/embedding_audit.md").write_text(md_content, encoding="utf-8")
    for col, (cnt, tot, pct) in audit_data.items():
        print(f"{col}: {cnt}/{tot} ({pct:.2f}%)")

if __name__ == "__main__":
    main()
