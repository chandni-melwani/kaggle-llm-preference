# Embedding Truncation Audit

- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Max sequence length**: 256 tokens total (254 content tokens + `[CLS]` + `[SEP]`)
- **Truncation strategy**: Head + Tail (keep first 127 + last 127 content tokens when length > 254)
- **Dataset**: `train.csv` (57,477 rows)

| Column | Total Rows | Truncated Count | Truncation % | Strategy |
|---|---|---|---|---|
| `prompt` | 57,477 | 4,019 | 6.99% | Head 127 + Tail 127 |
| `response_a` | 57,477 | 27,016 | 47.00% | Head 127 + Tail 127 |
| `response_b` | 57,477 | 27,233 | 47.38% | Head 127 + Tail 127 |
