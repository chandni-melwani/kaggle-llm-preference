"""
src/embeddings.py
=================
Sentence embedding utilities using sentence-transformers/all-MiniLM-L6-v2
via transformers.AutoModel (no sentence-transformers dependency).

Public API
----------
load_model(model_dir) -> (tokenizer, model)
    Load tokenizer and model from a local directory.

embed_texts(texts, tokenizer, model, batch_size=64, device='cpu') -> np.ndarray
    Embed a list of strings; returns float16 array of shape [N, 384].

count_truncated(texts, tokenizer) -> int
    Count how many texts exceed 254 content tokens (would be truncated).
"""

from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


# Max content tokens (excluding [CLS] and [SEP])
MAX_CONTENT_TOKENS = 254
HEAD_TOKENS = 127
TAIL_TOKENS = 127
EMB_DIM = 384


def load_model(model_dir: str) -> tuple:
    """Load tokenizer and model from a local cache directory.

    Parameters
    ----------
    model_dir : str
        Path to the directory containing model files (as saved by
        AutoTokenizer/AutoModel.from_pretrained with cache_dir).

    Returns
    -------
    (tokenizer, model) both on CPU in eval mode.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir=model_dir,
    )
    model = AutoModel.from_pretrained(
        "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir=model_dir,
    )
    model.eval()
    return tokenizer, model


def _truncate_tokens(token_ids: List[int]) -> List[int]:
    """Apply head+tail truncation: keep first 127 + last 127 content tokens.

    Parameters
    ----------
    token_ids : List[int]
        Content token IDs (no special tokens).

    Returns
    -------
    List[int] of at most MAX_CONTENT_TOKENS content tokens.
    """
    if len(token_ids) <= MAX_CONTENT_TOKENS:
        return token_ids
    return token_ids[:HEAD_TOKENS] + token_ids[-TAIL_TOKENS:]


def _mean_pool(model_output, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pool over non-padding token embeddings."""
    token_embeddings = model_output.last_hidden_state  # [B, L, D]
    mask_expanded = attention_mask.unsqueeze(-1).float()  # [B, L, 1]
    summed = (token_embeddings * mask_expanded).sum(dim=1)  # [B, D]
    counts = mask_expanded.sum(dim=1).clamp(min=1e-9)  # [B, 1]
    return summed / counts


def embed_texts(
    texts: List[str],
    tokenizer,
    model,
    batch_size: int = 64,
    device: str = "cpu",
) -> np.ndarray:
    """Embed a list of texts; returns float16 np.ndarray of shape [N, 384].

    Applies head+tail truncation (127+127 content tokens).
    Sorts by length for speed, then restores original order.

    Parameters
    ----------
    texts : List[str]
    tokenizer : HuggingFace tokenizer
    model : HuggingFace AutoModel in eval mode
    batch_size : int
    device : str

    Returns
    -------
    np.ndarray shape [N, 384], dtype float16
    """
    n = len(texts)
    if n == 0:
        return np.zeros((0, EMB_DIM), dtype=np.float16)

    # Sort by approximate length for speed
    lengths = [len(t) for t in texts]
    sort_idx = np.argsort(lengths)
    restore_idx = np.argsort(sort_idx)
    sorted_texts = [texts[i] for i in sort_idx]

    model = model.to(device)
    all_embeddings = np.zeros((n, EMB_DIM), dtype=np.float32)

    n_batches = math.ceil(n / batch_size)
    for batch_idx in range(n_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, n)
        batch_texts = sorted_texts[start:end]

        # Tokenize without truncation, then apply head+tail manually
        encoded = tokenizer(
            batch_texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )

        # Apply head+tail truncation to each sequence
        truncated_ids = [_truncate_tokens(ids) for ids in encoded["input_ids"]]

        # Pad to max length in this batch and add special tokens
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        max_len = max(len(ids) for ids in truncated_ids) + 2  # +2 for CLS, SEP

        input_ids_list = []
        attention_mask_list = []
        for ids in truncated_ids:
            seq = [cls_id] + ids + [sep_id]
            pad_len = max_len - len(seq)
            padded = seq + [tokenizer.pad_token_id] * pad_len
            mask = [1] * len(seq) + [0] * pad_len
            input_ids_list.append(padded)
            attention_mask_list.append(mask)

        input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long, device=device)
        attention_mask_tensor = torch.tensor(attention_mask_list, dtype=torch.long, device=device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids_tensor,
                attention_mask=attention_mask_tensor,
            )

        pooled = _mean_pool(outputs, attention_mask_tensor)  # [B, D]

        # L2 normalize
        norms = pooled.norm(dim=1, keepdim=True).clamp(min=1e-9)
        pooled = pooled / norms

        all_embeddings[start:end] = pooled.cpu().float().numpy()

    # Restore original order
    all_embeddings = all_embeddings[restore_idx]
    return all_embeddings.astype(np.float16)


def count_truncated(texts: List[str], tokenizer) -> int:
    """Count how many texts exceed MAX_CONTENT_TOKENS (254) content tokens.

    Parameters
    ----------
    texts : List[str]
    tokenizer : HuggingFace tokenizer

    Returns
    -------
    int : number of texts that would be truncated
    """
    count = 0
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > MAX_CONTENT_TOKENS:
            count += 1
    return count
