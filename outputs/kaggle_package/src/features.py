"""
src/features.py
===============
Handcrafted NLP and text statistics feature extraction for Chatbot Arena.
All response features are transformed into:
- Antisymmetric: g(f_a) - g(f_b)
- Symmetric abs diff: |g(f_a) - g(f_b)|
- Symmetric mean level: (g(f_a) + g(f_b)) / 2
where g(x) = log1p(x).

Prompt context features are symmetric: g(f_prompt).
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
import pandas as pd

from src.data import parse_text_column

# Precompiled regexes for speed
RE_LIST_ITEMS = re.compile(r"(?:^|\n)\s*(?:[*+-]|\d+\.)\s+", re.MULTILINE)
RE_HEADERS = re.compile(r"(?:^|\n)\s*#+\s+", re.MULTILINE)
RE_BOLD = re.compile(r"\*\*[^*]+\*\*")
RE_CODE_BLOCKS = re.compile(r"```")
RE_DIGITS = re.compile(r"\d")
RE_REFUSAL = re.compile(
    r"(?i)\b(?:i cannot|i can't|as an ai|as a language model|i am unable|i apologize|sorry, but|i am sorry)\b"
)
RE_WORDS = re.compile(r"\w+")

RESPONSE_COUNTER_NAMES = [
    "chars",
    "words",
    "lines",
    "list_items",
    "headers",
    "bold",
    "code_blocks",
    "question_marks",
    "exclamation_marks",
    "digits",
    "refusal_phrases",
    "prompt_overlap",
]

PROMPT_COUNTER_NAMES = ["prompt_chars", "prompt_words", "prompt_lines"]

# Feature groups for ablations
LENGTH_COUNTERS = ["chars", "words", "lines"]
STRUCTURE_COUNTERS = ["list_items", "headers", "bold", "code_blocks"]
LEXICAL_COUNTERS = [
    "question_marks",
    "exclamation_marks",
    "digits",
    "refusal_phrases",
    "prompt_overlap",
]


def extract_raw_counters(
    resp_series: pd.Series, prompt_series: pd.Series | None = None
) -> dict[str, np.ndarray]:
    """Compute 12 raw count vectors for a response column."""
    texts = resp_series.tolist()
    n = len(texts)

    chars = np.empty(n, dtype=np.float64)
    words = np.empty(n, dtype=np.float64)
    lines = np.empty(n, dtype=np.float64)
    list_items = np.empty(n, dtype=np.float64)
    headers = np.empty(n, dtype=np.float64)
    bold = np.empty(n, dtype=np.float64)
    code_blocks = np.empty(n, dtype=np.float64)
    qmarks = np.empty(n, dtype=np.float64)
    exclams = np.empty(n, dtype=np.float64)
    digits = np.empty(n, dtype=np.float64)
    refusals = np.empty(n, dtype=np.float64)
    overlap = np.zeros(n, dtype=np.float64)

    prompt_words_list = None
    if prompt_series is not None:
        prompt_words_list = [
            set(RE_WORDS.findall(p.lower())) for p in prompt_series
        ]

    for i, t in enumerate(texts):
        chars[i] = len(t)
        w_matches = RE_WORDS.findall(t.lower())
        words[i] = len(w_matches)
        lines[i] = t.count("\n") + (1 if len(t) > 0 else 0)
        list_items[i] = len(RE_LIST_ITEMS.findall(t))
        headers[i] = len(RE_HEADERS.findall(t))
        bold[i] = len(RE_BOLD.findall(t))
        code_blocks[i] = len(RE_CODE_BLOCKS.findall(t))
        qmarks[i] = t.count("?")
        exclams[i] = t.count("!")
        digits[i] = len(RE_DIGITS.findall(t))
        refusals[i] = len(RE_REFUSAL.findall(t))
        if prompt_words_list is not None:
            overlap[i] = len(set(w_matches) & prompt_words_list[i])

    return {
        "chars": chars,
        "words": words,
        "lines": lines,
        "list_items": list_items,
        "headers": headers,
        "bold": bold,
        "code_blocks": code_blocks,
        "question_marks": qmarks,
        "exclamation_marks": exclams,
        "digits": digits,
        "refusal_phrases": refusals,
        "prompt_overlap": overlap,
    }


def compute_features(
    df: pd.DataFrame,
    include_groups: Sequence[str] = ("length", "structure", "lexical", "prompt"),
) -> pd.DataFrame:
    """Compute all antisymmetric, symmetric, and prompt context features."""
    resp_a = parse_text_column(df["response_a"])
    resp_b = parse_text_column(df["response_b"])
    prompt = parse_text_column(df["prompt"]) if "prompt" in df.columns else pd.Series([""] * len(df))

    counters_a = extract_raw_counters(resp_a, prompt)
    counters_b = extract_raw_counters(resp_b, prompt)

    active_counters = []
    if "length" in include_groups:
        active_counters.extend(LENGTH_COUNTERS)
    if "structure" in include_groups:
        active_counters.extend(STRUCTURE_COUNTERS)
    if "lexical" in include_groups:
        active_counters.extend(LEXICAL_COUNTERS)

    feats = {}
    for c in active_counters:
        ga = np.log1p(counters_a[c])
        gb = np.log1p(counters_b[c])

        feats[f"{c}_asym_diff"] = ga - gb
        feats[f"{c}_sym_abs_diff"] = np.abs(ga - gb)
        feats[f"{c}_sym_mean"] = 0.5 * (ga + gb)

    if "prompt" in include_groups:
        prompt_texts = prompt.tolist()
        p_chars = np.array([len(t) for t in prompt_texts], dtype=np.float64)
        p_words = np.array([len(t.split()) for t in prompt_texts], dtype=np.float64)
        p_lines = np.array([t.count("\n") + (1 if len(t) > 0 else 0) for t in prompt_texts], dtype=np.float64)

        feats["prompt_chars"] = np.log1p(p_chars)
        feats["prompt_words"] = np.log1p(p_words)
        feats["prompt_lines"] = np.log1p(p_lines)

    return pd.DataFrame(feats, index=df.index)


def get_feature_names(
    include_groups: Sequence[str] = ("length", "structure", "lexical", "prompt"),
) -> list[str]:
    """Return ordered feature column names for the specified groups."""
    active_counters = []
    if "length" in include_groups:
        active_counters.extend(LENGTH_COUNTERS)
    if "structure" in include_groups:
        active_counters.extend(STRUCTURE_COUNTERS)
    if "lexical" in include_groups:
        active_counters.extend(LEXICAL_COUNTERS)

    names = []
    for c in active_counters:
        names.extend([f"{c}_asym_diff", f"{c}_sym_abs_diff", f"{c}_sym_mean"])
    if "prompt" in include_groups:
        names.extend(["prompt_chars", "prompt_words", "prompt_lines"])
    return names


def swap_numeric_features(X: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Apply exact A/B swap transformation to numeric feature array.

    Antisymmetric features (*_asym_diff) negate.
    Symmetric and prompt context features remain unchanged.
    """
    X_sw = X.copy()
    for col_idx, name in enumerate(feature_names):
        if name.endswith("_asym_diff"):
            X_sw[:, col_idx] = -X_sw[:, col_idx]
    return X_sw
