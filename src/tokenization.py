"""
src/tokenization.py
===================
Tokenization and sequence formatting for DeBERTa models in Phase 4 and inference.

Sequence format:
    [CLS] prompt [SEP] response_a [SEP] response_b [SEP]

Token budgets:
    - Default (budget=512):
        prompt <= 96, response_a <= 192, response_b <= 192
        total tokens = prompt + resp_a + resp_b + 4 special tokens <= 484 <= 512
    - Fallback (budget=384):
        prompt <= 64, response_a <= 128, response_b <= 128
        total tokens = prompt + resp_a + resp_b + 4 special tokens <= 324 <= 384

Head+tail truncation is applied to content tokens before adding special tokens.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


DEFAULT_BUDGET = {
    "max_prompt_tokens": 96,
    "max_response_tokens": 192,
    "max_total_tokens": 512,
}

FALLBACK_BUDGET = {
    "max_prompt_tokens": 64,
    "max_response_tokens": 128,
    "max_total_tokens": 384,
}


def truncate_head_tail(token_ids: List[int], max_tokens: int) -> List[int]:
    """Truncate token IDs using head + tail strategy.

    If len(token_ids) > max_tokens:
        keep first max_tokens // 2 tokens and last (max_tokens - max_tokens // 2) tokens.
    """
    if len(token_ids) <= max_tokens:
        return token_ids
    head_len = max_tokens // 2
    tail_len = max_tokens - head_len
    return token_ids[:head_len] + token_ids[-tail_len:]


def encode_pair(
    prompt_text: str,
    resp_a_text: str,
    resp_b_text: str,
    tokenizer: Any,
    budget: Dict[str, int] = DEFAULT_BUDGET,
) -> Dict[str, List[int]]:
    """Encode a (prompt, response_a, response_b) triplet into DeBERTa input sequence.

    Format:
        [CLS] prompt [SEP] response_a [SEP] response_b [SEP]

    Parameters
    ----------
    prompt_text : str
    resp_a_text : str
    resp_b_text : str
    tokenizer : PreTrainedTokenizer
    budget : dict
        Contains 'max_prompt_tokens', 'max_response_tokens', 'max_total_tokens'.

    Returns
    -------
    dict with keys 'input_ids', 'attention_mask'
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    # Encode content without special tokens
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    a_ids = tokenizer.encode(resp_a_text, add_special_tokens=False)
    b_ids = tokenizer.encode(resp_b_text, add_special_tokens=False)

    # Truncate content tokens
    p_ids = truncate_head_tail(p_ids, budget["max_prompt_tokens"])
    a_ids = truncate_head_tail(a_ids, budget["max_response_tokens"])
    b_ids = truncate_head_tail(b_ids, budget["max_response_tokens"])

    input_ids = [cls_id] + p_ids + [sep_id] + a_ids + [sep_id] + b_ids + [sep_id]
    attention_mask = [1] * len(input_ids)

    # Assert budget guarantee
    assert len(input_ids) <= budget["max_total_tokens"], (
        f"Sequence length {len(input_ids)} exceeds budget {budget['max_total_tokens']}!"
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


def batch_encode_triplets(
    prompts: List[str],
    responses_a: List[str],
    responses_b: List[str],
    tokenizer: Any,
    budget: Dict[str, int] = DEFAULT_BUDGET,
) -> List[Dict[str, List[int]]]:
    """Encode a batch of triplets."""
    assert len(prompts) == len(responses_a) == len(responses_b)
    encoded = []
    for p, a, b in zip(prompts, responses_a, responses_b):
        encoded.append(encode_pair(p, a, b, tokenizer, budget=budget))
    return encoded

