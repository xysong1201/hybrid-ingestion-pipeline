from transformers import AutoTokenizer
from typing import List

from config import MODEL_ID, HF_CACHE_DIR

_tokenizer = None


def get_tokenizer():
    """
    Lazily load and cache the tokenizer.
    """
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            cache_dir=HF_CACHE_DIR
        )
    return _tokenizer


def tokenize_text(text: str, add_special_tokens: bool = False) -> List[int]:
    """
    Convert text into token IDs.

    Args:
        text: Input string
        add_special_tokens: Whether to include special tokens

    Returns:
        List of token IDs
    """
    if not text:
        return []

    tokenizer = get_tokenizer()
    return tokenizer.encode(text, add_special_tokens=add_special_tokens)


def decode_tokens(token_ids: List[int]) -> str:
    """
    Convert token IDs back to text.

    Args:
        token_ids: List of token IDs

    Returns:
        Decoded string
    """
    if not token_ids:
        return ""

    tokenizer = get_tokenizer()
    return tokenizer.decode(token_ids).strip()


def token_count(text: str) -> int:
    """
    Count number of tokens in a given text.

    Args:
        text: Input string

    Returns:
        Number of tokens
    """
    if not text:
        return 0

    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text))