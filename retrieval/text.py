"""Simple text tokenization for BM25 retrieval."""

from __future__ import annotations

import re
from typing import List

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Whitespace + regex tokenization for BM25.

    Lowercases and extracts alphanumeric tokens. This is intentionally
    simple -- BM25 serves as a lexical baseline and does not need
    sophisticated tokenization.
    """
    return [tok.lower() for tok in TOKEN_RE.findall(text)]
