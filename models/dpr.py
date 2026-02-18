"""DPR-style dense bi-encoder baseline with BERT encoder."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class DPRBiEncoder(nn.Module):
    """Dense Passage Retrieval bi-encoder baseline.

    Uses a shared BERT encoder with separate linear projections for queries
    and documents. Mean-pooling over non-padding tokens produces a single
    vector per input. Training uses in-batch negatives with cross-entropy
    on the similarity matrix q @ p^T.
    """

    def __init__(
        self,
        encoder_name: str = "bert-base-uncased",
        embed_dim: int = 768,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size
        self.embed_dim = embed_dim

        self.query_proj = nn.Linear(hidden_size, embed_dim)
        self.doc_proj = nn.Linear(hidden_size, embed_dim)

    def _encode(
        self,
        texts: List[str],
        max_length: int,
        is_query: bool,
        device: torch.device,
    ) -> torch.Tensor:
        """Encode texts into single normalized vectors via mean-pooling.

        Returns:
            embeddings: [batch, embed_dim] L2-normalized
        """
        encoding = self.tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(device)

        outputs = self.encoder(
            input_ids=encoding["input_ids"],
            attention_mask=encoding["attention_mask"],
        )
        hidden = outputs.last_hidden_state  # [B, L, H]
        mask = encoding["attention_mask"].unsqueeze(-1).float()  # [B, L, 1]

        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        proj = self.query_proj if is_query else self.doc_proj
        projected = proj(pooled)
        return F.normalize(projected, p=2, dim=1)

    def encode_queries(
        self,
        texts: List[str],
        max_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        return self._encode(texts, max_length, is_query=True, device=device)

    def encode_docs(
        self,
        texts: List[str],
        max_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        return self._encode(texts, max_length, is_query=False, device=device)

    def forward(
        self,
        query_texts: List[str],
        doc_texts: List[str],
        max_length: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_emb = self.encode_queries(query_texts, max_length, device)
        d_emb = self.encode_docs(doc_texts, max_length, device)
        return q_emb, d_emb
