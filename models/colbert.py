"""ColBERTv2-style late-interaction model with BERT encoder and token pruning."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class ColBERTModel(nn.Module):
    """Late-interaction retrieval model following the ColBERT architecture.

    Uses a shared BERT encoder with separate linear projections for queries
    and documents. Scoring is done via MaxSim: for each query token, take the
    maximum cosine similarity across all document tokens, then sum over query
    tokens.

    Token pruning keeps only the top-k document tokens by L2 norm of their
    projected embeddings, reducing the cost of late interaction at inference.
    """

    def __init__(
        self,
        encoder_name: str = "bert-base-uncased",
        embed_dim: int = 128,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size
        self.embed_dim = embed_dim

        self.query_proj = nn.Linear(hidden_size, embed_dim)
        self.doc_proj = nn.Linear(hidden_size, embed_dim)

    def encode_tokens(
        self,
        texts: List[str],
        max_length: int,
        is_query: bool,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode texts into per-token normalized embeddings.

        Returns:
            token_embeddings: [batch, seq_len, embed_dim] L2-normalized
            attention_mask:   [batch, seq_len] boolean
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

        proj = self.query_proj if is_query else self.doc_proj
        projected = proj(hidden)  # [B, L, D]
        normalized = F.normalize(projected, p=2, dim=-1)

        mask = encoding["attention_mask"].bool()
        return normalized, mask

    @staticmethod
    def prune_doc_tokens(
        d_tokens: torch.Tensor,
        d_mask: torch.Tensor,
        prune_ratio: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keep top-k document tokens by L2 norm of their embeddings.

        Args:
            d_tokens: [batch, seq_len, embed_dim]
            d_mask:   [batch, seq_len] boolean
            prune_ratio: fraction of tokens to keep (1.0 = no pruning)

        Returns:
            pruned_tokens: [batch, keep, embed_dim]
            pruned_mask:   [batch, keep] boolean
        """
        if prune_ratio >= 0.999:
            return d_tokens, d_mask

        _, seq_len, _ = d_tokens.shape
        keep = max(1, int(seq_len * prune_ratio))

        importance = torch.norm(d_tokens, dim=-1)  # [B, L]
        importance = importance.masked_fill(~d_mask, float("-inf"))
        _, indices = torch.topk(importance, k=keep, dim=1)

        gather_idx = indices.unsqueeze(-1).expand(-1, -1, d_tokens.size(-1))
        pruned_tokens = torch.gather(d_tokens, dim=1, index=gather_idx)
        pruned_mask = torch.gather(d_mask, dim=1, index=indices)
        return pruned_tokens, pruned_mask

    def late_interaction_score(
        self,
        q_tokens: torch.Tensor,
        q_mask: torch.Tensor,
        d_tokens: torch.Tensor,
        d_mask: torch.Tensor,
        prune_ratio: float = 1.0,
    ) -> torch.Tensor:
        """Compute pairwise ColBERT MaxSim scores.

        Args:
            q_tokens: [Q, q_len, D]
            q_mask:   [Q, q_len]
            d_tokens: [N, d_len, D]
            d_mask:   [N, d_len]
            prune_ratio: fraction of doc tokens to keep

        Returns:
            scores: [Q, N]
        """
        d_tokens, d_mask = self.prune_doc_tokens(d_tokens, d_mask, prune_ratio)

        # [Q, N, q_len, d_len]
        sim = torch.einsum("aqd,bkd->abqk", q_tokens, d_tokens)

        doc_mask = d_mask.unsqueeze(0).unsqueeze(2)  # [1, N, 1, d_len]
        sim = sim.masked_fill(~doc_mask, float("-inf"))

        max_sim, _ = sim.max(dim=-1)  # [Q, N, q_len]
        query_mask = q_mask.unsqueeze(1)  # [Q, 1, q_len]
        max_sim = max_sim.masked_fill(~query_mask, 0.0)
        return max_sim.sum(dim=-1)  # [Q, N]
