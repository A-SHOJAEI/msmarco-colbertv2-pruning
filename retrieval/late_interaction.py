"""ColBERT-style late-interaction retrieval with token pruning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
from tqdm import tqdm

from models.colbert import ColBERTModel
from retrieval.dense import DPRRetriever


@dataclass
class ColBERTRetriever:
    """Two-stage retriever: DPR candidate generation + ColBERT re-ranking.

    Stage 1: Use DPR dense retriever to get top-K candidates.
    Stage 2: Re-rank candidates using ColBERT MaxSim with optional token pruning.
    """

    model: ColBERTModel
    candidate_retriever: DPRRetriever
    passage_ids: List[str]
    doc_token_embeddings: torch.Tensor  # [N, doc_len, D]
    doc_token_mask: torch.Tensor        # [N, doc_len]
    max_doc_length: int
    max_query_length: int
    device: torch.device

    @classmethod
    def build(
        cls,
        model: ColBERTModel,
        candidate_retriever: DPRRetriever,
        passages: Dict[str, str],
        max_doc_length: int,
        max_query_length: int,
        device: torch.device,
        batch_size: int = 32,
    ) -> "ColBERTRetriever":
        model = model.to(device)
        model.eval()
        passage_ids = list(passages.keys())

        emb_chunks: List[torch.Tensor] = []
        mask_chunks: List[torch.Tensor] = []

        with torch.no_grad():
            for start in tqdm(
                range(0, len(passage_ids), batch_size),
                desc="Encoding passages (ColBERT)",
                leave=False,
            ):
                batch_ids = passage_ids[start : start + batch_size]
                texts = [passages[pid] for pid in batch_ids]
                doc_emb, doc_mask = model.encode_tokens(
                    texts=texts,
                    max_length=max_doc_length,
                    is_query=False,
                    device=device,
                )
                emb_chunks.append(doc_emb.cpu())
                mask_chunks.append(doc_mask.cpu())

        doc_token_embeddings = (
            torch.cat(emb_chunks, dim=0)
            if emb_chunks
            else torch.empty(0, max_doc_length, model.embed_dim)
        )
        doc_token_mask = (
            torch.cat(mask_chunks, dim=0)
            if mask_chunks
            else torch.empty(0, max_doc_length, dtype=torch.bool)
        )

        return cls(
            model=model,
            candidate_retriever=candidate_retriever,
            passage_ids=passage_ids,
            doc_token_embeddings=doc_token_embeddings,
            doc_token_mask=doc_token_mask,
            max_doc_length=max_doc_length,
            max_query_length=max_query_length,
            device=device,
        )

    def _score_candidates(
        self,
        query_text: str,
        candidate_indices: Sequence[int],
        prune_ratio: float,
    ) -> List[Tuple[int, float]]:
        if not candidate_indices:
            return []

        with torch.no_grad():
            q_emb, q_mask = self.model.encode_tokens(
                texts=[query_text],
                max_length=self.max_query_length,
                is_query=True,
                device=self.device,
            )

        q_emb = q_emb.cpu()
        q_mask = q_mask.cpu()

        idx_list = list(candidate_indices)
        doc_emb = self.doc_token_embeddings[idx_list]
        doc_mask = self.doc_token_mask[idx_list]

        scores = self.model.late_interaction_score(
            q_tokens=q_emb,
            q_mask=q_mask,
            d_tokens=doc_emb,
            d_mask=doc_mask,
            prune_ratio=prune_ratio,
        )

        values = scores.squeeze(0).tolist()
        if isinstance(values, float):
            values = [values]
        return sorted(
            zip(candidate_indices, values),
            key=lambda item: item[1],
            reverse=True,
        )

    def retrieve(
        self,
        query: str,
        top_k: int,
        candidate_k: int,
        prune_ratio: float,
    ) -> List[str]:
        """Retrieve passages using two-stage ColBERT pipeline.

        Args:
            query: Query text.
            top_k: Number of final results to return.
            candidate_k: Number of DPR candidates for re-ranking.
            prune_ratio: Fraction of doc tokens to keep (1.0 = no pruning).

        Returns:
            List of passage IDs ranked by ColBERT MaxSim score.
        """
        candidate_ids = self.candidate_retriever.retrieve(
            query=query,
            top_k=max(candidate_k, top_k),
        )
        id_to_idx = {pid: idx for idx, pid in enumerate(self.passage_ids)}
        candidate_indices = [id_to_idx[pid] for pid in candidate_ids if pid in id_to_idx]
        ranked = self._score_candidates(query, candidate_indices, prune_ratio=prune_ratio)
        return [self.passage_ids[idx] for idx, _ in ranked[:top_k]]
