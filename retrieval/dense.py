"""Dense retrieval using DPR bi-encoder embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from models.dpr import DPRBiEncoder
from retrieval.faiss_utils import DenseIndex


@dataclass
class DPRRetriever:
    """FAISS-backed dense passage retriever using DPR embeddings."""

    model: DPRBiEncoder
    passage_ids: List[str]
    index: DenseIndex
    passage_embeddings: np.ndarray
    max_length: int
    device: torch.device

    @classmethod
    def build(
        cls,
        model: DPRBiEncoder,
        passages: Dict[str, str],
        max_length: int,
        device: torch.device,
        batch_size: int = 64,
    ) -> "DPRRetriever":
        passage_ids = list(passages.keys())
        model = model.to(device)
        model.eval()

        all_embeddings: List[np.ndarray] = []
        with torch.no_grad():
            for start in tqdm(
                range(0, len(passage_ids), batch_size),
                desc="Encoding passages (DPR)",
                leave=False,
            ):
                batch_ids = passage_ids[start : start + batch_size]
                texts = [passages[pid] for pid in batch_ids]
                emb = model.encode_docs(texts, max_length=max_length, device=device)
                all_embeddings.append(emb.cpu().numpy())

        vectors = (
            np.vstack(all_embeddings)
            if all_embeddings
            else np.zeros((0, model.embed_dim), dtype="float32")
        )
        index = DenseIndex.build(vectors)
        return cls(
            model=model,
            passage_ids=passage_ids,
            index=index,
            passage_embeddings=vectors,
            max_length=max_length,
            device=device,
        )

    def retrieve(self, query: str, top_k: int) -> List[str]:
        self.model.eval()
        with torch.no_grad():
            query_emb = (
                self.model.encode_queries([query], self.max_length, self.device)
                .cpu()
                .numpy()
            )
        _, indices = self.index.search(query_emb, top_k=top_k)
        return [self.passage_ids[i] for i in indices[0].tolist() if 0 <= i < len(self.passage_ids)]
