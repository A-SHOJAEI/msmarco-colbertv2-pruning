from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from rank_bm25 import BM25Okapi

from retrieval.text import tokenize


@dataclass
class BM25Retriever:
    passage_ids: List[str]
    bm25: BM25Okapi

    @classmethod
    def build(cls, passages: Dict[str, str], k1: float = 1.2, b: float = 0.75) -> "BM25Retriever":
        passage_ids = list(passages.keys())
        tokenized_corpus = [tokenize(passages[pid]) for pid in passage_ids]
        bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)
        return cls(passage_ids=passage_ids, bm25=bm25)

    def retrieve(self, query: str, top_k: int) -> List[str]:
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.passage_ids[i] for i in ranked[:top_k]]

    def batch_retrieve(self, queries: Sequence[str], top_k: int) -> List[List[str]]:
        return [self.retrieve(q, top_k=top_k) for q in queries]
