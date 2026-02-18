from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - import fallback path
    faiss = None


@dataclass
class DenseIndex:
    vectors: np.ndarray
    use_faiss: bool
    faiss_index: object | None = None

    @classmethod
    def build(cls, vectors: np.ndarray) -> "DenseIndex":
        contiguous = np.ascontiguousarray(vectors.astype("float32"))
        if faiss is not None:
            index = faiss.IndexFlatIP(contiguous.shape[1])
            index.add(contiguous)
            return cls(vectors=contiguous, use_faiss=True, faiss_index=index)
        return cls(vectors=contiguous, use_faiss=False, faiss_index=None)

    def search(self, queries: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(queries.astype("float32"))
        if self.use_faiss and self.faiss_index is not None:
            scores, indices = self.faiss_index.search(q, top_k)
            return scores, indices

        scores = q @ self.vectors.T
        idx = np.argsort(-scores, axis=1)[:, :top_k]
        ranked_scores = np.take_along_axis(scores, idx, axis=1)
        return ranked_scores, idx
