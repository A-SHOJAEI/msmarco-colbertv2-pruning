from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Set


def mrr_at_k(rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Set[str]], k: int) -> float:
    values: List[float] = []
    for qid, relevant in qrels.items():
        ranked = rankings.get(qid, [])[:k]
        rr = 0.0
        for idx, pid in enumerate(ranked, start=1):
            if pid in relevant:
                rr = 1.0 / idx
                break
        values.append(rr)
    return sum(values) / max(1, len(values))


def recall_at_k(rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Set[str]], k: int) -> float:
    recalls: List[float] = []
    for qid, relevant in qrels.items():
        if not relevant:
            continue
        ranked = rankings.get(qid, [])[:k]
        hit_count = sum(1 for pid in ranked if pid in relevant)
        recalls.append(hit_count / len(relevant))
    return sum(recalls) / max(1, len(recalls))


def ndcg_at_k(rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Set[str]], k: int) -> float:
    ndcgs: List[float] = []
    for qid, relevant in qrels.items():
        ranked = rankings.get(qid, [])[:k]
        dcg = 0.0
        for idx, pid in enumerate(ranked, start=1):
            rel = 1.0 if pid in relevant else 0.0
            if rel > 0:
                dcg += rel / math.log2(idx + 1)
        ideal_hits = min(k, len(relevant))
        idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
        ndcgs.append((dcg / idcg) if idcg > 0 else 0.0)
    return sum(ndcgs) / max(1, len(ndcgs))
