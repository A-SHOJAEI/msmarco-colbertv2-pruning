"""Evaluation pipeline for BM25, DPR, and ColBERT retrieval on MS MARCO."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence, Set

import numpy as np
import torch

from common.config import parse_config_arg
from common.io import ensure_dir, write_json
from common.runtime import runtime_metadata
from data.dataset import load_passages, load_qrels, load_queries
from eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from models.colbert import ColBERTModel
from models.dpr import DPRBiEncoder
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DPRRetriever
from retrieval.late_interaction import ColBERTRetriever
from training.reproducibility import configure_reproducibility

BM25_BASELINE_NAME = "BM25 lexical retrieval (rank_bm25)"
DPR_BASELINE_NAME = "DPR dense bi-encoder (BERT, in-batch negatives)"
COLBERT_MAIN_NAME = "ColBERT late-interaction with token pruning"
ABLATION_NAME = "ColBERT without token pruning (ablation)"


def _resolve_dataset_dir(config: dict) -> Path:
    data_root = Path(config["paths"]["data_root"])
    mode = config["dataset"]["mode"]
    if mode == "msmarco":
        version = config["dataset"]["msmarco"].get("version", "v1")
        return data_root / "msmarco" / version / "standardized"
    raise ValueError(f"Unsupported dataset mode: {mode}")


def _device_from_config(config: dict) -> torch.device:
    requested = str(config["training"].get("device", "cpu")).lower()
    if requested.startswith("cuda") and torch.cuda.is_available():
        return torch.device(requested)
    return torch.device("cpu")


def _measure_latency(
    query_ids: Sequence[str],
    queries: Mapping[str, str],
    retrieve_fn: Callable[[str], Sequence[str]],
) -> Dict[str, float]:
    per_query_ms: List[float] = []
    start = time.perf_counter()
    for qid in query_ids:
        t0 = time.perf_counter()
        _ = retrieve_fn(queries[qid])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_query_ms.append(elapsed_ms)
    total = time.perf_counter() - start

    p95 = float(np.percentile(per_query_ms, 95)) if per_query_ms else 0.0
    qps = len(query_ids) / max(total, 1e-9)
    return {"p95_latency_ms": p95, "qps_batch1": qps}


def _compute_metrics(
    rankings: Mapping[str, Sequence[str]], qrels: Mapping[str, Set[str]]
) -> Dict[str, float]:
    return {
        "MRR@10": mrr_at_k(rankings, qrels, k=10),
        "Recall@100": recall_at_k(rankings, qrels, k=100),
        "Recall@1000": recall_at_k(rankings, qrels, k=1000),
        "nDCG@10": ndcg_at_k(rankings, qrels, k=10),
    }


def _collect_rankings(
    query_ids: Sequence[str],
    queries: Mapping[str, str],
    retrieve_fn: Callable[[str], Sequence[str]],
) -> Dict[str, List[str]]:
    return {qid: list(retrieve_fn(queries[qid])) for qid in query_ids}


def _index_size_gb(bytes_value: int) -> float:
    return bytes_value / (1024**3)


def run(config: dict) -> None:
    configure_reproducibility(config["reproducibility"])

    dataset_dir = _resolve_dataset_dir(config)
    run_dir = Path(config["paths"]["run_root"]) / config["experiment"]["name"]
    artifact_dir = ensure_dir(Path(config["paths"]["artifact_root"]))

    print(f"Loading data from {dataset_dir}...")
    passages = load_passages(dataset_dir / "passages.tsv")
    queries = load_queries(dataset_dir / "queries.dev.tsv")
    qrels = load_qrels(dataset_dir / "qrels.dev.tsv")

    query_ids = sorted([qid for qid in queries.keys() if qid in qrels])
    print(f"Evaluating on {len(query_ids)} queries over {len(passages)} passages")

    device = _device_from_config(config)
    top_k = int(config["evaluation"].get("top_k", 1000))

    # --- Baseline 1: BM25 ---
    print("\nBuilding BM25 index...")
    bm25 = BM25Retriever.build(
        passages=passages,
        k1=float(config["evaluation"].get("bm25_k1", 1.2)),
        b=float(config["evaluation"].get("bm25_b", 0.75)),
    )
    print("Evaluating BM25...")
    bm25_rankings = _collect_rankings(
        query_ids, queries, lambda q: bm25.retrieve(q, top_k=top_k)
    )
    bm25_latency = _measure_latency(
        query_ids, queries, lambda q: bm25.retrieve(q, top_k=top_k)
    )
    bm25_record = {
        "name": BM25_BASELINE_NAME,
        "type": "baseline",
        "metrics": _compute_metrics(bm25_rankings, qrels),
        "latency": bm25_latency,
        "index_memory_footprint_gb": _index_size_gb(len(passages) * 64),
    }
    print(f"  BM25 MRR@10: {bm25_record['metrics']['MRR@10']:.4f}")

    # --- Baseline 2: DPR ---
    print("\nLoading DPR checkpoint...")
    dpr_ckpt = torch.load(run_dir / "dpr.pt", map_location="cpu", weights_only=True)
    dpr_model = DPRBiEncoder(
        encoder_name=dpr_ckpt.get("encoder_name", "bert-base-uncased"),
        embed_dim=int(dpr_ckpt["embed_dim"]),
    )
    dpr_model.load_state_dict(dpr_ckpt["state_dict"])
    dpr_model.eval()

    dpr_max_length = int(dpr_ckpt["max_length"])
    print("Building DPR index...")
    dpr_retriever = DPRRetriever.build(
        model=dpr_model,
        passages=passages,
        max_length=dpr_max_length,
        device=device,
    )
    print("Evaluating DPR...")
    dpr_rankings = _collect_rankings(
        query_ids, queries, lambda q: dpr_retriever.retrieve(q, top_k=top_k)
    )
    dpr_latency = _measure_latency(
        query_ids, queries, lambda q: dpr_retriever.retrieve(q, top_k=top_k)
    )
    dpr_record = {
        "name": DPR_BASELINE_NAME,
        "type": "baseline",
        "metrics": _compute_metrics(dpr_rankings, qrels),
        "latency": dpr_latency,
        "index_memory_footprint_gb": _index_size_gb(
            int(dpr_retriever.passage_embeddings.nbytes)
        ),
    }
    print(f"  DPR MRR@10: {dpr_record['metrics']['MRR@10']:.4f}")

    # --- Main: ColBERT with token pruning ---
    print("\nLoading ColBERT checkpoint...")
    colbert_ckpt = torch.load(
        run_dir / "colbert.pt", map_location="cpu", weights_only=True
    )
    colbert_model = ColBERTModel(
        encoder_name=colbert_ckpt.get("encoder_name", "bert-base-uncased"),
        embed_dim=int(colbert_ckpt["embed_dim"]),
    )
    colbert_model.load_state_dict(colbert_ckpt["state_dict"])
    colbert_model.eval()

    colbert_cfg = config["evaluation"]["colbert"]
    print("Building ColBERT index...")
    colbert_retriever = ColBERTRetriever.build(
        model=colbert_model,
        candidate_retriever=dpr_retriever,
        passages=passages,
        max_doc_length=int(colbert_ckpt["max_doc_length"]),
        max_query_length=int(colbert_ckpt["max_query_length"]),
        device=device,
    )

    candidate_k = int(colbert_cfg.get("candidate_k", 1000))
    prune_ratio = float(colbert_cfg.get("prune_ratio", 0.5))

    print(f"Evaluating ColBERT (prune_ratio={prune_ratio})...")
    colbert_rankings = _collect_rankings(
        query_ids,
        queries,
        lambda q: colbert_retriever.retrieve(
            query=q, top_k=top_k, candidate_k=candidate_k, prune_ratio=prune_ratio
        ),
    )
    colbert_latency = _measure_latency(
        query_ids,
        queries,
        lambda q: colbert_retriever.retrieve(
            query=q, top_k=top_k, candidate_k=candidate_k, prune_ratio=prune_ratio
        ),
    )
    colbert_record = {
        "name": COLBERT_MAIN_NAME,
        "type": "main",
        "metrics": _compute_metrics(colbert_rankings, qrels),
        "latency": colbert_latency,
        "index_memory_footprint_gb": _index_size_gb(
            int(
                colbert_retriever.doc_token_embeddings.numel() * 4
                + colbert_retriever.doc_token_mask.numel()
            )
        ),
    }
    print(f"  ColBERT MRR@10: {colbert_record['metrics']['MRR@10']:.4f}")

    # --- Ablation: ColBERT without pruning ---
    print("Evaluating ColBERT ablation (no pruning)...")
    ablation_rankings = _collect_rankings(
        query_ids,
        queries,
        lambda q: colbert_retriever.retrieve(
            query=q, top_k=top_k, candidate_k=candidate_k, prune_ratio=1.0
        ),
    )
    ablation_latency = _measure_latency(
        query_ids,
        queries,
        lambda q: colbert_retriever.retrieve(
            query=q, top_k=top_k, candidate_k=candidate_k, prune_ratio=1.0
        ),
    )
    ablation_record = {
        "name": ABLATION_NAME,
        "type": "ablation",
        "metrics": _compute_metrics(ablation_rankings, qrels),
        "latency": ablation_latency,
        "index_memory_footprint_gb": _index_size_gb(
            int(
                colbert_retriever.doc_token_embeddings.numel() * 4
                + colbert_retriever.doc_token_mask.numel()
            )
        ),
    }
    print(f"  ColBERT (no pruning) MRR@10: {ablation_record['metrics']['MRR@10']:.4f}")

    payload = {
        "metadata": {
            **runtime_metadata(config["_config_path"]),
            "experiment": config["experiment"]["name"],
            "dataset_dir": str(dataset_dir),
            "run_dir": str(run_dir),
            "num_queries": len(query_ids),
            "num_passages": len(passages),
        },
        "results": [bm25_record, dpr_record, colbert_record, ablation_record],
    }

    write_json(artifact_dir / "results.json", payload)
    print(f"\nResults written to {artifact_dir / 'results.json'}")


def main() -> None:
    config = parse_config_arg("Evaluate retrieval baselines and ablations")
    run(config)


if __name__ == "__main__":
    main()
