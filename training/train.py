"""Training script for DPR baseline and ColBERT late-interaction model.

Both models use BERT encoders from HuggingFace transformers.
DPR is trained with in-batch negatives + cross-entropy.
ColBERT is trained with triplet margin loss on MaxSim scores.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from common.config import parse_config_arg
from common.io import ensure_dir, write_json
from common.runtime import runtime_metadata
from data.dataset import load_passages, load_queries, load_triples
from models.colbert import ColBERTModel
from models.dpr import DPRBiEncoder
from training.reproducibility import configure_reproducibility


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


def _batched(
    items: Sequence[Tuple[str, str, str]], batch_size: int
) -> List[Sequence[Tuple[str, str, str]]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def _train_dpr(
    model: DPRBiEncoder,
    triples: List[Tuple[str, str, str]],
    queries: Dict[str, str],
    passages: Dict[str, str],
    cfg: dict,
    device: torch.device,
) -> List[float]:
    """Train DPR with in-batch negatives and cross-entropy loss."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    max_length = int(cfg["max_length"])

    losses: List[float] = []
    for epoch in range(epochs):
        random.shuffle(triples)
        epoch_losses: List[float] = []
        for batch in tqdm(
            _batched(triples, batch_size),
            desc=f"DPR epoch {epoch + 1}/{epochs}",
            leave=False,
        ):
            q_texts: List[str] = []
            p_texts: List[str] = []
            for qid, pos_pid, _neg_pid in batch:
                if qid in queries and pos_pid in passages:
                    q_texts.append(queries[qid])
                    p_texts.append(passages[pos_pid])

            if len(q_texts) < 2:
                continue

            q_emb, p_emb = model(
                query_texts=q_texts,
                doc_texts=p_texts,
                max_length=max_length,
                device=device,
            )
            logits = q_emb @ p_emb.T
            labels = torch.arange(logits.size(0), device=device)
            loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        avg_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        losses.append(avg_loss)
        print(f"  DPR epoch {epoch + 1}: loss={avg_loss:.4f}")
    return losses


def _train_colbert(
    model: ColBERTModel,
    triples: List[Tuple[str, str, str]],
    queries: Dict[str, str],
    passages: Dict[str, str],
    cfg: dict,
    device: torch.device,
) -> List[float]:
    """Train ColBERT with triplet margin loss on MaxSim scores."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    margin = float(cfg.get("margin", 0.2))
    q_max_len = int(cfg["max_query_length"])
    d_max_len = int(cfg["max_doc_length"])

    losses: List[float] = []
    for epoch in range(epochs):
        random.shuffle(triples)
        epoch_losses: List[float] = []
        for batch in tqdm(
            _batched(triples, batch_size),
            desc=f"ColBERT epoch {epoch + 1}/{epochs}",
            leave=False,
        ):
            q_texts: List[str] = []
            p_texts: List[str] = []
            n_texts: List[str] = []
            for qid, pos_pid, neg_pid in batch:
                if qid in queries and pos_pid in passages and neg_pid in passages:
                    q_texts.append(queries[qid])
                    p_texts.append(passages[pos_pid])
                    n_texts.append(passages[neg_pid])

            if len(q_texts) < 1:
                continue

            q_emb, q_mask = model.encode_tokens(
                q_texts, max_length=q_max_len, is_query=True, device=device
            )
            p_emb, p_mask = model.encode_tokens(
                p_texts, max_length=d_max_len, is_query=False, device=device
            )
            n_emb, n_mask = model.encode_tokens(
                n_texts, max_length=d_max_len, is_query=False, device=device
            )

            pos_scores = model.late_interaction_score(
                q_tokens=q_emb,
                q_mask=q_mask,
                d_tokens=p_emb,
                d_mask=p_mask,
                prune_ratio=1.0,
            ).diagonal()
            neg_scores = model.late_interaction_score(
                q_tokens=q_emb,
                q_mask=q_mask,
                d_tokens=n_emb,
                d_mask=n_mask,
                prune_ratio=1.0,
            ).diagonal()

            loss = torch.relu(margin - pos_scores + neg_scores).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        avg_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        losses.append(avg_loss)
        print(f"  ColBERT epoch {epoch + 1}: loss={avg_loss:.4f}")
    return losses


def run(config: dict) -> None:
    configure_reproducibility(config["reproducibility"])
    dataset_dir = _resolve_dataset_dir(config)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {dataset_dir}\n"
            "Run `make data` or `python -m data.pipeline --config <config>` first."
        )

    print(f"Loading data from {dataset_dir}...")
    passages = load_passages(dataset_dir / "passages.tsv")
    queries = load_queries(dataset_dir / "queries.dev.tsv")

    max_triples = None
    if config["dataset"]["mode"] == "msmarco":
        max_triples = config["dataset"].get("msmarco", {}).get("max_train_triples")

    triples = load_triples(dataset_dir / "triples.train.tsv", max_rows=max_triples)

    if not passages or not queries or not triples:
        raise ValueError("Dataset is empty after loading passages/queries/triples.")

    print(f"Loaded {len(passages)} passages, {len(queries)} queries, {len(triples)} triples")

    run_root = ensure_dir(Path(config["paths"]["run_root"]) / config["experiment"]["name"])
    device = _device_from_config(config)
    print(f"Training on device: {device}")

    # --- DPR baseline ---
    dpr_cfg = config["training"]["dpr"]
    encoder_name = dpr_cfg.get("encoder_name", "bert-base-uncased")
    print(f"\nTraining DPR ({encoder_name})...")
    dpr_model = DPRBiEncoder(
        encoder_name=encoder_name,
        embed_dim=int(dpr_cfg["embed_dim"]),
    ).to(device)
    dpr_losses = _train_dpr(
        model=dpr_model,
        triples=triples,
        queries=queries,
        passages=passages,
        cfg=dpr_cfg,
        device=device,
    )

    dpr_ckpt = run_root / "dpr.pt"
    torch.save(
        {
            "state_dict": dpr_model.state_dict(),
            "encoder_name": encoder_name,
            "embed_dim": dpr_model.embed_dim,
            "max_length": int(dpr_cfg["max_length"]),
        },
        dpr_ckpt,
    )
    print(f"DPR checkpoint saved to {dpr_ckpt}")

    # --- ColBERT ---
    colbert_cfg = config["training"]["colbert"]
    colbert_encoder = colbert_cfg.get("encoder_name", "bert-base-uncased")
    print(f"\nTraining ColBERT ({colbert_encoder})...")
    colbert_model = ColBERTModel(
        encoder_name=colbert_encoder,
        embed_dim=int(colbert_cfg["embed_dim"]),
    ).to(device)
    colbert_losses = _train_colbert(
        model=colbert_model,
        triples=triples,
        queries=queries,
        passages=passages,
        cfg=colbert_cfg,
        device=device,
    )

    colbert_ckpt = run_root / "colbert.pt"
    torch.save(
        {
            "state_dict": colbert_model.state_dict(),
            "encoder_name": colbert_encoder,
            "embed_dim": colbert_model.embed_dim,
            "max_query_length": int(colbert_cfg["max_query_length"]),
            "max_doc_length": int(colbert_cfg["max_doc_length"]),
        },
        colbert_ckpt,
    )
    print(f"ColBERT checkpoint saved to {colbert_ckpt}")

    write_json(
        run_root / "training_metadata.json",
        {
            **runtime_metadata(config["_config_path"]),
            "device": str(device),
            "num_passages": len(passages),
            "num_queries": len(queries),
            "num_triples": len(triples),
            "dpr_loss": dpr_losses,
            "colbert_loss": colbert_losses,
            "checkpoints": {
                "dpr": str(dpr_ckpt),
                "colbert": str(colbert_ckpt),
            },
        },
    )
    print("\nTraining complete.")


def main() -> None:
    config = parse_config_arg("Train DPR baseline and ColBERT model")
    run(config)


if __name__ == "__main__":
    main()
