# ColBERTv2 with Token Pruning for Efficient MS MARCO Passage Retrieval

This repository implements a ColBERTv2-style late-interaction retrieval model with token pruning on the MS MARCO passage ranking benchmark. The goal is to study the quality-efficiency tradeoff of token-level pruning in late-interaction retrieval compared to BM25 and dense (DPR) baselines.

## Approach

**ColBERT late interaction** encodes queries and documents into per-token embeddings using a shared BERT encoder with separate linear projections. Relevance is scored via MaxSim: for each query token, the maximum cosine similarity against all document tokens is computed, then summed across query tokens.

**Token pruning** reduces inference cost by keeping only the top-k document tokens (ranked by L2 norm of their projected embeddings) before computing MaxSim. This trades a small amount of retrieval quality for significant latency reduction.

The retrieval pipeline is two-stage:
1. **Candidate generation** -- DPR dense retriever provides top-K candidates via FAISS inner-product search.
2. **Re-ranking** -- ColBERT MaxSim re-ranks candidates with optional token pruning.

## Models

| Component | Architecture | Details |
|-----------|-------------|---------|
| **BM25 baseline** | `rank_bm25.BM25Okapi` | Lexical retrieval over tokenized corpus |
| **DPR baseline** | BERT bi-encoder | Mean-pooled embeddings, in-batch negatives, cross-entropy loss |
| **ColBERT (main)** | BERT + linear projections | Token-level MaxSim with L2-norm-based token pruning |

All neural models use `bert-base-uncased` by default and are trained from scratch on MS MARCO training triples.

## Dataset

This project uses the [MS MARCO Passage Ranking](https://microsoft.github.io/msmarco/) dataset:
- ~8.8M passages
- ~500K training queries with relevance judgments
- ~6,980 dev queries for evaluation
- Training triples: query, positive passage, negative passage

The data pipeline downloads directly from the official Microsoft servers.

## Setup and Reproduction

### Requirements

- Python 3.10+
- CUDA-capable GPU (tested on RTX 4090)
- ~20 GB disk for MS MARCO data
- ~24 GB GPU memory for training

### Quick start

```bash
# Create venv and install dependencies
make setup

# Download and prepare MS MARCO data
make data CONFIG=configs/full.yaml

# Train DPR baseline and ColBERT model
make train CONFIG=configs/full.yaml

# Evaluate all methods and generate report
make eval CONFIG=configs/full.yaml
```

Or run everything end-to-end:
```bash
make all CONFIG=configs/full.yaml
```

### Development config

For faster iteration with fewer training triples:
```bash
make all CONFIG=configs/dev.yaml
```

### Output

After evaluation, results are written to:
- `artifacts/results.json` -- raw metrics and latency measurements
- `artifacts/report.md` -- formatted comparison table
- `artifacts/environment.lock.txt` -- pip freeze for reproducibility

Training checkpoints are saved under `runs/<experiment_name>/`.

## Configuration

See `configs/full.yaml` for all parameters. Key settings:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `training.colbert.embed_dim` | ColBERT projection dimension | 128 |
| `training.colbert.max_doc_length` | Maximum document token length | 180 |
| `evaluation.colbert.prune_ratio` | Fraction of doc tokens to keep | 0.5 |
| `evaluation.colbert.candidate_k` | DPR candidates for re-ranking | 1000 |

## Project Structure

```
models/
  colbert.py          # ColBERT model with BERT encoder and token pruning
  dpr.py              # DPR bi-encoder baseline
data/
  dataset.py          # TSV data loaders for MS MARCO format
  pipeline.py         # Data download and preparation
retrieval/
  bm25.py             # BM25 lexical retrieval
  dense.py            # FAISS-backed dense retrieval
  late_interaction.py # Two-stage ColBERT retrieval pipeline
  faiss_utils.py      # FAISS index wrapper with NumPy fallback
  text.py             # Simple tokenization for BM25
training/
  train.py            # Training loop for DPR and ColBERT
  reproducibility.py  # Seed and determinism configuration
eval/
  evaluate.py         # Evaluation pipeline
  metrics.py          # MRR, Recall, nDCG implementations
  report.py           # Markdown report generation
common/
  config.py           # YAML config loading
  io.py               # File I/O utilities
  runtime.py          # Runtime metadata (git hash, timestamps)
configs/
  full.yaml           # Full MS MARCO training config
  dev.yaml            # Smaller config for development
```

## Limitations

- This is a research prototype, not production-grade retrieval infrastructure.
- The ColBERT implementation is simplified (no residual compression, no centroid-based indexing).
- Token pruning uses L2 norm as a proxy for importance; learned importance scoring may perform better.
- Latency measurements are in-process and may not reflect production serving latency.
- No pre-trained checkpoints are provided; models must be trained from MS MARCO data.

## References

- Khattab & Zaharia. [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832). SIGIR 2020.
- Santhanam et al. [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://arxiv.org/abs/2112.01488). NAACL 2022.
- Karpukhin et al. [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906). EMNLP 2020.
- Nguyen et al. [MS MARCO: A Human Generated MAchine Reading COmprehension Dataset](https://arxiv.org/abs/1611.09268). 2016.
