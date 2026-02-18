"""Generate a Markdown report from evaluation results."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import List

from common.config import parse_config_arg
from common.io import ensure_dir, read_json


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _build_table(results: List[dict]) -> str:
    header = (
        "| Run | Type | MRR@10 | Recall@100 | Recall@1000 | nDCG@10 |"
        " p95 latency (ms) | QPS | Index GB |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]

    for record in results:
        m = record["metrics"]
        lat = record["latency"]
        row = (
            f"| {record['name']} | {record['type']} "
            f"| {_fmt(m['MRR@10'])} | {_fmt(m['Recall@100'])} "
            f"| {_fmt(m['Recall@1000'])} | {_fmt(m['nDCG@10'])} "
            f"| {_fmt(lat['p95_latency_ms'])} | {_fmt(lat['qps_batch1'])} "
            f"| {_fmt(record['index_memory_footprint_gb'])} |"
        )
        rows.append(row)

    return "\n".join(rows)


def _write_environment_lock(artifact_dir: Path) -> str:
    output = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    )
    lock_path = artifact_dir / "environment.lock.txt"
    lock_path.write_text(output, encoding="utf-8")
    return str(lock_path)


def run(config: dict) -> None:
    artifact_dir = ensure_dir(Path(config["paths"]["artifact_root"]))
    results_path = artifact_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(
            f"Missing evaluation output: {results_path}. Run evaluation first."
        )

    payload = read_json(results_path)
    results = payload["results"]
    metadata = payload["metadata"]

    lock_path = _write_environment_lock(artifact_dir)

    lines = [
        "# ColBERTv2 Token Pruning -- MS MARCO Evaluation Report",
        "",
        f"- Generated: {metadata['generated_at_utc']}",
        f"- Config: `{metadata['config_path']}`",
        f"- Commit: `{metadata['git_commit']}`",
        f"- Dataset: `{metadata['dataset_dir']}`",
        f"- Queries evaluated: {metadata['num_queries']}",
        f"- Passages indexed: {metadata['num_passages']}",
        f"- Environment lockfile: `{lock_path}`",
        "",
        "## Results",
        "",
        _build_table(results),
        "",
        "## Notes",
        "",
        "- BM25 baseline uses `rank_bm25.BM25Okapi` (not Pyserini/Lucene).",
        "- DPR baseline is a BERT bi-encoder with mean pooling and in-batch negatives.",
        "- ColBERT uses BERT with separate query/doc projections and MaxSim scoring.",
        "- Token pruning keeps top-k document tokens by L2 norm of projected embeddings.",
        "- Latency is measured in-process on the evaluation host, not production serving.",
    ]

    report_path = artifact_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {report_path}")


def main() -> None:
    config = parse_config_arg("Generate markdown report from results.json")
    run(config)


if __name__ == "__main__":
    main()
