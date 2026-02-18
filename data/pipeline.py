"""MS MARCO data download and preparation pipeline.

Downloads official MS MARCO passage ranking files and standardizes them
into the format expected by the training and evaluation scripts.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List, Optional

import requests
from tqdm import tqdm

from common.config import parse_config_arg
from common.io import ensure_dir


MSMARCO_URLS = {
    "collectionandqueries": "https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz",
    "qrels_train": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.train.tsv",
    "qrels_dev": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv",
    "triples": "https://msmarco.z22.web.core.windows.net/msmarcoranking/qidpidtriples.train.full.2.tsv.gz",
}


def _download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    """Download a file with progress bar, skipping if already present."""
    if dest.exists():
        print(f"  [skip] {dest.name} already exists")
        return

    print(f"  [download] {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))

    with open(dest, "wb") as fh, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            fh.write(chunk)
            pbar.update(len(chunk))


def _extract_tar_gz(archive: Path, dest_dir: Path) -> None:
    """Extract a .tar.gz archive into dest_dir."""
    print(f"  [extract] {archive.name} -> {dest_dir}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=dest_dir)


def _decompress_gz(gz_path: Path, out_path: Path) -> None:
    """Decompress a .gz file."""
    if out_path.exists():
        print(f"  [skip] {out_path.name} already exists")
        return

    print(f"  [decompress] {gz_path.name} -> {out_path.name}")
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def download_msmarco(raw_dir: Path) -> None:
    """Download all MS MARCO passage ranking files to raw_dir."""
    ensure_dir(raw_dir)

    for name, url in MSMARCO_URLS.items():
        filename = url.split("/")[-1]
        _download_file(url, raw_dir / filename)


def prepare_msmarco(raw_dir: Path, std_dir: Path) -> None:
    """Standardize raw MS MARCO files into the expected TSV format.

    Expected output files in std_dir:
        passages.tsv      - pid<TAB>text
        queries.dev.tsv   - qid<TAB>text
        qrels.dev.tsv     - qid<TAB>0<TAB>pid<TAB>1
        triples.train.tsv - qid<TAB>pos_pid<TAB>neg_pid
    """
    ensure_dir(std_dir)

    # Extract collectionandqueries.tar.gz
    tar_path = raw_dir / "collectionandqueries.tar.gz"
    if tar_path.exists():
        _extract_tar_gz(tar_path, raw_dir)

    # Copy/symlink passages (collection.tsv -> passages.tsv)
    collection_src = raw_dir / "collection.tsv"
    passages_dst = std_dir / "passages.tsv"
    if collection_src.exists() and not passages_dst.exists():
        shutil.copy2(collection_src, passages_dst)
        print(f"  [copy] collection.tsv -> passages.tsv")

    # Copy queries
    queries_src = raw_dir / "queries.dev.tsv"
    queries_dst = std_dir / "queries.dev.tsv"
    if queries_src.exists() and not queries_dst.exists():
        shutil.copy2(queries_src, queries_dst)
        print(f"  [copy] queries.dev.tsv")

    # Copy qrels
    qrels_src = raw_dir / "qrels.dev.tsv"
    qrels_dst = std_dir / "qrels.dev.tsv"
    if qrels_src.exists() and not qrels_dst.exists():
        shutil.copy2(qrels_src, qrels_dst)
        print(f"  [copy] qrels.dev.tsv")

    # Decompress triples
    triples_gz = raw_dir / "qidpidtriples.train.full.2.tsv.gz"
    triples_dst = std_dir / "triples.train.tsv"
    if triples_gz.exists() and not triples_dst.exists():
        _decompress_gz(triples_gz, triples_dst)


def run(config: dict) -> None:
    """Run the data pipeline based on config."""
    mode = config["dataset"]["mode"]
    data_root = Path(config["paths"]["data_root"])

    if mode == "msmarco":
        version = config["dataset"]["msmarco"].get("version", "v1")
        raw_dir = data_root / "msmarco" / version / "raw"
        std_dir = data_root / "msmarco" / version / "standardized"

        print("Downloading MS MARCO passage ranking data...")
        download_msmarco(raw_dir)

        print("Preparing standardized dataset...")
        prepare_msmarco(raw_dir, std_dir)

        print(f"Dataset ready at: {std_dir}")
    else:
        raise ValueError(
            f"Unsupported dataset mode: {mode}. Use 'msmarco' for real data."
        )


def main() -> None:
    config = parse_config_arg("Download and prepare MS MARCO dataset")
    run(config)


if __name__ == "__main__":
    main()
