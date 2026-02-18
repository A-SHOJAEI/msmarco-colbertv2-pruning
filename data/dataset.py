"""Data loading utilities for MS MARCO passage ranking files."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def load_passages(path: Path) -> Dict[str, str]:
    """Load passages from a TSV file with columns: pid, passage_text.

    Returns:
        Dictionary mapping passage ID to passage text.
    """
    passages: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                passages[row[0]] = row[1]
    return passages


def load_queries(path: Path) -> Dict[str, str]:
    """Load queries from a TSV file with columns: qid, query_text.

    Returns:
        Dictionary mapping query ID to query text.
    """
    queries: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if len(row) >= 2:
                queries[row[0]] = row[1]
    return queries


def load_qrels(path: Path) -> Dict[str, Set[str]]:
    """Load relevance judgments from a TSV file.

    Expected columns: qid, 0, pid, relevance
    (standard TREC qrel format used by MS MARCO).

    Returns:
        Dictionary mapping query ID to set of relevant passage IDs.
    """
    qrels: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for row in reader:
            if len(row) >= 4:
                qid, _, pid, rel = row[0], row[1], row[2], row[3]
                if int(rel) > 0:
                    qrels.setdefault(qid, set()).add(pid)
            elif len(row) >= 3:
                # Some qrel files use: qid, pid, rel
                qid, pid, rel = row[0], row[1], row[2]
                if int(rel) > 0:
                    qrels.setdefault(qid, set()).add(pid)
    return qrels


def load_triples(
    path: Path,
    max_rows: Optional[int] = None,
) -> List[Tuple[str, str, str]]:
    """Load training triples from a TSV file.

    Expected columns: qid, positive_pid, negative_pid

    Args:
        path: Path to TSV file.
        max_rows: Maximum number of triples to load (None for all).

    Returns:
        List of (query_id, positive_passage_id, negative_passage_id) tuples.
    """
    triples: List[Tuple[str, str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            if len(row) >= 3:
                triples.append((row[0], row[1], row[2]))
    return triples
