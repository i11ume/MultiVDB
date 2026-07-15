"""Map SciFact BEIR query/document identifiers to embedding row numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "scifact"
EXPECTED_CORPUS_ROWS = 5183
EXPECTED_TEST_QUERIES = 300


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"missing SciFact BEIR file: {path}")
    return path


def _read_query_ids() -> List[str]:
    query_ids = []
    with _require(DATASET_DIR / "queries.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            if line.strip():
                query_ids.append(str(json.loads(line)["_id"]))
    return query_ids


def _read_qrels() -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with _require(DATASET_DIR / "qrels" / "test.tsv").open(encoding="utf8") as handle:
        next(handle)
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 3:
                continue
            query_id, document_id, score = fields[:3]
            qrels.setdefault(query_id, {})[document_id] = int(score)
    return qrels


def _corpus_rows(needed_ids) -> Dict[str, int]:
    needed = set(str(value) for value in needed_ids)
    id_to_row: Dict[str, int] = {}
    with _require(DATASET_DIR / "corpus.jsonl").open(encoding="utf8") as handle:
        row = 0
        for line in handle:
            if not line.strip():
                continue
            document_id = str(json.loads(line)["_id"])
            if document_id in needed:
                id_to_row[document_id] = row
            row += 1
    if row != EXPECTED_CORPUS_ROWS:
        raise ValueError(
            f"SciFact corpus.jsonl has {row} rows; expected {EXPECTED_CORPUS_ROWS}"
        )
    return id_to_row


def build_eval_index() -> Tuple[Dict[int, List[int]], int]:
    """Return ``query embedding row -> all relevant corpus rows``.

    VectorBenchmark's SciFact query embeddings follow first-seen qrels order.
    The raw ``queries.jsonl`` file is still checked so a mismatched local copy
    fails loudly instead of silently shifting the evaluation rows.
    """
    query_ids = _read_query_ids()
    qrels = _read_qrels()
    qrel_order = list(qrels)
    if len(qrel_order) != EXPECTED_TEST_QUERIES:
        raise ValueError(
            f"SciFact test qrels contain {len(qrel_order)} queries; "
            f"expected {EXPECTED_TEST_QUERIES}"
        )
    if not set(qrel_order).issubset(query_ids):
        raise ValueError(
            "SciFact test qrels contain query IDs missing from queries.jsonl"
        )

    relevant_ids = {
        document_id
        for query_id in qrel_order
        for document_id, score in qrels[query_id].items()
        if score > 0
    }
    id_to_row = _corpus_rows(relevant_ids)
    missing = relevant_ids.difference(id_to_row)
    if missing:
        raise ValueError(f"{len(missing)} relevant SciFact documents are missing")

    query_to_relevant: Dict[int, List[int]] = {}
    for query_row, query_id in enumerate(qrel_order):
        rows = [
            id_to_row[document_id]
            for document_id, score in qrels[query_id].items()
            if score > 0
        ]
        if rows:
            query_to_relevant[query_row] = rows
    return query_to_relevant, len(qrel_order)


__all__ = ["build_eval_index"]
