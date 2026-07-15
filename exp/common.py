"""Shared constants and small helpers for the two paper experiments."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


DATASET = "scifact"
MODELS = ("gemini", "openai", "gte", "qwen")
PAIRWISE_MODEL_PAIRS = (
    ("gemini", "openai"),
    ("gemini", "qwen"),
    ("gemini", "gte"),
    ("gte", "qwen"),
    ("openai", "qwen"),
    ("openai", "gemini"),
)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True),
        encoding="utf8",
    )
    temporary.replace(path)


def read_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf8"))


def _normalise_method_config(config: Dict) -> Dict:
    normalised = dict(config)
    legacy = normalised.pop("method", normalised.pop("mapping", None))
    if "methods" not in normalised and legacy is not None:
        normalised["methods"] = [legacy]
    aliases = {
        "h-moe": "hmoe",
        "nonlinear": "mlp",
        "ridgemap": "ridge_map",
    }
    if "methods" in normalised:
        normalised["methods"] = [
            aliases.get(str(value).strip().lower(), str(value).strip().lower())
            for value in normalised["methods"]
        ]
    return normalised


def prepare_run_config(path: Path, config: Dict, *, resume: bool) -> None:
    """Write a new config or reject a resume with incompatible arguments."""
    current = _normalise_method_config(config)
    current.pop("resume", None)
    if resume and path.exists():
        previous = _normalise_method_config(read_json(path, {}))
        previous.pop("resume", None)  # accepts configs from the pre-cleanup runner
        if previous != current:
            changed = sorted(
                key
                for key in set(previous) | set(current)
                if previous.get(key) != current.get(key)
            )
            raise ValueError(
                "--resume arguments differ from config.json: " + ", ".join(changed)
            )
        return
    write_json(path, current)


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return
    fieldnames = sorted({key for row in rows for key in row})
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def split_pairwise_anchors(
    n_docs: int,
    train_fraction: float,
    seed: int,
    test_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select held-out test anchors first, then training anchors (§C.2)."""
    if n_docs < 2:
        raise ValueError("at least two corpus rows are required")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one")

    n_test = min(int(test_size), max(1, n_docs // 5))
    n_train = min(max(1, int(round(train_fraction * n_docs))), n_docs - n_test)
    permutation = np.random.default_rng(seed).permutation(n_docs)
    test_rows = np.sort(permutation[:n_test])
    train_rows = np.sort(permutation[n_test:n_test + n_train])
    return train_rows, test_rows


def transform_in_chunks(
    mapper,
    source: np.ndarray,
    chunk_size: int = 8192,
) -> Tuple[np.ndarray, float]:
    """Transform a matrix in the paper's default batches and return elapsed time."""
    chunks = []
    started = time.perf_counter()
    for start in range(0, len(source), chunk_size):
        stop = min(start + chunk_size, len(source))
        chunks.append(mapper.transform(np.ascontiguousarray(source[start:stop])))
    elapsed = time.perf_counter() - started
    if not chunks:
        output_dim = getattr(mapper, "output_dim", None)
        if output_dim is None:
            raise RuntimeError("fitted mapper does not expose output_dim")
        return np.empty((0, output_dim), dtype=np.float32), elapsed
    return np.ascontiguousarray(np.vstack(chunks), dtype=np.float32), elapsed


def transform_rows_into(
    mapper,
    source: np.ndarray,
    rows: np.ndarray,
    destination: np.ndarray,
    chunk_size: int = 8192,
) -> float:
    """Transform selected rows directly into a preallocated destination matrix."""
    started = time.perf_counter()
    for start in range(0, len(rows), chunk_size):
        selected = rows[start:start + chunk_size]
        destination[selected] = mapper.transform(
            np.ascontiguousarray(source[selected])
        )
    return time.perf_counter() - started


def filter_qrels_to_rows(
    query_to_relevant: Dict[int, List[int]],
    n_docs: int,
    n_queries: int,
) -> Dict[int, List[int]]:
    """Discard only qrels that cannot address the loaded embedding matrices."""
    filtered: Dict[int, List[int]] = {}
    for query_row, document_rows in query_to_relevant.items():
        if not 0 <= int(query_row) < n_queries:
            continue
        kept = [int(row) for row in document_rows if 0 <= int(row) < n_docs]
        if kept:
            filtered[int(query_row)] = kept
    return filtered


def validate_retrieval_args(
    *,
    ks,
    chunk_size: int,
    search_backend: str,
    hnsw_m: int,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
    faiss_threads,
) -> None:
    if not ks or any(int(k) <= 0 for k in ks):
        raise ValueError("all retrieval cutoffs in --ks must be positive")
    if int(chunk_size) <= 0:
        raise ValueError("--chunk-size must be positive")
    if search_backend == "hnsw" and any(
        int(value) <= 0
        for value in (hnsw_m, hnsw_ef_construction, hnsw_ef_search)
    ):
        raise ValueError("all HNSW parameters must be positive")
    if faiss_threads is not None and int(faiss_threads) <= 0:
        raise ValueError("--faiss-threads must be positive")
