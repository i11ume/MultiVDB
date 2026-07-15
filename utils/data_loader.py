"""Load and validate the SciFact embeddings bundled with this repository."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "scifact"
CORPUS_ROWS = 5183
QUERY_ROWS = 300
MODEL_DIMS: Dict[str, int] = {
    "gemini": 768,
    "openai": 1536,
    "gte": 3584,
    "qwen": 4096,
}


def _load(model: str, filename: str, mmap: bool = True) -> np.ndarray:
    if model not in MODEL_DIMS:
        raise KeyError(f"unknown model {model!r}; choose from {sorted(MODEL_DIMS)}")
    path = DATASET_DIR / model / filename
    if not path.exists():
        raise FileNotFoundError(f"missing SciFact embedding file: {path}")

    array = np.load(path, mmap_mode="r" if mmap else None)
    expected_rows = CORPUS_ROWS if filename == "corpus.npy" else QUERY_ROWS
    expected_shape = (expected_rows, MODEL_DIMS[model])
    if array.shape != expected_shape:
        raise ValueError(f"{path} has shape {array.shape}; expected {expected_shape}")
    if array.dtype != np.float32:
        raise ValueError(f"{path} has dtype {array.dtype}; expected float32")
    return array


def load_corpus(model: str, mmap: bool = True) -> np.ndarray:
    """Return the aligned ``(5183, model_dim)`` SciFact corpus matrix."""
    return _load(model, "corpus.npy", mmap=mmap)


def load_queries(model: str, mmap: bool = True) -> np.ndarray:
    """Return the aligned ``(300, model_dim)`` SciFact query matrix."""
    return _load(model, "queries.npy", mmap=mmap)


def validate_data() -> Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """Validate all four model pairs and their provenance metadata."""
    status = {}
    for model in MODEL_DIMS:
        corpus = load_corpus(model)
        queries = load_queries(model)
        meta_path = DATASET_DIR / model / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"missing embedding metadata: {meta_path}")
        metadata = json.loads(meta_path.read_text(encoding="utf8"))
        if metadata.get("dataset") != "scifact" or metadata.get("model") != model:
            raise ValueError(f"unexpected provenance in {meta_path}")
        status[model] = (tuple(corpus.shape), tuple(queries.shape))
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    for model, (corpus_shape, query_shape) in validate_data().items():
        print(f"{model:7s} corpus={corpus_shape} queries={query_shape} dtype=float32")
    print(f"raw BEIR files: {DATASET_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
