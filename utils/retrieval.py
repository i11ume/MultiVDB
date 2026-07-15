"""Paper-faithful retrieval metrics and RidgeMap merge error."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

try:
    import faiss
except ImportError:  # exact NumPy search remains available
    faiss = None


def set_faiss_num_threads(n_threads: Optional[int]) -> None:
    if n_threads is not None and int(n_threads) > 0 and faiss is not None:
        faiss.omp_set_num_threads(int(n_threads))


def get_faiss_num_threads() -> Optional[int]:
    return None if faiss is None else int(faiss.omp_get_max_threads())


def _normalise(matrix: np.ndarray) -> np.ndarray:
    output = np.array(matrix, dtype=np.float32, order="C", copy=True)
    norms = np.linalg.norm(output, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 1e-12
    output[nonzero] /= norms[nonzero]
    return output


def _make_searcher(
    queries: np.ndarray,
    corpus: np.ndarray,
    *,
    metric: str,
    search_backend: str,
    hnsw_m: int,
    hnsw_ef_construction: int,
    hnsw_ef_search: int,
):
    if metric not in {"cosine", "l2"}:
        raise ValueError(f"unsupported metric: {metric}")
    if search_backend not in {"exact", "hnsw"}:
        raise ValueError(f"unsupported search backend: {search_backend}")

    query_matrix = np.ascontiguousarray(queries, dtype=np.float32)
    corpus_matrix = np.ascontiguousarray(corpus, dtype=np.float32)
    if query_matrix.ndim != 2 or corpus_matrix.ndim != 2:
        raise ValueError("queries and corpus must be 2-D matrices")
    if query_matrix.shape[1] != corpus_matrix.shape[1]:
        raise ValueError("query and corpus dimensions do not match")
    if len(corpus_matrix) == 0:
        raise ValueError("the retrieval corpus is empty")

    if metric == "cosine":
        query_matrix = _normalise(query_matrix)
        corpus_matrix = _normalise(corpus_matrix)

    if search_backend == "hnsw":
        if faiss is None:
            raise RuntimeError("faiss-cpu is required for HNSW retrieval")
        faiss_metric = faiss.METRIC_INNER_PRODUCT if metric == "cosine" else faiss.METRIC_L2
        index = faiss.IndexHNSWFlat(corpus_matrix.shape[1], int(hnsw_m), faiss_metric)
        index.hnsw.efConstruction = int(hnsw_ef_construction)
        index.hnsw.efSearch = int(hnsw_ef_search)
        index.add(corpus_matrix)

        def search(k: int) -> np.ndarray:
            # Keep the paper's configured efSearch fixed even when document-ID
            # de-duplication requires requesting more than k entry candidates.
            index.hnsw.efSearch = int(hnsw_ef_search)
            return index.search(query_matrix, min(int(k), len(corpus_matrix)))[1]

        return search, len(corpus_matrix)

    if faiss is not None:
        index = (
            faiss.IndexFlatIP(corpus_matrix.shape[1])
            if metric == "cosine"
            else faiss.IndexFlatL2(corpus_matrix.shape[1])
        )
        index.add(corpus_matrix)

        def search(k: int) -> np.ndarray:
            return index.search(query_matrix, min(int(k), len(corpus_matrix)))[1]

        return search, len(corpus_matrix)

    def numpy_search(k: int) -> np.ndarray:
        k = min(int(k), len(corpus_matrix))
        output = np.empty((len(query_matrix), k), dtype=np.int64)
        for start in range(0, len(query_matrix), 32):
            query_batch = query_matrix[start:start + 32]
            if metric == "cosine":
                scores = query_batch @ corpus_matrix.T
                candidates = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
                candidate_scores = np.take_along_axis(scores, candidates, axis=1)
                order = np.argsort(-candidate_scores, axis=1)
            else:
                distances = (
                    (query_batch[:, None, :] - corpus_matrix[None, :, :]) ** 2
                ).sum(axis=2)
                candidates = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
                candidate_scores = np.take_along_axis(distances, candidates, axis=1)
                order = np.argsort(candidate_scores, axis=1)
            output[start:start + len(query_batch)] = np.take_along_axis(
                candidates, order, axis=1
            )
        return output

    return numpy_search, len(corpus_matrix)


def _unique_rankings(
    search,
    n_entries: int,
    entry_doc_rows: np.ndarray,
    query_rows,
    k: int,
) -> Dict[int, List[int]]:
    """Search until each judged query has its first ``k`` distinct documents."""
    required_documents = min(k, int(len(np.unique(entry_doc_rows))))
    candidate_k = min(n_entries, max(k, 2 * k))
    while True:
        entry_rankings = search(candidate_k)
        rankings: Dict[int, List[int]] = {}
        all_full = True
        for query_row in query_rows:
            seen = set()
            documents = []
            for entry_row in entry_rankings[query_row]:
                if int(entry_row) < 0:
                    continue
                document_row = int(entry_doc_rows[int(entry_row)])
                if document_row in seen:
                    continue
                seen.add(document_row)
                documents.append(document_row)
                if len(documents) == k:
                    break
            rankings[int(query_row)] = documents
            if len(documents) < required_documents:
                all_full = False
        if all_full:
            return rankings
        if candidate_k == n_entries:
            shortest = min(len(documents) for documents in rankings.values())
            raise RuntimeError(
                "search returned only "
                f"{shortest} distinct documents for a requested {required_documents}; "
                "increase --hnsw-ef-search or use --search-backend exact"
            )
        candidate_k = min(n_entries, candidate_k * 2)


def rank_metrics_at_ks(
    queries: np.ndarray,
    corpus: np.ndarray,
    query_to_relevant: Dict[int, List[int]],
    ks: List[int],
    *,
    metric: str = "cosine",
    entry_doc_rows: Optional[np.ndarray] = None,
    search_backend: str = "hnsw",
    hnsw_m: int = 64,
    hnsw_ef_construction: int = 200,
    hnsw_ef_search: int = 512,
) -> Dict[str, float]:
    """Compute R@k and binary nDCG@k after document-ID de-duplication."""
    ks = sorted({int(k) for k in ks})
    if not ks or ks[0] <= 0:
        raise ValueError("ks must contain positive integers")
    if any(not 0 <= int(row) < len(queries) for row in query_to_relevant):
        raise ValueError("qrels contain a query row outside the query matrix")

    if entry_doc_rows is None:
        entry_doc_rows = np.arange(len(corpus), dtype=np.int64)
    else:
        entry_doc_rows = np.asarray(entry_doc_rows, dtype=np.int64)
        if len(entry_doc_rows) != len(corpus):
            raise ValueError("entry_doc_rows must have one value per corpus entry")

    search, n_entries = _make_searcher(
        queries,
        corpus,
        metric=metric,
        search_backend=search_backend,
        hnsw_m=hnsw_m,
        hnsw_ef_construction=hnsw_ef_construction,
        hnsw_ef_search=hnsw_ef_search,
    )
    rankings = _unique_rankings(
        search,
        n_entries,
        entry_doc_rows,
        query_to_relevant,
        max(ks),
    )

    judged = len(query_to_relevant)
    output: Dict[str, float] = {}
    for k in ks:
        recall_hits = 0
        ndcg_total = 0.0
        for query_row, relevant_rows in query_to_relevant.items():
            relevant = set(int(row) for row in relevant_rows)
            ranked = rankings[int(query_row)][:k]
            gains = [1.0 if row in relevant else 0.0 for row in ranked]
            recall_hits += int(any(gains))
            dcg = sum(gain / np.log2(rank + 2) for rank, gain in enumerate(gains))
            ideal_hits = min(len(relevant), k)
            idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))
            ndcg_total += dcg / idcg if idcg else 0.0
        output[f"R@{k}"] = recall_hits / judged if judged else 0.0
        output[f"nDCG@{k}"] = ndcg_total / judged if judged else 0.0
    return output


def merge_error(predicted: np.ndarray, target: np.ndarray) -> float:
    """Mean L2 distance on held-out source-target pairs."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predicted.shape != target.shape:
        raise ValueError("predicted and target matrices must have the same shape")
    return float(np.mean(np.linalg.norm(predicted - target, axis=1)))


__all__ = [
    "get_faiss_num_threads",
    "merge_error",
    "rank_metrics_at_ks",
    "set_faiss_num_threads",
]
