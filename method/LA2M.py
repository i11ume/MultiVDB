"""LA2M: local PCA-Procrustes mappings fitted around anchor neighbours."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from .procrustes import (
    apply_procrustes,
    batched_procrustes_torch,
    pad_to_dim,
    procrustes_mapping_torch,
)


def _as_matrix(value, name: str) -> np.ndarray:
    matrix = np.asarray(value)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D matrix")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return matrix


def _training_rows(reference_indices, n_rows: int) -> np.ndarray:
    if reference_indices is None:
        return np.arange(n_rows, dtype=np.int64)
    rows = np.asarray(reference_indices)
    if rows.ndim != 1:
        rows = rows.ravel()
    if not np.issubdtype(rows.dtype, np.integer):
        if not np.all(np.equal(rows, np.floor(rows))):
            raise ValueError("reference_indices must contain integer row indices")
    rows = rows.astype(np.int64, copy=False)
    if len(rows) == 0:
        raise ValueError("at least one reference row is required")
    if np.any(rows < 0) or np.any(rows >= n_rows):
        raise IndexError("reference_indices contain an out-of-range row")
    return rows


class LA2M:
    """Official LA2M pipeline with a RidgeMap-compatible public contract."""

    name = "LA2M"

    def __init__(
        self,
        pca_dim: int = 14,
        d_prime: int = 10,
        min_cluster_size: int = 5,
        with_rotation: bool = True,
        with_scaling: bool = True,
        assign_chunk: int = 4096,
        random_state: Optional[int] = 42,
    ):
        if pca_dim <= 0 or d_prime <= 0 or min_cluster_size <= 0:
            raise ValueError("pca_dim, d_prime, and min_cluster_size must be positive")
        if assign_chunk <= 0:
            raise ValueError("assign_chunk must be positive")
        if random_state is not None and int(random_state) < 0:
            raise ValueError("random_state must be non-negative or None")
        self.pca_dim = int(pca_dim)
        self.d_prime = int(d_prime)
        self.min_cluster_size = int(min_cluster_size)
        self.with_rotation = bool(with_rotation)
        self.with_scaling = bool(with_scaling)
        self.assign_chunk = int(assign_chunk)
        self.random_state = None if random_state is None else int(random_state)

        self.src_pca: Optional[PCA] = None
        self.target_pca: Optional[PCA] = None
        self.centers: Optional[np.ndarray] = None
        self.local_mappings: Dict[int, dict] = {}
        self.global_fallback: Optional[dict] = None
        self.input_dim: Optional[int] = None
        self.output_dim: Optional[int] = None
        self._common_dim: Optional[int] = None

    def fit(
        self,
        source_ref: np.ndarray,
        target_ref: np.ndarray,
        reference_indices=None,
        *,
        source_corpus: Optional[np.ndarray] = None,
        target_corpus: Optional[np.ndarray] = None,
    ) -> "LA2M":
        """Fit corpus PCA and anchor-supervised local mappings."""
        source = _as_matrix(source_ref, "source_ref")
        target = _as_matrix(target_ref, "target_ref")
        if len(source) != len(target) or len(source) == 0:
            raise ValueError(
                "source_ref and target_ref must contain the same number of paired rows"
            )

        self.input_dim = int(source.shape[1])
        self.output_dim = int(target.shape[1])
        rows = _training_rows(reference_indices, len(source))
        source_anchors = source[rows]
        target_anchors = target[rows]

        source_pca_data = (
            source
            if source_corpus is None
            else _as_matrix(source_corpus, "source_corpus")
        )
        target_pca_data = (
            target
            if target_corpus is None
            else _as_matrix(target_corpus, "target_corpus")
        )
        if source_pca_data.shape[1] != self.input_dim:
            raise ValueError(
                f"source_corpus has {source_pca_data.shape[1]} columns; "
                f"expected {self.input_dim}"
            )
        if target_pca_data.shape[1] != self.output_dim:
            raise ValueError(
                f"target_corpus has {target_pca_data.shape[1]} columns; "
                f"expected {self.output_dim}"
            )

        self._common_dim = max(self.input_dim, self.output_dim)
        source_pca_data = pad_to_dim(source_pca_data, self._common_dim)
        target_pca_data = pad_to_dim(target_pca_data, self._common_dim)
        source_anchors = pad_to_dim(source_anchors, self._common_dim)
        target_anchors = pad_to_dim(target_anchors, self._common_dim)

        reduced_dim = min(
            self.pca_dim,
            len(source_pca_data),
            len(target_pca_data),
            self._common_dim,
        )
        self.src_pca = PCA(
            n_components=reduced_dim,
            random_state=self.random_state,
        ).fit(source_pca_data)
        self.target_pca = PCA(
            n_components=reduced_dim,
            random_state=self.random_state,
        ).fit(target_pca_data)
        reduced_source = np.ascontiguousarray(
            self.src_pca.transform(source_anchors),
            dtype=np.float32,
        )
        reduced_target = np.ascontiguousarray(
            self.target_pca.transform(target_anchors),
            dtype=np.float32,
        )

        neighbour_count = min(self.d_prime, len(reduced_source))
        distances = cdist(reduced_source, reduced_source, metric="sqeuclidean")
        order = np.argsort(distances, axis=1)[:, :neighbour_count]
        self.centers = np.ascontiguousarray(
            reduced_source[order].mean(axis=1),
            dtype=np.float32,
        )

        self.local_mappings = {}
        if neighbour_count >= self.min_cluster_size:
            mappings = batched_procrustes_torch(
                reduced_source[order],
                reduced_target[order],
                with_rotation=self.with_rotation,
                with_scaling=self.with_scaling,
            )
            self.local_mappings = {
                cluster_id: params
                for cluster_id, params in enumerate(mappings)
            }

        self.global_fallback = procrustes_mapping_torch(
            reduced_source,
            reduced_target,
            overlap_ids=np.arange(len(reduced_source), dtype=np.int64),
            with_rotation=self.with_rotation,
            with_scaling=self.with_scaling,
        )
        return self

    def _assign_clusters(self, reduced: np.ndarray) -> np.ndarray:
        assignments = np.empty(len(reduced), dtype=np.int64)
        for start in range(0, len(reduced), self.assign_chunk):
            chunk = reduced[start : start + self.assign_chunk]
            distances = cdist(chunk, self.centers, metric="sqeuclidean")
            assignments[start : start + len(chunk)] = np.argmin(distances, axis=1)
        return assignments

    def transform(
        self,
        source_d1: np.ndarray,
        target_d1: np.ndarray = None,
    ) -> np.ndarray:
        del target_d1
        if self.src_pca is None or self.target_pca is None:
            raise RuntimeError("LA2M must be fitted before transform")
        source = np.asarray(source_d1)
        if source.ndim != 2:
            raise ValueError("source must be a 2-D matrix")
        if source.shape[1] != self.input_dim:
            raise ValueError(f"source has {source.shape[1]} columns; expected {self.input_dim}")
        if len(source) == 0:
            return np.empty((0, self.output_dim), dtype=np.float32)

        aligned = pad_to_dim(source, self._common_dim)
        reduced = np.ascontiguousarray(self.src_pca.transform(aligned), dtype=np.float32)
        assignments = self._assign_clusters(reduced)
        transformed = np.empty_like(reduced, dtype=np.float64)
        for cluster_id in np.unique(assignments):
            mask = assignments == cluster_id
            params = self.local_mappings.get(int(cluster_id), self.global_fallback)
            transformed[mask] = apply_procrustes(
                reduced[mask],
                params,
                use_scaling=True,
            )

        restored = self.target_pca.inverse_transform(transformed)
        return np.ascontiguousarray(restored[:, : self.output_dim], dtype=np.float32)
