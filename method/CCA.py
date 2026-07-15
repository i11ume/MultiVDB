"""Canonical-correlation baseline with the common mapper interface."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.cross_decomposition import CCA as _SklearnCCA


def _as_matrix(value, name: str) -> np.ndarray:
    matrix = np.asarray(value)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty-feature 2-D matrix")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return matrix


def _reference_rows(source: np.ndarray, target: np.ndarray, indices):
    if len(source) != len(target) or len(source) == 0:
        raise ValueError("source and target must have the same non-zero row count")
    if indices is None:
        return source, target
    rows = np.asarray(indices)
    if rows.dtype == np.bool_ or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError("reference_indices must contain integer row indices")
    rows = rows.reshape(-1).astype(np.int64, copy=False)
    if len(rows) == 0:
        raise ValueError("reference_indices must not be empty")
    if np.any(rows < 0) or np.any(rows >= len(source)):
        raise IndexError("reference_indices contain an out-of-range row")
    return source[rows], target[rows]


class CCAMapping:
    name = "CCA"

    def __init__(self, n_components: int = 50, scale: bool = True,
                 max_iter: int = 500, tol: float = 1e-6,
                 max_ref: Optional[int] = None,
                 random_state: Optional[int] = 42):
        if int(n_components) <= 0 or int(max_iter) <= 0:
            raise ValueError("n_components and max_iter must be positive")
        if float(tol) <= 0:
            raise ValueError("tol must be positive")
        if max_ref is not None and int(max_ref) <= 0:
            raise ValueError("max_ref must be positive or None")
        if random_state is not None and int(random_state) < 0:
            raise ValueError("random_state must be non-negative or None")
        self.n_components = int(n_components)
        self.scale = bool(scale)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.max_ref = None if max_ref is None else int(max_ref)
        self.random_state = None if random_state is None else int(random_state)
        self.cca_model = None
        self._source_dim = None
        self._target_dim = None
        self.input_dim = None
        self.output_dim = None

    def fit(self, source_ref: np.ndarray, target_ref: np.ndarray,
            reference_indices=None) -> "CCAMapping":
        source = _as_matrix(source_ref, "source")
        target = _as_matrix(target_ref, "target")
        source, target = _reference_rows(source, target, reference_indices)
        if len(source) < 2:
            raise ValueError("CCA requires at least two reference rows")
        if self.max_ref is not None and len(source) > self.max_ref:
            rng = np.random.default_rng(self.random_state)
            rows = np.sort(rng.choice(len(source), self.max_ref, replace=False))
            source, target = source[rows], target[rows]

        source = np.ascontiguousarray(source, dtype=np.float64)
        target = np.ascontiguousarray(target, dtype=np.float64)
        n_comp = min(
            self.n_components, source.shape[1], target.shape[1], len(source)
        )
        model = _SklearnCCA(
            n_components=n_comp, scale=self.scale,
            max_iter=self.max_iter, tol=self.tol,
        )
        model.fit(source, target)
        self.cca_model = model
        self._source_dim = int(source.shape[1])
        self._target_dim = int(target.shape[1])
        self.input_dim = self._source_dim
        self.output_dim = self._target_dim
        return self

    def transform(self, source_d1: np.ndarray, target_d1: np.ndarray = None) -> np.ndarray:
        if self.cca_model is None:
            raise RuntimeError("CCAMapping must be fitted before transform")
        source = _as_matrix(source_d1, "source")
        if source.shape[1] != self._source_dim:
            raise ValueError(
                f"source has {source.shape[1]} features; expected {self._source_dim}"
            )
        if len(source) == 0:
            return np.empty((0, self._target_dim), dtype=np.float32)
        mapped = np.asarray(
            self.cca_model.predict(np.asarray(source, dtype=np.float64)),
            dtype=np.float32,
        ).reshape(len(source), self._target_dim)
        if not np.isfinite(mapped).all():
            raise FloatingPointError("CCA produced NaN or infinity")
        return np.ascontiguousarray(mapped)


CCA = CCAMapping

__all__ = ["CCA", "CCAMapping"]
