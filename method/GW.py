"""Entropic Gromov-Wasserstein baseline with the common mapper interface."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.distance import cdist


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


def _entropic_gw(C1, C2, p, q, epsilon=0.5, max_iter=100, tol=1e-7):
    n, m = len(p), len(q)
    log_p = np.log(p + 1e-30)
    log_q = np.log(q + 1e-30)

    T = np.outer(p, q)
    C1_sq = C1 ** 2
    C2_sq = C2 ** 2

    for _ in range(max_iter):
        cost = (C1_sq @ T @ np.ones((m, 1))) * np.ones((1, m))
        cost += np.ones((n, 1)) * (np.ones((1, n)) @ T @ C2_sq.T)
        cost -= 2.0 * (C1 @ T @ C2.T)

        log_K = -cost / epsilon
        T_prev = T.copy()

        log_T = log_K + log_p[:, None]
        log_T -= np.logaddexp.reduce(log_T, axis=1, keepdims=True)
        log_T += log_p[:, None]

        for _ in range(10):
            log_T -= np.logaddexp.reduce(log_T, axis=1, keepdims=True)
            log_T += log_p[:, None]
            log_T -= np.logaddexp.reduce(log_T, axis=0, keepdims=True)
            log_T += log_q[None, :]

        T = np.exp(log_T)
        T = np.maximum(T, 0)
        s = T.sum()
        if s > 1e-30:
            T /= s

        if np.linalg.norm(T - T_prev) < tol:
            break
    return T


class GromovWassersteinMapping:
    name = "GW"

    def __init__(self, epsilon=0.5, max_iter=100, tol=1e-7,
                 max_ref: Optional[int] = None,
                 random_state: Optional[int] = 42):
        if float(epsilon) <= 0 or int(max_iter) <= 0:
            raise ValueError("epsilon and max_iter must be positive")
        if float(tol) <= 0:
            raise ValueError("tol must be positive")
        if max_ref is not None and int(max_ref) <= 0:
            raise ValueError("max_ref must be positive or None")
        if random_state is not None and int(random_state) < 0:
            raise ValueError("random_state must be non-negative or None")
        self.epsilon = float(epsilon)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.max_ref = None if max_ref is None else int(max_ref)
        self.random_state = None if random_state is None else int(random_state)
        self.T = None
        self.src_ref = None
        self.tgt_ref = None
        self._source_dim = None
        self._target_dim = None
        self.input_dim = None
        self.output_dim = None

    def fit(self, source_ref, target_ref, reference_indices=None):
        source = _as_matrix(source_ref, "source")
        target = _as_matrix(target_ref, "target")
        source, target = _reference_rows(source, target, reference_indices)
        n = len(source)
        if self.max_ref is not None and n > self.max_ref:
            rng = np.random.default_rng(self.random_state)
            rows = np.sort(rng.choice(n, self.max_ref, replace=False))
            source, target = source[rows], target[rows]
            n = self.max_ref

        src = np.ascontiguousarray(source, dtype=np.float64)
        tgt = np.ascontiguousarray(target, dtype=np.float64)

        C1 = cdist(src, src, metric="sqeuclidean")
        C2 = cdist(tgt, tgt, metric="sqeuclidean")
        C1 /= (C1.max() + 1e-30)
        C2 /= (C2.max() + 1e-30)

        p = np.full(n, 1.0 / n)
        q = np.full(n, 1.0 / n)

        transport = _entropic_gw(
            C1, C2, p, q, epsilon=self.epsilon,
            max_iter=self.max_iter, tol=self.tol,
        )
        if not np.isfinite(transport).all():
            raise FloatingPointError("GW fit produced NaN or infinity")
        self.T = transport
        self.src_ref = src
        self.tgt_ref = tgt
        self._source_dim = int(src.shape[1])
        self._target_dim = int(tgt.shape[1])
        self.input_dim = self._source_dim
        self.output_dim = self._target_dim
        return self

    def transform(self, source_d1, target_d1=None):
        if self.T is None or self.src_ref is None or self.tgt_ref is None:
            raise RuntimeError(
                "GromovWassersteinMapping must be fitted before transform"
            )
        source = _as_matrix(source_d1, "source")
        if source.shape[1] != self._source_dim:
            raise ValueError(
                f"source has {source.shape[1]} features; expected {self._source_dim}"
            )
        if len(source) == 0:
            return np.empty((0, self._target_dim), dtype=np.float32)
        E = np.ascontiguousarray(source, dtype=np.float64)
        D = cdist(E, self.src_ref, metric="euclidean")
        sigma = np.maximum(D.mean(axis=1, keepdims=True), 1e-12)
        W = np.exp(-D / sigma)
        W /= W.sum(axis=1, keepdims=True) + 1e-30

        bary = W @ self.T
        bary /= bary.sum(axis=1, keepdims=True) + 1e-30
        mapped = bary @ self.tgt_ref
        mapped = np.asarray(mapped, dtype=np.float32).reshape(
            len(source), self._target_dim
        )
        if not np.isfinite(mapped).all():
            raise FloatingPointError("GW produced NaN or infinity")
        return np.ascontiguousarray(mapped)


GWMapping = GromovWassersteinMapping
GW = GromovWassersteinMapping

__all__ = ["GW", "GWMapping", "GromovWassersteinMapping"]
