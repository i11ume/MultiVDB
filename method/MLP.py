"""Standardised MLP baseline with the common mapper interface."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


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


class NonLinearMapping:
    name = "MLP"

    def __init__(self, hidden_layer_sizes=None, max_iter=300,
                 learning_rate_init=1e-3, batch_size=256,
                 max_ref: Optional[int] = None,
                 random_state: Optional[int] = 42, early_stopping: bool = True):
        layers = tuple(hidden_layer_sizes or (512, 1024, 1024, 512))
        if not layers or any(int(width) <= 0 for width in layers):
            raise ValueError("hidden_layer_sizes must contain positive integers")
        if int(max_iter) <= 0 or int(batch_size) <= 0:
            raise ValueError("max_iter and batch_size must be positive")
        if max_ref is not None and int(max_ref) <= 0:
            raise ValueError("max_ref must be positive or None")
        if float(learning_rate_init) <= 0:
            raise ValueError("learning_rate_init must be positive")
        if random_state is not None and int(random_state) < 0:
            raise ValueError("random_state must be non-negative or None")
        self.hidden_layer_sizes = tuple(int(width) for width in layers)
        self.max_iter = int(max_iter)
        self.learning_rate_init = float(learning_rate_init)
        self.batch_size = int(batch_size)
        self.max_ref = None if max_ref is None else int(max_ref)
        self.random_state = None if random_state is None else int(random_state)
        self.early_stopping = bool(early_stopping)
        self.model = None
        self._scaler_x = None
        self._scaler_y = None
        self._source_dim = None
        self._target_dim = None
        self.input_dim = None
        self.output_dim = None

    def fit(self, source_ref, target_ref, reference_indices=None):
        source = _as_matrix(source_ref, "source")
        target = _as_matrix(target_ref, "target")
        source, target = _reference_rows(source, target, reference_indices)
        rng = np.random.default_rng(self.random_state)
        if self.max_ref is not None and len(source) > self.max_ref:
            rows = np.sort(rng.choice(len(source), self.max_ref, replace=False))
            source, target = source[rows], target[rows]

        scaler_x = StandardScaler()
        scaler_y = StandardScaler()
        X = scaler_x.fit_transform(np.asarray(source, dtype=np.float64))
        Y = scaler_y.fit_transform(np.asarray(target, dtype=np.float64))
        use_early_stopping = self.early_stopping and len(X) >= 20
        training_rows = (
            len(X) - int(np.ceil(0.1 * len(X)))
            if use_early_stopping else len(X)
        )
        model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu", solver="adam",
            learning_rate="adaptive", learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            batch_size=min(self.batch_size, training_rows),
            early_stopping=use_early_stopping,
            validation_fraction=0.1, n_iter_no_change=20,
            random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
        )
        model.fit(X, Y)
        self.model = model
        self._scaler_x = scaler_x
        self._scaler_y = scaler_y
        self._source_dim = int(source.shape[1])
        self._target_dim = int(target.shape[1])
        self.input_dim = self._source_dim
        self.output_dim = self._target_dim
        return self

    def transform(self, source_d1, target_d1=None):
        if self.model is None:
            raise RuntimeError("NonLinearMapping must be fitted before transform")
        source = _as_matrix(source_d1, "source")
        if source.shape[1] != self._source_dim:
            raise ValueError(
                f"source has {source.shape[1]} features; expected {self._source_dim}"
            )
        if len(source) == 0:
            return np.empty((0, self._target_dim), dtype=np.float32)
        X = self._scaler_x.transform(np.asarray(source, dtype=np.float64))
        prediction = np.asarray(self.model.predict(X)).reshape(
            len(source), self._target_dim
        )
        mapped = np.asarray(
            self._scaler_y.inverse_transform(prediction), dtype=np.float32
        )
        if not np.isfinite(mapped).all():
            raise FloatingPointError("MLP produced NaN or infinity")
        return np.ascontiguousarray(mapped)


MLPMapping = NonLinearMapping
MLP = NonLinearMapping

__all__ = ["MLP", "MLPMapping", "NonLinearMapping"]
