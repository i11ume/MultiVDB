from __future__ import annotations

import numpy as np
from sklearn.linear_model import RidgeCV


class RidgeMap:
    name = "RidgeMap"

    DEFAULT_ALPHAS = (0.1, 0.5, 1.0, 5.0, 10.0)

    def __init__(self, alphas=None, fit_intercept: bool = True,
                 spherical_renorm: bool = True, force_renorm: bool = False):
        self.alphas = tuple(alphas) if alphas is not None else self.DEFAULT_ALPHAS
        if not self.alphas or any(float(alpha) <= 0 for alpha in self.alphas):
            raise ValueError("alphas must contain positive values")
        self.fit_intercept = bool(fit_intercept)
        self.spherical_renorm = bool(spherical_renorm)
        self.force_renorm = bool(force_renorm)

        self.W = None
        self.b = None
        self.best_alpha = None
        self.is_spherical = False
        self.input_dim = None
        self.output_dim = None

    def _detect_manifold(self, Y: np.ndarray) -> bool:
        norms = np.linalg.norm(Y, axis=1)
        self.is_spherical = (
            abs(float(np.mean(norms)) - 1.0) < 1e-2
            and float(np.std(norms)) < 1e-2
        )
        return self.is_spherical

    def _should_renorm(self) -> bool:
        return self.force_renorm or (self.spherical_renorm and self.is_spherical)

    def fit(self, source_ref: np.ndarray, target_ref: np.ndarray,
            reference_indices=None) -> "RidgeMap":
        source_ref = np.asarray(source_ref)
        target_ref = np.asarray(target_ref)
        if source_ref.ndim != 2 or target_ref.ndim != 2:
            raise ValueError("source and target must be 2-D matrices")
        if len(source_ref) != len(target_ref) or len(source_ref) == 0:
            raise ValueError("source and target must have the same non-zero row count")

        if reference_indices is not None:
            ref = np.asarray(reference_indices, dtype=np.int64).ravel()
            if len(ref) == 0 or np.any(ref < 0) or np.any(ref >= len(source_ref)):
                raise ValueError("reference_indices must select at least one valid row")
            X = np.asarray(source_ref[ref], dtype=np.float64)
            Y = np.asarray(target_ref[ref], dtype=np.float64)
        else:
            X = np.asarray(source_ref, dtype=np.float64)
            Y = np.asarray(target_ref, dtype=np.float64)

        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("source and target anchors must be finite")

        self.input_dim = int(X.shape[1])
        self.output_dim = int(Y.shape[1])
        self._detect_manifold(Y)

        ridge = RidgeCV(alphas=list(self.alphas), fit_intercept=self.fit_intercept)
        ridge.fit(X, Y)

        self.W = ridge.coef_.T.astype(np.float32)
        self.b = (
            ridge.intercept_.astype(np.float32)
            if self.fit_intercept
            else np.zeros(Y.shape[1], dtype=np.float32)
        )
        self.best_alpha = float(np.atleast_1d(ridge.alpha_).ravel()[0])
        return self

    def predict(self, source: np.ndarray) -> np.ndarray:
        if self.W is None or self.b is None:
            raise RuntimeError("RidgeMap must be fitted before transform")
        Z = np.asarray(source, dtype=np.float32)
        if Z.ndim != 2 or Z.shape[1] != self.input_dim:
            raise ValueError(f"source must have shape (n, {self.input_dim})")
        if not np.isfinite(Z).all():
            raise ValueError("source must be finite")
        return Z @ self.W + self.b

    def transform(self, source_d1: np.ndarray, target_d1: np.ndarray = None) -> np.ndarray:
        Y = self.predict(source_d1)
        if self._should_renorm():
            norms = np.linalg.norm(Y, axis=1, keepdims=True)
            nonzero = norms[:, 0] > 1e-12
            Y[nonzero] /= norms[nonzero]
        return Y.astype(np.float32)
