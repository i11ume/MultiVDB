"""NumPy Procrustes helpers for LA2M."""

from __future__ import annotations

from typing import Optional

import numpy as np


def _matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value)
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty-feature 2-D matrix")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return matrix


def pad_to_dim(emb: np.ndarray, dim: int) -> np.ndarray:
    """Right-pad a matrix with zeros to ``dim`` columns."""
    emb = _matrix(emb, "emb")
    dim = int(dim)
    if dim <= 0:
        raise ValueError("dim must be positive")
    if emb.shape[1] > dim:
        raise ValueError(f"cannot pad {emb.shape[1]} columns to smaller dim {dim}")
    if emb.shape[1] == dim:
        return emb
    output = np.zeros((len(emb), dim), dtype=emb.dtype)
    output[:, : emb.shape[1]] = emb
    return output


def _reference_rows(overlap_ids: np.ndarray, n_rows: int) -> np.ndarray:
    rows = np.asarray(overlap_ids)
    if rows.ndim != 1:
        rows = rows.ravel()
    if not np.issubdtype(rows.dtype, np.integer):
        if not np.all(np.equal(rows, np.floor(rows))):
            raise ValueError("overlap_ids must contain integer row indices")
    rows = rows.astype(np.int64, copy=False)
    if len(rows) == 0:
        raise ValueError("at least one overlap row is required")
    if np.any(rows < 0) or np.any(rows >= n_rows):
        raise IndexError("overlap_ids contain an out-of-range row")
    return rows


def procrustes_mapping_torch(
    source_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    overlap_ids: np.ndarray,
    with_rotation: bool = True,
    with_scaling: bool = True,
    device: Optional[object] = None,
) -> dict:
    """Fit the official centered Procrustes map using NumPy SVD.

    The historical function name is retained for compatibility; ``device`` is
    accepted and ignored because this implementation has no torch dependency.
    """
    del device
    source = _matrix(source_embeddings, "source_embeddings")
    target = _matrix(target_embeddings, "target_embeddings")
    if source.shape != target.shape:
        raise ValueError("source and target embeddings must have the same shape")
    rows = _reference_rows(overlap_ids, len(source))

    x = np.ascontiguousarray(source[rows], dtype=np.float32)
    y = np.ascontiguousarray(target[rows], dtype=np.float32)
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    x_centered = x - x_mean
    y_centered = y - y_mean

    source_norm = float(np.linalg.norm(x_centered))
    target_norm = float(np.linalg.norm(y_centered))
    if with_scaling:
        if source_norm > 0.0:
            x_centered = x_centered / source_norm
        if target_norm > 0.0:
            y_centered = y_centered / target_norm

    if with_rotation:
        u, _, vt = np.linalg.svd(
            y_centered.T @ x_centered,
            full_matrices=False,
        )
        rotation = u @ vt
    else:
        rotation = np.eye(source.shape[1], dtype=np.float32)

    params = {
        "rotation_matrix": np.asarray(rotation, dtype=np.float32),
        "source_mean": np.asarray(x_mean, dtype=np.float32),
        "target_mean": np.asarray(y_mean, dtype=np.float32),
        "with_scaling": bool(with_scaling),
    }
    if with_scaling:
        params["source_norm"] = source_norm
        params["target_norm"] = target_norm
    return params


def batched_procrustes_torch(
    src_nbh: np.ndarray,
    tgt_nbh: np.ndarray,
    with_rotation: bool = True,
    with_scaling: bool = True,
    device: Optional[object] = None,
) -> list:
    """Fit one NumPy Procrustes map per ``(cluster, sample, dim)`` block."""
    del device
    source = np.asarray(src_nbh, dtype=np.float32)
    target = np.asarray(tgt_nbh, dtype=np.float32)
    if source.ndim != 3 or target.ndim != 3:
        raise ValueError("batched neighbourhoods must be 3-D arrays")
    if source.shape != target.shape:
        raise ValueError("source and target neighbourhoods must have the same shape")
    if 0 in source.shape:
        raise ValueError("batched neighbourhoods must be non-empty")

    x_mean = source.mean(axis=1)
    y_mean = target.mean(axis=1)
    x_centered = source - x_mean[:, None, :]
    y_centered = target - y_mean[:, None, :]
    source_norm = np.linalg.norm(x_centered.reshape(len(source), -1), axis=1)
    target_norm = np.linalg.norm(y_centered.reshape(len(target), -1), axis=1)

    if with_scaling:
        x_scale = np.maximum(source_norm, 1e-12)[:, None, None]
        y_scale = np.maximum(target_norm, 1e-12)[:, None, None]
        x_centered = x_centered / x_scale
        y_centered = y_centered / y_scale

    if with_rotation:
        covariance = np.matmul(y_centered.transpose(0, 2, 1), x_centered)
        u, _, vt = np.linalg.svd(covariance, full_matrices=False)
        rotations = np.matmul(u, vt)
    else:
        dim = source.shape[2]
        rotations = np.broadcast_to(
            np.eye(dim, dtype=np.float32),
            (len(source), dim, dim),
        )

    output = []
    for index in range(len(source)):
        params = {
            "rotation_matrix": np.asarray(rotations[index], dtype=np.float32),
            "source_mean": np.asarray(x_mean[index], dtype=np.float32),
            "target_mean": np.asarray(y_mean[index], dtype=np.float32),
            "with_scaling": bool(with_scaling),
        }
        if with_scaling:
            params["source_norm"] = float(source_norm[index])
            params["target_norm"] = float(target_norm[index])
        output.append(params)
    return output


def apply_procrustes(
    embeddings: np.ndarray,
    params: dict,
    use_scaling: bool,
) -> np.ndarray:
    """Apply a fitted map, optionally restoring its Frobenius scale."""
    matrix = _matrix(embeddings, "embeddings").astype(np.float64, copy=False)
    rotation = np.asarray(params["rotation_matrix"], dtype=np.float64)
    source_mean = np.asarray(params["source_mean"], dtype=np.float64)
    target_mean = np.asarray(params["target_mean"], dtype=np.float64)
    dim = matrix.shape[1]
    if rotation.shape != (dim, dim):
        raise ValueError("rotation matrix is incompatible with embedding dimension")
    if source_mean.shape != (dim,) or target_mean.shape != (dim,):
        raise ValueError("Procrustes means are incompatible with embedding dimension")

    centered = matrix - source_mean
    if use_scaling and params.get("with_scaling", False):
        source_norm = float(params.get("source_norm", 1.0))
        target_norm = float(params.get("target_norm", 1.0))
        if source_norm > 1e-12:
            centered = centered / source_norm
        else:
            centered = np.zeros_like(centered)
        return centered @ rotation.T * target_norm + target_mean
    return centered @ rotation.T + target_mean
