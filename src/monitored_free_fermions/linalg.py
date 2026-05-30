"""Small validation and linear-algebra helpers for public free-fermion objects."""

from __future__ import annotations

import numpy as np


def as_complex_matrix(value: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.complex128)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def require_even_square(value: np.ndarray, *, name: str) -> np.ndarray:
    arr = as_complex_matrix(value, name=name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got shape {arr.shape}")
    if arr.shape[0] % 2 != 0:
        raise ValueError(f"{name} dimension must be even, got {arr.shape[0]}")
    return arr


def is_hermitian(value: np.ndarray, *, atol: float = 1e-10) -> bool:
    return bool(np.allclose(value, value.conj().T, atol=atol, rtol=0.0))


def require_hermitian(value: np.ndarray, *, name: str, atol: float = 1e-10) -> None:
    if not is_hermitian(value, atol=atol):
        raise ValueError(f"{name} must be Hermitian within atol={atol:g}")


def require_projector(value: np.ndarray, *, name: str, atol: float = 1e-10) -> None:
    if not np.allclose(value @ value, value, atol=atol, rtol=0.0):
        raise ValueError(f"{name} must be projector-like for a pure Gaussian state")


def require_orbital_frame(P: np.ndarray, *, name: str = "P", atol: float = 1e-10) -> np.ndarray:
    arr = as_complex_matrix(P, name=name)
    rows, cols = arr.shape
    if rows % 2 != 0:
        raise ValueError(f"{name} must have an even row count, got shape {arr.shape}")
    expected_cols = rows // 2
    if cols != expected_cols:
        raise ValueError(f"{name} must have shape (2L, L), got shape {arr.shape}")
    rank = np.linalg.matrix_rank(arr, tol=atol)
    if rank != cols:
        raise ValueError(f"{name} must have rank L={cols}, got rank {rank}")
    gram = arr.conj().T @ arr
    if not np.allclose(gram, np.eye(cols, dtype=np.complex128), atol=atol, rtol=0.0):
        raise ValueError(f"{name} columns must be orthonormal within atol={atol:g}")
    return arr


def orthonormalize_frame(P: np.ndarray, *, eps: float = 1e-14) -> np.ndarray:
    """Return the closest Euclidean-orthonormal frame using a polar step."""

    arr = np.asarray(P, dtype=np.complex128)
    gram = arr.conj().T @ arr
    gram = 0.5 * (gram + gram.conj().T)
    eigvals, eigvecs = np.linalg.eigh(gram)
    eigvals = np.clip(eigvals.real, eps, None)
    invsqrt = eigvecs @ np.diag(eigvals**-0.5) @ eigvecs.conj().T
    return np.asarray(arr @ invsqrt, dtype=np.complex128)


def validate_boundary(boundary: str, allowed: tuple[str, ...]) -> str:
    normalized = str(boundary).upper()
    if normalized not in allowed:
        options = ", ".join(allowed)
        raise ValueError(f"Invalid boundary {boundary!r}; expected one of {options}")
    return normalized

