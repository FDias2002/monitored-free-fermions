"""Householder updates for local Gaussian jumps in the orbital-frame basis."""

from __future__ import annotations

import numpy as np

from .linalg import require_orbital_frame


def construct_householder(x: np.ndarray) -> np.ndarray:
    """Construct a unitary reflection that rotates ``x`` onto the first basis vector."""

    vec = np.asarray(x, dtype=np.complex128)
    if vec.ndim != 1:
        raise ValueError("x must be one-dimensional")
    norm = np.linalg.norm(vec)
    if norm < 1e-14:
        return np.eye(vec.size, dtype=np.complex128)
    alpha = norm + 0j if abs(vec[0]) < 1e-15 else -(vec[0] / abs(vec[0])) * norm
    target = np.zeros_like(vec)
    target[0] = alpha
    v = vec - target
    denom = np.vdot(v, v).real
    if denom < 1e-28:
        return np.eye(vec.size, dtype=np.complex128)
    return np.eye(vec.size, dtype=np.complex128) - (2.0 / denom) * np.outer(v, v.conj())


def update_basis_householder(P: np.ndarray, site: int, operation: str) -> np.ndarray:
    """Apply a supported local projection in ``P`` space.

    Supported internal operations are ``"loss"`` and ``"measure_filled"``.
    They project the selected site respectively to empty and filled.
    """

    frame = require_orbital_frame(P, name="P", atol=1e-8)
    _, L = frame.shape
    site = int(site)
    if site < 0 or site >= L:
        raise ValueError(f"site must be in [0, {L}), got {site}")
    if operation not in {"loss", "measure_filled"}:
        raise ValueError(f"Unsupported Householder operation: {operation!r}")

    carrier = frame[L + site, :].conj()
    if np.linalg.norm(carrier) < 1e-14:
        raise ValueError(f"operation {operation!r} has zero event probability at site {site}")

    H = construct_householder(carrier)
    updated = frame @ H
    updated[:, 0] = 0.0
    if operation == "loss":
        updated[site, 0] = 1.0
    else:
        updated[L + site, 0] = 1.0

    updated[site, 1:] = 0.0
    updated[L + site, 1:] = 0.0
    q, _ = np.linalg.qr(updated)
    return require_orbital_frame(q[:, :L], name="updated P", atol=1e-8)
