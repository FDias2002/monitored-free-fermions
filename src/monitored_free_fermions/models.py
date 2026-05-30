"""Public model and product-state builders."""

from __future__ import annotations

import numpy as np

from .linalg import validate_boundary
from .state import State
from .system import FermionSystem


def product_state(L: int, kind: str = "filled") -> State:
    """Return a product-state Gaussian frame.

    Supported kinds are ``filled``, ``vacuum``, ``neel``, ``neel_odd``, and
    ``domain_wall``.
    """

    L = _positive_int(L, "L")
    kind = str(kind).lower()
    if kind == "filled":
        occupied = np.ones(L, dtype=bool)
    elif kind == "vacuum":
        occupied = np.zeros(L, dtype=bool)
    elif kind == "neel":
        occupied = np.arange(L) % 2 == 0
    elif kind == "neel_odd":
        occupied = np.arange(L) % 2 == 1
    elif kind == "domain_wall":
        occupied = np.arange(L) >= L // 2
    else:
        raise ValueError(
            "kind must be one of 'filled', 'vacuum', 'neel', 'neel_odd', or 'domain_wall'"
        )

    P = np.zeros((2 * L, L), dtype=np.complex128)
    for site, is_occupied in enumerate(occupied):
        row = L + site if is_occupied else site
        P[row, site] = 1.0
    return State(P=P)


def xy_chain(
    L: int,
    *,
    h: float,
    gamma: float,
    eta: float | np.ndarray = 0.0,
    boundary: str = "OBC",
    J: float = 1.0,
) -> FermionSystem:
    """Build a nearest-neighbor XY/Kitaev BdG system.

    The doubled-Nambu convention uses ``[[A, B], [-B.conj(), -A.T]]`` with
    normal symbol ``-2 J cos(k) + 2 h`` for the clean periodic chain.
    """

    L = _positive_int(L, "L")
    boundary = validate_boundary(boundary, ("OBC", "PBC", "APBC"))
    H_clean = _xy_bdg_matrix(L=L, h=float(h), gamma=float(gamma), boundary=boundary, J=float(J))
    H_eff = _add_number_dissipation(H_clean, L, eta)
    return FermionSystem.from_effective_hamiltonian(H_eff, boundary=boundary)


def long_range_chain(
    L: int,
    *,
    h: float,
    alpha: float,
    beta: float | None = None,
    gamma: float = 1.0,
    eta: float | np.ndarray = 0.0,
    boundary: str = "PBC",
    J: float = 1.0,
    normalization: str = "kac",
) -> FermionSystem:
    """Build a finite long-range Kitaev-style BdG system.

    Public v1 supports even finite ``L`` with ``PBC`` or ``APBC`` and
    ``normalization`` equal to ``"kac"`` or ``"non_kac"``.
    """

    L = _positive_int(L, "L")
    if L % 2:
        raise ValueError("long_range_chain requires even L in public v1")
    boundary = validate_boundary(boundary, ("PBC", "APBC"))
    normalization = str(normalization).lower()
    if normalization not in {"kac", "non_kac"}:
        raise ValueError("normalization must be 'kac' or 'non_kac'")
    alpha = float(alpha)
    beta = alpha if beta is None else float(beta)
    if alpha <= 0 or beta <= 0:
        raise ValueError("alpha and beta must be positive")

    A = 2.0 * float(h) * np.eye(L, dtype=np.complex128)
    B = np.zeros((L, L), dtype=np.complex128)
    distances = np.arange(1, L // 2, dtype=int)
    hop_weights = distances.astype(float) ** (-alpha)
    pair_weights = distances.astype(float) ** (-beta)
    if normalization == "kac":
        hop_weights = hop_weights / np.sum(hop_weights)
        pair_weights = pair_weights / np.sum(pair_weights)

    for r, hop_w, pair_w in zip(distances, hop_weights, pair_weights, strict=True):
        for i in range(L):
            j = (i + r) % L
            sign = _boundary_sign(i, i + r, L, boundary)
            A[i, j] += -float(J) * hop_w * sign
            A[j, i] += -float(J) * hop_w * sign
            B[i, j] += float(J) * float(gamma) * pair_w * sign
            B[j, i] += -float(J) * float(gamma) * pair_w * sign

    H_clean = np.block([[A, B], [-B.conj(), -A.T]])
    H_eff = _add_number_dissipation(H_clean, L, eta)
    return FermionSystem.from_effective_hamiltonian(H_eff, boundary=boundary)


def _positive_int(value: int, name: str) -> int:
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def _xy_bdg_matrix(*, L: int, h: float, gamma: float, boundary: str, J: float) -> np.ndarray:
    A = 2.0 * h * np.eye(L, dtype=np.complex128)
    B = np.zeros((L, L), dtype=np.complex128)
    for i in range(L - 1):
        A[i, i + 1] = A[i + 1, i] = -J
        B[i, i + 1] = J * gamma
        B[i + 1, i] = -J * gamma
    if boundary in {"PBC", "APBC"} and L > 2:
        sign = 1.0 if boundary == "PBC" else -1.0
        A[0, L - 1] = A[L - 1, 0] = -J * sign
        B[0, L - 1] = -J * gamma * sign
        B[L - 1, 0] = J * gamma * sign
    return np.block([[A, B], [-B.conj(), -A.T]])


def _add_number_dissipation(H: np.ndarray, L: int, eta: float | np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.complex128)
    if np.isscalar(eta):
        eta_diag = np.full(L, float(eta), dtype=np.float64)
    else:
        eta_diag = np.asarray(eta, dtype=np.float64)
        if eta_diag.shape != (L,):
            raise ValueError(f"eta must be scalar or have shape ({L},), got {eta_diag.shape}")
    if np.any(eta_diag < 0) or not np.all(np.isfinite(eta_diag)):
        raise ValueError("eta must be finite and nonnegative")
    A = H[:L, :L].copy()
    B = H[:L, L:].copy()
    A -= 0.5j * np.diag(eta_diag)
    return np.block([[A, B], [-B.conj(), -A.T]])


def _boundary_sign(i: int, raw_j: int, L: int, boundary: str) -> float:
    if boundary == "PBC":
        return 1.0
    return -1.0 if raw_j >= L or raw_j < 0 else 1.0
