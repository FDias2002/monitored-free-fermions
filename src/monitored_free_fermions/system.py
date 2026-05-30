"""Validated BdG system container."""

from __future__ import annotations

import numpy as np

from .linalg import require_even_square


class FermionSystem:
    """Store a traceless BdG generator and its scalar decay shift."""

    def __init__(
        self,
        H_bdg: np.ndarray,
        *,
        decay_shift: float = 0.0,
        boundary: str = "OBC",
        validate: bool = True,
    ):
        H = require_even_square(H_bdg, name="H_bdg") if validate else np.asarray(H_bdg)
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] % 2 != 0:
            raise ValueError("H_bdg must be a square even-dimensional matrix")
        if not np.all(np.isfinite(H)):
            raise ValueError("H_bdg contains non-finite values")
        self.H_bdg = np.asarray(H, dtype=np.complex128).copy()
        self.decay_shift = float(decay_shift)
        self.boundary = str(boundary).upper()
        self.L = self.H_bdg.shape[0] // 2

    @classmethod
    def from_effective_hamiltonian(
        cls,
        H_eff: np.ndarray,
        *,
        boundary: str = "OBC",
        validate: bool = True,
    ) -> FermionSystem:
        H = require_even_square(H_eff, name="H_eff") if validate else np.asarray(H_eff)
        H = np.asarray(H, dtype=np.complex128)
        shift = -np.trace(H).imag / H.shape[0]
        H_bdg = H + 1j * shift * np.eye(H.shape[0], dtype=np.complex128)
        return cls(H_bdg, decay_shift=shift, boundary=boundary, validate=validate)

    def get_generator(self) -> np.ndarray:
        """Return the traceless BdG generator used by the solver."""

        return self.H_bdg

    def get_decay_rate(self) -> float:
        """Return the scalar decay shift extracted for stable evolution."""

        return float(self.decay_shift)

