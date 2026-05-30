"""Pure Gaussian state container with lazy P/chi synchronization."""

from __future__ import annotations

import numpy as np

from .linalg import (
    orthonormalize_frame,
    require_even_square,
    require_hermitian,
    require_orbital_frame,
    require_projector,
)


class State:
    """Gaussian free-fermion state in Nambu-basis orbital-frame form."""

    def __init__(
        self,
        *,
        P: np.ndarray | None = None,
        chi: np.ndarray | None = None,
        validate: bool = True,
        atol: float = 1e-10,
    ):
        if (P is None) == (chi is None):
            raise ValueError("Exactly one of P or chi must be supplied")

        self._validate = bool(validate)
        self._atol = float(atol)
        self._P: np.ndarray | None = None
        self._chi: np.ndarray | None = None
        self._P_dirty = True
        self._chi_dirty = True

        if P is not None:
            arr = self._validate_P(P) if validate else np.asarray(P, dtype=np.complex128)
            if arr.ndim != 2 or arr.shape[0] % 2 != 0:
                raise ValueError("P must be a two-dimensional array with an even row count")
            self.L = arr.shape[0] // 2
            if arr.shape[1] != self.L:
                raise ValueError(f"P must have shape (2L, L), got shape {arr.shape}")
            self._P = arr.copy()
            self._P_dirty = False
            self._chi_dirty = True
            return

        arr = self._validate_chi(chi) if validate else require_even_square(chi, name="chi")
        self.L = arr.shape[0] // 2
        self._chi = arr.copy()
        self._chi_dirty = False
        self._P_dirty = True

    def _validate_P(self, P: np.ndarray) -> np.ndarray:
        return require_orbital_frame(P, name="P", atol=self._atol)

    def _validate_chi(self, chi: np.ndarray) -> np.ndarray:
        arr = require_even_square(chi, name="chi")
        require_hermitian(arr, name="chi", atol=self._atol)
        require_projector(arr, name="chi", atol=max(self._atol, 1e-9))
        trace = np.trace(arr).real
        expected = arr.shape[0] // 2
        if not np.isclose(trace, expected, atol=max(self._atol, 1e-9), rtol=0.0):
            raise ValueError(f"chi must have rank/trace L={expected}, got trace {trace}")
        return arr

    @property
    def P(self) -> np.ndarray:
        """Nambu-basis orbital frame with shape ``(2L, L)``."""

        return self._current_P().copy()

    @P.setter
    def P(self, value: np.ndarray) -> None:
        arr = self._validate_P(value) if self._validate else np.asarray(value, dtype=np.complex128)
        if arr.ndim != 2 or arr.shape != (2 * self.L, self.L):
            raise ValueError(f"P must have shape ({2 * self.L}, {self.L}), got {arr.shape}")
        self._P = arr.copy()
        self._P_dirty = False
        self._chi_dirty = True

    @property
    def chi(self) -> np.ndarray:
        """Correlation projector ``P @ P.conj().T`` with shape ``(2L, 2L)``."""

        return self._current_chi().copy()

    @chi.setter
    def chi(self, value: np.ndarray) -> None:
        arr = (
            self._validate_chi(value)
            if self._validate
            else require_even_square(value, name="chi")
        )
        if arr.shape != (2 * self.L, 2 * self.L):
            raise ValueError(f"chi must have shape ({2 * self.L}, {2 * self.L}), got {arr.shape}")
        self._chi = arr.copy()
        self._chi_dirty = False
        self._P_dirty = True

    @property
    def U(self) -> np.ndarray:
        """Upper Nambu block of ``P``."""

        return self._current_P()[: self.L, :].copy()

    @property
    def V(self) -> np.ndarray:
        """Lower Nambu block of ``P``."""

        return self._current_P()[self.L :, :].copy()

    def copy(self) -> State:
        """Return an independent copy, preserving cached representations."""

        new = State.__new__(State)
        new.L = self.L
        new._validate = self._validate
        new._atol = self._atol
        new._P_dirty = self._P_dirty
        new._chi_dirty = self._chi_dirty
        new._P = None if self._P is None else self._P.copy()
        new._chi = None if self._chi is None else self._chi.copy()
        return new

    def occupations(self) -> np.ndarray:
        """Return site occupations ``<n_i>`` from the lower Nambu block."""

        if not self._P_dirty and self._P is not None:
            return np.sum(np.abs(self._P[self.L :, :]) ** 2, axis=1).real
        chi = self._current_chi()
        return np.diagonal(chi[self.L :, self.L :]).real.copy()

    def evolve(self, propagator: np.ndarray, *, reorthonormalize: bool = True) -> float:
        """Apply a one-body propagator to ``P`` and keep the state pure.

        Returns the log volume change before reorthonormalization. The solver uses
        this only as diagnostic metadata; public trajectory sampling is timestep
        based.
        """

        U = np.asarray(propagator, dtype=np.complex128)
        if U.shape != (2 * self.L, 2 * self.L):
            raise ValueError(f"propagator must have shape ({2 * self.L}, {2 * self.L})")
        evolved = U @ self._current_P()
        log_norm = _log_frame_volume(evolved)
        if reorthonormalize:
            evolved = orthonormalize_frame(evolved)
        self.P = evolved
        return log_norm

    def _current_P(self) -> np.ndarray:
        if self._P_dirty:
            self._P = self._decompose_chi(self._chi)
            self._P_dirty = False
        if self._P is None:
            raise RuntimeError("State has no orbital frame")
        return self._P

    def _current_chi(self) -> np.ndarray:
        if self._chi_dirty:
            P = self._current_P()
            self._chi = P @ P.conj().T
            self._chi_dirty = False
        if self._chi is None:
            raise RuntimeError("State has no correlation matrix")
        return self._chi

    def _decompose_chi(self, chi: np.ndarray | None) -> np.ndarray:
        if chi is None:
            raise RuntimeError("Cannot decompose missing chi")
        eigvals, eigvecs = np.linalg.eigh(0.5 * (chi + chi.conj().T))
        order = np.argsort(eigvals.real)[::-1]
        cols = eigvecs[:, order[: self.L]]
        return require_orbital_frame(cols, name="decomposed P", atol=max(self._atol, 1e-9))


def _log_frame_volume(P: np.ndarray, *, eps: float = 1e-14) -> float:
    gram = P.conj().T @ P
    gram = 0.5 * (gram + gram.conj().T)
    eigvals = np.clip(np.linalg.eigvalsh(gram).real, eps, None)
    return 0.5 * float(np.sum(np.log(eigvals)))
