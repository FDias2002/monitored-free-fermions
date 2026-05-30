"""Small public observable functions."""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral

import numpy as np

from .state import State


def occupations(state: State) -> np.ndarray:
    """Return per-site occupations ``<n_i>``."""

    return state.occupations()


def particle_number(state: State) -> float:
    """Return the total particle number."""

    return float(np.sum(state.occupations()))


def entropy(state: State, subsystem: int | Iterable[int]) -> float:
    """Return a Gaussian correlation entropy for a subsystem.

    ``subsystem`` may be an integer size for the contiguous block starting at
    zero, or an iterable of site indices.
    """

    sites = _subsystem_sites(state.L, subsystem)
    indices = np.concatenate([sites, state.L + sites])
    if not state._P_dirty:
        P_sub = state.P[indices, :]
        chi_sub = P_sub @ P_sub.conj().T
    else:
        chi_sub = state.chi[np.ix_(indices, indices)]
    eigvals = np.clip(np.linalg.eigvalsh(0.5 * (chi_sub + chi_sub.conj().T)).real, 1e-12, 1.0)
    return float(-np.sum(eigvals * np.log(eigvals)))


def _subsystem_sites(L: int, subsystem: int | Iterable[int]) -> np.ndarray:
    if isinstance(subsystem, Integral):
        if subsystem < 0 or subsystem > L:
            raise ValueError(f"subsystem size must be in [0, {L}], got {subsystem}")
        return np.arange(subsystem, dtype=int)
    sites = np.asarray(list(subsystem), dtype=int)
    if sites.ndim != 1:
        raise ValueError("subsystem indices must be one-dimensional")
    if np.any(sites < 0) or np.any(sites >= L):
        raise ValueError(f"subsystem indices must be in [0, {L})")
    if len(np.unique(sites)) != len(sites):
        raise ValueError("subsystem indices must be unique")
    return sites
