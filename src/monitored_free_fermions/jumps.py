"""Public jump-channel API and v1 local jump channels."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index as integer_index

import numpy as np

from .householder import update_basis_householder
from .state import State

_ZERO_EVENT_TOL = 1e-12


@dataclass(frozen=True)
class JumpEvent:
    site: int
    outcome: str | None = None


class JumpChannel:
    """Base contract for public jump channels."""

    name: str

    def total_rate(self, state: State) -> float:
        raise NotImplementedError

    def sample(self, state: State, rng: np.random.Generator) -> JumpEvent:
        raise NotImplementedError

    def apply(self, state: State, event: JumpEvent, *, method: str = "auto") -> None:
        raise NotImplementedError


class _OccupiedProjectionJump(JumpChannel):
    _chi_kind: str
    _householder_operation: str
    _outcome: str

    def __init__(self, rate: float | np.ndarray, *, site: int | None = None):
        self.rate = rate
        if site is None:
            self.site = None
        else:
            self.site = integer_index(site)
            if self.site < 0:
                raise ValueError(f"site must be nonnegative, got {self.site}")

    def _eligible_sites(self, L: int) -> np.ndarray:
        if self.site is None:
            return np.arange(L, dtype=int)
        if self.site < 0 or self.site >= L:
            raise ValueError(f"site must be in [0, {L}), got {self.site}")
        return np.asarray([self.site], dtype=int)

    def _rates(self, L: int) -> np.ndarray:
        rates = np.asarray(self.rate, dtype=np.float64)
        if rates.ndim == 0:
            rates = np.full(L, float(rates), dtype=np.float64)
        else:
            if rates.shape != (L,):
                raise ValueError(f"rate array must have shape ({L},), got {rates.shape}")
        if np.any(rates < 0) or not np.all(np.isfinite(rates)):
            raise ValueError("rates must be finite and nonnegative")
        return rates

    def _weights(self, state: State) -> np.ndarray:
        return state.occupations()

    def total_rate(self, state: State) -> float:
        sites = self._eligible_sites(state.L)
        rates = self._rates(state.L)
        weights = np.clip(self._weights(state), 0.0, 1.0)
        return float(np.sum(rates[sites] * weights[sites]))

    def sample(self, state: State, rng: np.random.Generator) -> JumpEvent:
        sites = self._eligible_sites(state.L)
        rates = self._rates(state.L)
        weights = np.clip(self._weights(state), 0.0, 1.0)
        local_weights = rates[sites] * weights[sites]
        total = float(np.sum(local_weights))
        if total <= _ZERO_EVENT_TOL:
            raise ValueError(f"cannot sample {self.name!r} event with zero total rate")
        chosen = int(rng.choice(sites, p=local_weights / total))
        return JumpEvent(site=chosen, outcome=self._outcome)

    def apply(self, state: State, event: JumpEvent, *, method: str = "auto") -> None:
        method = str(method).lower()
        if method not in {"auto", "chi"}:
            raise ValueError("method must be 'auto' or 'chi'")
        site = int(event.site)
        if site < 0 or site >= state.L:
            raise ValueError(f"event site must be in [0, {state.L}), got {site}")
        if event.outcome is not None and event.outcome != self._outcome:
            raise ValueError(
                f"event outcome {event.outcome!r} is incompatible with channel {self.name!r}"
            )
        weight = float(np.clip(self._weights(state)[site], 0.0, 1.0))
        if weight <= _ZERO_EVENT_TOL:
            raise ValueError(f"cannot apply {self.name!r} event with zero event probability")
        if method == "auto" and not state._P_dirty:
            state.P = update_basis_householder(state.P, site, self._householder_operation)
            return
        state.chi = _apply_occupied_projection_chi(state.chi, site, self._chi_kind)


class LossJump(_OccupiedProjectionJump):
    """Particle-loss channel: sample an occupied site and project it to empty."""

    name = "loss"
    _chi_kind = "loss"
    _householder_operation = "loss"
    _outcome = "loss"


class ProjectiveFilledJump(_OccupiedProjectionJump):
    """Projective channel for the filled measurement outcome."""

    name = "projective_filled"
    _chi_kind = "filled"
    _householder_operation = "measure_filled"
    _outcome = "filled"


def loss(rate: float | np.ndarray, *, site: int | None = None) -> LossJump:
    return LossJump(rate, site=site)


def projective_filled(
    rate: float | np.ndarray,
    *,
    site: int | None = None,
) -> ProjectiveFilledJump:
    return ProjectiveFilledJump(rate, site=site)


def _apply_occupied_projection_chi(chi: np.ndarray, site: int, kind: str) -> np.ndarray:
    L = chi.shape[0] // 2
    if kind not in {"loss", "filled"}:
        raise ValueError(f"unsupported occupied projection kind: {kind!r}")
    G = chi[:L, :L].copy()
    F = chi[:L, L:].copy()
    F_dag = F.conj().T
    denom = 1.0 - G[site, site]
    if abs(denom) < _ZERO_EVENT_TOL:
        raise ValueError(f"jump denominator too small at site {site}: {denom:.3e}")

    g_col = G[:, site]
    g_row = G[site, :]
    f_row = F[site, :]
    f_dag_row = F_dag[site, :]

    update_G = (np.outer(g_col, g_row) + np.outer(f_row, f_dag_row)) / denom
    update_F = (np.outer(g_col, f_row) - np.outer(f_row, g_col)) / denom
    G += update_G
    F += update_F

    G[site, :] = 0.0
    G[:, site] = 0.0
    F[site, :] = 0.0
    F[:, site] = 0.0
    np.fill_diagonal(F, 0.0)
    if kind == "loss":
        G[site, site] = 1.0

    out = np.zeros_like(chi)
    out[:L, :L] = G
    out[:L, L:] = F
    out[L:, :L] = F.conj().T
    out[L:, L:] = np.eye(L, dtype=np.complex128) - G.T
    return 0.5 * (out + out.conj().T)
