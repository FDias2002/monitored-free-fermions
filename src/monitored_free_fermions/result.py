"""Memory-only trajectory result objects."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .jumps import JumpEvent
from .state import State


@dataclass(frozen=True)
class JumpRecord:
    time: float
    channel: str
    event: JumpEvent


@dataclass
class TrajectoryResult:
    times: np.ndarray
    observables: dict[str, np.ndarray]
    jumps: list[JumpRecord]
    states: list[State] | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class EnsembleResult:
    times: np.ndarray
    mean: dict[str, np.ndarray]
    stderr: dict[str, np.ndarray]
    trajectories: list[TrajectoryResult]
    metadata: dict[str, object] = field(default_factory=dict)

