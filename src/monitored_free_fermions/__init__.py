"""Public API for Gaussian monitored free-fermion trajectories."""

from .jumps import JumpChannel, JumpEvent, LossJump, ProjectiveFilledJump, loss, projective_filled
from .models import long_range_chain, product_state, xy_chain
from .observables import entropy, occupations, particle_number
from .result import EnsembleResult, JumpRecord, TrajectoryResult
from .solver import QuantumTrajectorySolver
from .state import State
from .system import FermionSystem

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "State",
    "FermionSystem",
    "JumpChannel",
    "JumpEvent",
    "LossJump",
    "ProjectiveFilledJump",
    "loss",
    "projective_filled",
    "QuantumTrajectorySolver",
    "JumpRecord",
    "TrajectoryResult",
    "EnsembleResult",
    "occupations",
    "particle_number",
    "entropy",
    "xy_chain",
    "long_range_chain",
    "product_state",
]

