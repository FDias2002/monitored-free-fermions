"""Memory-only quantum trajectory solver."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import scipy.linalg
from joblib import Parallel, delayed

from .jumps import JumpChannel
from .result import EnsembleResult, JumpRecord, TrajectoryResult
from .state import State
from .system import FermionSystem


class QuantumTrajectorySolver:
    """Run timestep quantum trajectories for a fixed system and jump set."""

    def __init__(
        self,
        system: FermionSystem,
        jumps: Sequence[JumpChannel] = (),
        *,
        options: dict[str, Any] | None = None,
    ):
        self.system = system
        self.jumps = list(jumps)
        self.options = dict(options or {})
        self._propagator_cache: dict[tuple[int, float], np.ndarray] = {}

    def run(
        self,
        initial_state: State,
        *,
        t_final: float,
        dt: float,
        observables: Mapping[str, Callable[[State], Any]] | Sequence[Any] | None = None,
        seed: int | None = None,
        save_times: Sequence[float] | None = None,
        store_states: bool = False,
    ) -> TrajectoryResult:
        t_final = float(t_final)
        dt = float(dt)
        if t_final < 0:
            raise ValueError("t_final must be nonnegative")
        if dt <= 0:
            raise ValueError("dt must be positive")
        times = _save_times(t_final=t_final, dt=dt, save_times=save_times)
        observable_fns = _normalize_observables(observables)

        rng = np.random.default_rng(seed)
        state = initial_state.copy()
        current_time = 0.0
        obs_buffers: dict[str, list[Any]] = {name: [] for name in observable_fns}
        stored_states: list[State] | None = [] if store_states else None
        jumps: list[JumpRecord] = []

        def record() -> None:
            for name, fn in observable_fns.items():
                obs_buffers[name].append(fn(state))
            if stored_states is not None:
                stored_states.append(state.copy())

        record()
        for target_time in times[1:]:
            target = float(target_time)
            while current_time < target - 1e-12:
                step_dt = min(dt, target - current_time)
                self._evolve_step(state, step_dt)
                self._maybe_apply_jump(state, rng, step_dt, current_time + step_dt, jumps)
                current_time += step_dt
            current_time = target
            record()

        arrays = {name: np.asarray(values) for name, values in obs_buffers.items()}
        return TrajectoryResult(
            times=times,
            observables=arrays,
            jumps=jumps,
            states=stored_states,
            metadata={
                "L": self.system.L,
                "dt": dt,
                "t_final": t_final,
                "seed": seed,
                "n_jumps": len(jumps),
            },
        )

    def run_parallel(
        self,
        initial_state: State,
        *,
        ntraj: int,
        n_jobs: int = -1,
        tolerate_worker_errors: bool = False,
        **run_kwargs: Any,
    ) -> EnsembleResult:
        ntraj = int(ntraj)
        if ntraj <= 0:
            raise ValueError("ntraj must be positive")
        base_seed = run_kwargs.get("seed")

        def run_one(index: int) -> TrajectoryResult | dict[str, Any]:
            kwargs = dict(run_kwargs)
            if base_seed is not None:
                kwargs["seed"] = int(base_seed) + index
            worker = QuantumTrajectorySolver(self.system, self.jumps, options=self.options)
            if not tolerate_worker_errors:
                return worker.run(initial_state, **kwargs)
            try:
                return worker.run(initial_state, **kwargs)
            except Exception as exc:  # pragma: no cover - exact traceback text is not stable
                return {
                    "error": True,
                    "trajectory": index,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                }

        results = Parallel(n_jobs=n_jobs)(delayed(run_one)(i) for i in range(ntraj))
        if not tolerate_worker_errors:
            trajectories = [r for r in results if isinstance(r, TrajectoryResult)]
            return _ensemble_from_trajectories(trajectories, ntraj=ntraj, errors=[])

        trajectories = [r for r in results if isinstance(r, TrajectoryResult)]
        errors = [r for r in results if isinstance(r, dict) and r.get("error")]
        if not trajectories:
            raise RuntimeError(f"All {ntraj} trajectories failed; first error: {errors[0]}")
        return _ensemble_from_trajectories(trajectories, ntraj=ntraj, errors=errors)

    def _get_propagator(self, dt: float) -> np.ndarray:
        key = (id(self.system), float(dt))
        if key not in self._propagator_cache:
            self._propagator_cache[key] = scipy.linalg.expm(
                1j * self.system.get_generator() * float(dt)
            )
        return self._propagator_cache[key]

    def _evolve_step(self, state: State, dt: float) -> None:
        state.evolve(self._get_propagator(dt), reorthonormalize=True)

    def _maybe_apply_jump(
        self,
        state: State,
        rng: np.random.Generator,
        dt: float,
        time: float,
        records: list[JumpRecord],
    ) -> None:
        if not self.jumps:
            return
        rates = np.asarray([max(0.0, jump.total_rate(state)) for jump in self.jumps], dtype=float)
        total_rate = float(np.sum(rates))
        if total_rate <= 1e-15:
            return
        probability = min(1.0, total_rate * dt)
        if rng.random() >= probability:
            return
        channel = self.jumps[int(rng.choice(len(self.jumps), p=rates / total_rate))]
        event = channel.sample(state, rng)
        channel.apply(state, event, method=self.options.get("jump_application_method", "auto"))
        records.append(JumpRecord(time=float(time), channel=channel.name, event=event))


def _save_times(
    *,
    t_final: float,
    dt: float,
    save_times: Sequence[float] | None,
) -> np.ndarray:
    if save_times is None:
        times = np.arange(0.0, t_final + 0.5 * dt, dt, dtype=float)
        if times.size == 0 or not np.isclose(times[-1], t_final):
            times = np.append(times[times < t_final], t_final)
        times[-1] = t_final
        return times
    requested = np.asarray(save_times, dtype=float)
    if requested.ndim != 1:
        raise ValueError("save_times must be one-dimensional")
    if np.any(~np.isfinite(requested)):
        raise ValueError("save_times must be finite")
    if np.any(requested < -1e-12) or np.any(requested > t_final + 1e-12):
        raise ValueError("save_times must lie within [0, t_final]")
    times = np.concatenate([[0.0], requested])
    times[np.isclose(times, 0.0, atol=1e-12)] = 0.0
    times[np.isclose(times, t_final, atol=1e-12)] = t_final
    times = np.unique(times)
    times.sort()
    return times


def _normalize_observables(
    observables: Mapping[str, Callable[[State], Any]] | Sequence[Any] | None,
) -> dict[str, Callable[[State], Any]]:
    if observables is None:
        return {}
    if isinstance(observables, Mapping):
        return {str(name): _observable_callable(fn) for name, fn in observables.items()}
    normalized = {}
    for obs in observables:
        name = getattr(obs, "name", None)
        if name is None:
            raise ValueError("observable objects must define a name")
        normalized[str(name)] = _observable_callable(obs)
    return normalized


def _observable_callable(obs: Any) -> Callable[[State], Any]:
    if callable(obs) and not hasattr(obs, "measure_from_state") and not hasattr(obs, "measure"):
        return obs
    if hasattr(obs, "measure_from_state"):
        return obs.measure_from_state
    if hasattr(obs, "measure"):
        return lambda state: obs.measure(state.chi)
    if callable(obs):
        return obs
    raise TypeError("observable must be callable or define a measurement method")


def _ensemble_from_trajectories(
    trajectories: list[TrajectoryResult],
    *,
    ntraj: int,
    errors: list[dict[str, Any]],
) -> EnsembleResult:
    first = trajectories[0]
    mean = {}
    stderr = {}
    for name in first.observables:
        stacked = np.asarray([traj.observables[name] for traj in trajectories])
        mean[name] = np.mean(stacked, axis=0)
        if len(trajectories) == 1:
            stderr[name] = np.zeros_like(mean[name], dtype=float)
        else:
            stderr[name] = np.std(stacked, axis=0, ddof=1) / np.sqrt(len(trajectories))
    return EnsembleResult(
        times=first.times.copy(),
        mean=mean,
        stderr=stderr,
        trajectories=trajectories,
        metadata={
            "ntraj": ntraj,
            "n_success": len(trajectories),
            "n_failed": len(errors),
            "worker_errors": errors,
        },
    )
