import numpy as np
import pytest

import monitored_free_fermions as mff


def _zero_system(L=3):
    return mff.FermionSystem(np.zeros((2 * L, 2 * L), dtype=np.complex128))


def test_run_records_regular_times_and_observables():
    solver = mff.QuantumTrajectorySolver(_zero_system(3))
    result = solver.run(
        mff.product_state(3, "neel"),
        t_final=0.2,
        dt=0.1,
        observables={"n": mff.occupations, "N": mff.particle_number},
        seed=1,
    )
    np.testing.assert_allclose(result.times, [0.0, 0.1, 0.2])
    assert result.observables["n"].shape == (3, 3)
    np.testing.assert_allclose(result.observables["N"], [2, 2, 2])


def test_save_times_include_zero_and_store_independent_states():
    solver = mff.QuantumTrajectorySolver(_zero_system(2))
    result = solver.run(
        mff.product_state(2, "filled"),
        t_final=0.3,
        dt=0.1,
        save_times=[1e-13, 0.15, 0.3 + 1e-13],
        store_states=True,
    )
    np.testing.assert_allclose(result.times, [0.0, 0.15, 0.3])
    assert result.states is not None
    assert len(result.states) == 3
    result.states[0].P = mff.product_state(2, "vacuum").P
    np.testing.assert_allclose(result.states[1].occupations(), [1, 1])


def test_same_seed_reproducible_for_jump_records():
    system = _zero_system(4)
    solver = mff.QuantumTrajectorySolver(system, jumps=[mff.LossJump(20.0)])
    kwargs = dict(t_final=0.2, dt=0.05, seed=123)
    result_a = solver.run(mff.product_state(4, "filled"), **kwargs)
    result_b = solver.run(mff.product_state(4, "filled"), **kwargs)
    assert [(r.time, r.channel, r.event.site) for r in result_a.jumps] == [
        (r.time, r.channel, r.event.site) for r in result_b.jumps
    ]


def test_run_parallel_returns_mean_stderr_and_trajectories():
    solver = mff.QuantumTrajectorySolver(_zero_system(2))
    result = solver.run_parallel(
        mff.product_state(2, "filled"),
        ntraj=3,
        n_jobs=1,
        t_final=0.1,
        dt=0.1,
        observables={"N": mff.particle_number},
        seed=5,
    )
    assert len(result.trajectories) == 3
    np.testing.assert_allclose(result.mean["N"], [2, 2])
    np.testing.assert_allclose(result.stderr["N"], [0, 0])
    assert result.metadata["n_failed"] == 0


class FailsOnce:
    name = "fails_once"

    def __init__(self):
        self.remaining = 1

    def measure_from_state(self, state):
        if self.remaining:
            self.remaining -= 1
            raise RuntimeError("planned failure")
        return mff.particle_number(state)


def broken_observable(state):
    raise RuntimeError("always broken")


def test_run_parallel_tolerates_some_worker_errors_and_raises_if_all_fail():
    solver = mff.QuantumTrajectorySolver(_zero_system(2))
    partial = solver.run_parallel(
        mff.product_state(2, "filled"),
        ntraj=2,
        n_jobs=1,
        tolerate_worker_errors=True,
        t_final=0.0,
        dt=0.1,
        observables=[FailsOnce()],
        seed=1,
    )
    assert partial.metadata["n_success"] == 1
    assert partial.metadata["n_failed"] == 1
    assert partial.metadata["worker_errors"][0]["exception_type"] == "RuntimeError"

    with pytest.raises(RuntimeError, match="All 2 trajectories failed"):
        solver.run_parallel(
            mff.product_state(2, "filled"),
            ntraj=2,
            n_jobs=1,
            tolerate_worker_errors=True,
            t_final=0.0,
            dt=0.1,
            observables={"bad": broken_observable},
            seed=1,
        )
