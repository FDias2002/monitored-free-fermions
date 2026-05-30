import numpy as np
import pytest

from monitored_free_fermions import FermionSystem


def test_system_stores_generator_and_decay_shift():
    H = np.diag([1, -1, 2, -2]).astype(np.complex128)
    system = FermionSystem(H, decay_shift=0.25, boundary="pbc")
    assert system.L == 2
    assert system.boundary == "PBC"
    np.testing.assert_allclose(system.get_generator(), H)
    assert system.get_decay_rate() == pytest.approx(0.25)


def test_from_effective_hamiltonian_removes_imaginary_trace():
    H_eff = np.diag([1 - 2j, -1 - 2j, 2 - 2j, -2 - 2j]).astype(np.complex128)
    system = FermionSystem.from_effective_hamiltonian(H_eff)
    assert system.get_decay_rate() == pytest.approx(2.0)
    assert np.trace(system.get_generator()).imag == pytest.approx(0.0)


def test_invalid_generator_shapes_rejected():
    with pytest.raises(ValueError, match="square"):
        FermionSystem(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="even"):
        FermionSystem(np.zeros((3, 3)))

