import numpy as np
import pytest

from monitored_free_fermions import State, product_state


def test_valid_p_frame_produces_projector_and_occupations():
    state = product_state(4, kind="neel")
    np.testing.assert_allclose(state.chi, state.P @ state.P.conj().T)
    np.testing.assert_allclose(state.occupations(), [1, 0, 1, 0])


def test_state_requires_exactly_one_representation():
    with pytest.raises(ValueError, match="Exactly one"):
        State()
    with pytest.raises(ValueError, match="Exactly one"):
        State(P=np.zeros((4, 2)), chi=np.eye(4))


def test_p_shape_must_be_2l_by_l():
    with pytest.raises(ValueError, match="shape"):
        State(P=np.eye(6, 2))
    with pytest.raises(ValueError, match="even"):
        State(P=np.eye(5, 2))


def test_rejects_rank_deficient_and_nonorthonormal_p():
    rank_deficient = np.zeros((4, 2), dtype=np.complex128)
    rank_deficient[0, 0] = 1.0
    rank_deficient[0, 1] = 1.0
    with pytest.raises(ValueError, match="rank"):
        State(P=rank_deficient)

    nonorthonormal = np.eye(4, 2, dtype=np.complex128)
    nonorthonormal[0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        State(P=nonorthonormal)


def test_chi_round_trips_to_orthonormal_p_for_pure_state():
    original = product_state(3, kind="domain_wall")
    state = State(chi=original.chi)
    assert state.P.shape == (6, 3)
    np.testing.assert_allclose(state.P.conj().T @ state.P, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(state.chi, original.chi)


def test_property_setters_invalidate_other_representation():
    state = product_state(2, kind="filled")
    _ = state.chi
    state.P = product_state(2, kind="vacuum").P
    assert state._chi_dirty
    np.testing.assert_allclose(state.occupations(), [0, 0])

    filled_chi = product_state(2, kind="filled").chi
    state.chi = filled_chi
    assert state._P_dirty
    np.testing.assert_allclose(state.occupations(), [1, 1])


def test_array_properties_are_defensive_copies():
    state = product_state(2, kind="filled")
    original_chi = state.chi.copy()
    exposed_p = state.P
    exposed_p[0, 0] = 1.0
    np.testing.assert_allclose(state.occupations(), [1, 1])
    np.testing.assert_allclose(state.chi, original_chi)

    exposed_chi = state.chi
    exposed_chi[0, 0] = 1.0
    np.testing.assert_allclose(state.chi, original_chi)
