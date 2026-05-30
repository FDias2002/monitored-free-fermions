import numpy as np
import pytest

from monitored_free_fermions.householder import construct_householder, update_basis_householder
from monitored_free_fermions.models import product_state


def test_construct_householder_rotates_vector_to_first_axis():
    x = np.asarray([1 + 1j, 2 - 0.5j, -0.25j])
    H = construct_householder(x)
    y = H @ x
    np.testing.assert_allclose(y[1:], 0.0, atol=1e-12)
    np.testing.assert_allclose(H.conj().T @ H, np.eye(3), atol=1e-12)


def test_loss_update_preserves_frame_and_empties_site():
    state = product_state(4, kind="filled")
    P_new = update_basis_householder(state.P, 2, "loss")
    assert P_new.shape == (8, 4)
    np.testing.assert_allclose(P_new.conj().T @ P_new, np.eye(4), atol=1e-10)
    state.P = P_new
    assert state.occupations()[2] < 1e-12


def test_projective_filled_update_preserves_frame_and_fills_site():
    state = product_state(4, kind="filled")
    P_new = update_basis_householder(state.P, 1, "measure_filled")
    np.testing.assert_allclose(P_new.conj().T @ P_new, np.eye(4), atol=1e-10)
    state.P = P_new
    assert state.occupations()[1] == pytest_approx_one()


def test_householder_rejects_zero_probability_event():
    state = product_state(4, kind="vacuum")
    with pytest.raises(ValueError, match="zero event probability"):
        update_basis_householder(state.P, 1, "loss")


def pytest_approx_one():
    return 1.0
