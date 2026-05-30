import numpy as np
import pytest

import monitored_free_fermions as mff


def test_occupations_and_particle_number_match_state():
    state = mff.product_state(5, kind="neel")
    np.testing.assert_allclose(mff.occupations(state), state.occupations())
    assert mff.particle_number(state) == pytest.approx(np.sum(state.occupations()))


def test_entropy_is_finite_and_zero_for_product_state():
    state = mff.product_state(6, kind="domain_wall")
    assert mff.entropy(state, 3) < 1e-9
    assert mff.entropy(state, np.int64(3)) < 1e-9
    assert mff.entropy(state, [0, 2, 4]) < 1e-9


def test_entropy_rejects_invalid_subsystems():
    state = mff.product_state(3, kind="filled")
    with pytest.raises(ValueError, match="subsystem size"):
        mff.entropy(state, 4)
    with pytest.raises(ValueError, match="unique"):
        mff.entropy(state, [0, 0])
