import numpy as np
import pytest

import monitored_free_fermions as mff


def test_product_state_presets_are_valid_states():
    expected = {
        "filled": [1, 1, 1, 1],
        "vacuum": [0, 0, 0, 0],
        "neel": [1, 0, 1, 0],
        "neel_odd": [0, 1, 0, 1],
        "domain_wall": [0, 0, 1, 1],
    }
    for kind, occupations in expected.items():
        state = mff.product_state(4, kind=kind)
        assert isinstance(state, mff.State)
        np.testing.assert_allclose(state.occupations(), occupations)


def test_xy_chain_returns_valid_system_and_rejects_bad_boundary():
    system = mff.xy_chain(L=4, h=0.5, gamma=1.0, eta=0.1, boundary="OBC")
    assert isinstance(system, mff.FermionSystem)
    assert system.get_generator().shape == (8, 8)
    with pytest.raises(ValueError, match="Invalid boundary"):
        mff.xy_chain(L=4, h=0.5, gamma=1.0, boundary="bad")


def test_long_range_chain_returns_valid_system_and_rejects_unsupported_inputs():
    system = mff.long_range_chain(L=6, h=0.3, alpha=1.5, beta=2.0, eta=0.05)
    assert isinstance(system, mff.FermionSystem)
    assert system.get_generator().shape == (12, 12)
    with pytest.raises(ValueError, match="even L"):
        mff.long_range_chain(L=5, h=0.3, alpha=1.5)
    with pytest.raises(ValueError, match="normalization"):
        mff.long_range_chain(L=6, h=0.3, alpha=1.5, normalization="none")

