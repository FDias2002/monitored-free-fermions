import numpy as np
import pytest

import monitored_free_fermions as mff


def test_projective_filled_importable_but_legacy_name_is_absent():
    assert hasattr(mff, "ProjectiveFilledJump")
    assert not hasattr(mff, "Projective" + "UpJump")


def test_helper_constructors_return_public_jumps():
    assert isinstance(mff.loss(0.1), mff.LossJump)
    assert isinstance(mff.projective_filled(0.1), mff.ProjectiveFilledJump)


def test_total_rate_uses_occupations_and_pinned_site():
    state = mff.product_state(4, kind="neel")
    jump = mff.ProjectiveFilledJump(0.5)
    assert jump.total_rate(state) == pytest.approx(1.0)
    pinned = mff.ProjectiveFilledJump(np.asarray([1.0, 2.0, 3.0, 4.0]), site=2)
    assert pinned.total_rate(state) == pytest.approx(3.0)


def test_zero_dimensional_rate_arrays_are_scalar_rates():
    state = mff.product_state(4, kind="filled")
    jump = mff.LossJump(np.asarray(0.25))
    assert jump.total_rate(state) == pytest.approx(1.0)


def test_negative_site_rejected_at_construction():
    with pytest.raises(ValueError, match="nonnegative"):
        mff.LossJump(0.1, site=-1)


def test_sample_pinned_site_always_returns_that_site():
    state = mff.product_state(4, kind="filled")
    jump = mff.projective_filled(0.5, site=3)
    rng = np.random.default_rng(10)
    assert {jump.sample(state, rng).site for _ in range(20)} == {3}


def test_sample_rejects_zero_total_rate():
    state = mff.product_state(4, kind="vacuum")
    rng = np.random.default_rng(10)
    with pytest.raises(ValueError, match="zero total rate"):
        mff.LossJump(0.5).sample(state, rng)
    with pytest.raises(ValueError, match="zero total rate"):
        mff.ProjectiveFilledJump(0.5, site=2).sample(state, rng)


def test_loss_apply_auto_and_chi_paths_project_to_empty():
    state_auto = mff.product_state(3, kind="filled")
    state_chi = mff.State(chi=state_auto.chi)
    event = mff.JumpEvent(site=1, outcome="loss")
    jump = mff.LossJump(1.0)
    jump.apply(state_auto, event, method="auto")
    jump.apply(state_chi, event, method="chi")
    assert state_auto.occupations()[1] < 1e-12
    assert state_chi.occupations()[1] < 1e-12


def test_apply_rejects_impossible_events_and_wrong_outcome():
    jump = mff.LossJump(1.0)
    with pytest.raises(ValueError, match="zero event probability"):
        jump.apply(mff.product_state(3, kind="vacuum"), mff.JumpEvent(site=1), method="auto")
    with pytest.raises(ValueError, match="incompatible"):
        jump.apply(
            mff.product_state(3, kind="filled"),
            mff.JumpEvent(site=1, outcome="filled"),
            method="chi",
        )


def test_public_base_has_no_parity_flip_attribute():
    assert not hasattr(mff.JumpChannel, "parity_flip")
