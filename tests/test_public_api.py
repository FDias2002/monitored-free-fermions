import inspect

import monitored_free_fermions as mff


def test_root_exports_v1_api_only():
    assert mff.__version__
    assert mff.State
    assert mff.FermionSystem
    assert mff.ProjectiveFilledJump
    assert mff.projective_filled
    assert not hasattr(mff, "Projective" + "UpJump")
    assert not hasattr(mff, "projective_" + "up")
    assert not hasattr(mff, "ProjectiveEmptyJump")


def test_solver_parallel_contract_mentions_joblib_and_default_is_strict():
    signature = inspect.signature(mff.QuantumTrajectorySolver.run_parallel)
    assert signature.parameters["tolerate_worker_errors"].default is False
    source = inspect.getsource(mff.QuantumTrajectorySolver.run_parallel)
    assert "Parallel" in source
    assert "delayed" in source
