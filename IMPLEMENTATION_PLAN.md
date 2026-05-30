# Objective and Boundaries

This file is the canonical implementation plan for a clean public extraction of the free-fermion trajectory library from:

```text
/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/
```

The new public package name is:

```python
import monitored_free_fermions as mff
```

The implementation must not import from `monitored_free_fermions_Z2`. Existing private code is a reference for behavior and formulas only. Copying small, generic helper functions is acceptable when the code is not research-specific, but every destination module must use the new package namespace and public API described here.

Public v1 targets pure Gaussian free-fermion trajectories without particle-number conservation. The efficient state representation is the Nambu-basis orbital frame `P` with shape `(2L, L)`. The correlation matrix `chi = P @ P.conj().T` is for observables, inspection, validation, and fallback paths.

Locked decisions:

- Package name: `monitored_free_fermions`
- Import style: `import monitored_free_fermions as mff`
- Runtime dependencies: `numpy`, `scipy`, `joblib`
- Dev dependencies: `pytest`, `ruff`, `matplotlib`, `jupyter`
- Optional dependency: `qutip`
- License: MIT
- Built-in public jump naming: `ProjectiveFilledJump` and `projective_filled`
- Do not expose `ProjectiveUpJump`, `projective_up`, or "up" notebook/API names.
- `State(P=...)` requires shape `(2L, L)`, rank `L`, and approximate orthonormality.
- Core results are memory-only. HDF5, `data/`, and HPC workflows stay out of v1.

The public repository excludes private research scripts, generated data, SLURM files, command lists, HDF5 processing, paper-specific analysis, unpublished result reproduction, GPU scaffolding, and interacting-code paths.

Prefer clarity and correctness over clever abstractions. Preserve the traceless BdG generator plus scalar decay-shift stability rule. Keep `P` as the efficient representation. Use `chi` for observables and inspection. Avoid full `chi` updates when a valid Householder `P` update exists.

# Repository Creation Instructions

Create the public repository as a separate checkout under `/home/fsdias/projects`. Do not nest it under `/home/fsdias/projects/mff-research`.

Run exactly:

```bash
cd /home/fsdias/projects
mkdir -p monitored-free-fermions
cd monitored-free-fermions
git init
```

The public repository must have a fresh public history. Do not copy `.git` from `mff-research`.

# Final Repository Structure

The final public repository should have this structure:

```text
monitored-free-fermions/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── IMPLEMENTATION_PLAN.md
├── src/
│   └── monitored_free_fermions/
│       ├── __init__.py
│       ├── state.py
│       ├── system.py
│       ├── linalg.py
│       ├── householder.py
│       ├── jumps.py
│       ├── solver.py
│       ├── result.py
│       ├── observables.py
│       └── models.py
├── examples/
│   └── kitaev_projective_filled_unraveling.ipynb
└── tests/
    ├── test_public_api.py
    ├── test_state.py
    ├── test_system.py
    ├── test_householder.py
    ├── test_jumps.py
    ├── test_solver.py
    ├── test_observables.py
    └── test_models.py
```

Do not add `data/`, `scripts/`, `scripts/slurm/`, command lists, generated notebooks, HDF5 outputs, or private analysis notebooks to the public repository.

# Locked Public API

The public API must be stable enough for examples and downstream notebooks. Implement these signatures exactly unless a later explicit public-v1 decision updates this plan.

```python
class State:
    def __init__(self, *, P=None, chi=None, validate=True, atol=1e-10): ...
    @property
    def P(self): ...
    @property
    def chi(self): ...
    def copy(self) -> "State": ...
    def occupations(self) -> np.ndarray: ...
```

State requirements:

- Exactly one of `P` or `chi` must be supplied.
- `State(P=...)` must validate a two-dimensional array of shape `(2L, L)`.
- `State(P=...)` must reject odd row counts, non-`(2L, L)` shapes, rank-deficient columns, and non-orthonormal frames when `validate=True`.
- Approximate orthonormality means `P.conj().T @ P` is close to the identity with `atol`.
- `State(chi=...)` must validate a square `(2L, 2L)` array with even dimension when `validate=True`.
- If `chi` is accepted, its lazy `P` decomposition must produce an orbital frame compatible with the v1 pure-state target. Mixed-state support is not a v1 goal.
- Setting `state.P` invalidates cached `chi`. Setting `state.chi` invalidates cached `P`.
- `occupations()` returns `<n_i>` using the lower Nambu block convention.

```python
class FermionSystem:
    def __init__(self, H_bdg, *, decay_shift=0.0, boundary="OBC", validate=True): ...
    @classmethod
    def from_effective_hamiltonian(cls, H_eff, *, boundary="OBC", validate=True): ...
    def get_generator(self) -> np.ndarray: ...
    def get_decay_rate(self) -> float: ...
```

System requirements:

- `H_bdg` is the traceless BdG generator used by the solver.
- `from_effective_hamiltonian()` decomposes `H_eff` into a traceless generator plus scalar `decay_shift`.
- Preserve the stability rule from the private package: do not evolve directly with raw `H_eff` when a traceless decomposition is available.
- Store `L = H_bdg.shape[0] // 2`.
- Validate square even shape `(2L, 2L)` when `validate=True`.
- `get_generator()` takes no arguments and returns the traceless generator.
- `get_decay_rate()` takes no arguments and returns the scalar decay shift as `float`.

```python
class QuantumTrajectorySolver:
    def __init__(self, system, jumps=(), *, options=None): ...
    def run(self, initial_state, *, t_final, dt, observables=None,
            seed=None, save_times=None, store_states=False) -> TrajectoryResult: ...
    def run_parallel(self, initial_state, *, ntraj, n_jobs=-1,
                     tolerate_worker_errors=False, **run_kwargs) -> EnsembleResult: ...
```

Solver requirements:

- `system` and `jumps` are constructor state, not positional arguments to `run()`.
- Cache propagators by `(id(system), dt)`.
- Use `scipy.linalg.expm(1j * system.get_generator() * dt)` for timestep propagators.
- Use `joblib` in `run_parallel()`.
- `run_parallel()` must default to `tolerate_worker_errors=False`.
- If `tolerate_worker_errors=True`, failed worker metadata may be collected, but all workers failing must raise an error.
- `save_times=None` means record at regular `dt` intervals including `0` and `t_final`.
- `store_states=False` by default. If true, store copied `State` objects at recorded times.
- `observables` may be `None`, a mapping of names to callables, or a sequence of observable objects with a `name` and measurement method.

```python
@dataclass(frozen=True)
class JumpEvent:
    site: int
    outcome: str | None = None
```

```python
class JumpChannel:
    name: str
    def total_rate(self, state: State) -> float: ...
    def sample(self, state: State, rng: np.random.Generator) -> JumpEvent: ...
    def apply(self, state: State, event: JumpEvent, *, method="auto") -> None: ...
```

Jump requirements:

- `total_rate(state)` returns the instantaneous total channel rate, not a timestep probability.
- `sample(state, rng)` returns a `JumpEvent`.
- `apply(state, event, method="auto")` mutates the state in place.
- `method="auto"` should use the Householder `P` update when the operation is supported and `P` is current.
- `method="chi"` may force the chi fallback where mathematically valid.
- The public base class has no `parity_flip` attribute.

Public built-in jumps for v1:

```python
LossJump(rate, *, site=None)
ProjectiveFilledJump(rate, *, site=None)
```

Built-in jump behavior:

- `LossJump` samples an occupied site and projects it to empty after a loss event.
- `ProjectiveFilledJump` samples an occupied/filled outcome and projects the site to filled.
- `rate` may be scalar or an array of length `L`.
- `site=None` means all sites are eligible.
- `site=int` pins the channel to one site.
- Helper constructors should include `loss(rate, *, site=None)` and `projective_filled(rate, *, site=None)`.
- Do not export `ProjectiveEmptyJump`, `ProjectiveMeasurement`, `GainJump`, `CombinedLossGainJump`, or site-dependent subclasses in public v1 unless a later decision explicitly expands the public API.

Memory-only result contracts:

```python
@dataclass(frozen=True)
class JumpRecord:
    time: float
    channel: str
    event: JumpEvent
```

```python
@dataclass
class TrajectoryResult:
    times: np.ndarray
    observables: dict[str, np.ndarray]
    jumps: list[JumpRecord]
    states: list[State] | None = None
    metadata: dict[str, object] = field(default_factory=dict)
```

```python
@dataclass
class EnsembleResult:
    times: np.ndarray
    mean: dict[str, np.ndarray]
    stderr: dict[str, np.ndarray]
    trajectories: list[TrajectoryResult]
    metadata: dict[str, object] = field(default_factory=dict)
```

Do not implement HDF5 save/load, streaming writers, SLURM integration, or generated-data conventions in public v1.

Recommended public exports from `src/monitored_free_fermions/__init__.py`:

```python
from .state import State
from .system import FermionSystem
from .jumps import JumpChannel, JumpEvent, LossJump, ProjectiveFilledJump, loss, projective_filled
from .solver import QuantumTrajectorySolver
from .result import JumpRecord, TrajectoryResult, EnsembleResult
from .observables import occupations, particle_number, entropy
from .models import xy_chain, long_range_chain, product_state
```

Also define `__version__`.

# Progress Board

Use this board as the implementation checklist. Keep it updated in the public repository as phases are completed.

## [x] Phase 1: Repo scaffold and packaging

Intent: create an installable MIT-licensed Python package with the locked public name and dependency set.

Source files to inspect:

- `/home/fsdias/projects/mff-research/pyproject.toml`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/__init__.py`

Implementation tasks:

- Create `README.md`, `LICENSE`, `pyproject.toml`, `.gitignore`, `src/monitored_free_fermions/`, `examples/`, and `tests/`.
- Use project name `monitored-free-fermions` in packaging metadata and package import name `monitored_free_fermions`.
- Set runtime dependencies to `numpy`, `scipy`, and `joblib`.
- Set dev extra to `pytest`, `ruff`, `matplotlib`, and `jupyter`.
- Set optional extra for `qutip`.
- Add MIT license text.
- Add `__version__` in `src/monitored_free_fermions/__init__.py`.
- Export only the v1 public API from `__init__.py`.

Done criteria:

- `python -m pip install -e ".[dev]"` succeeds from the public repo.
- `python -c "import monitored_free_fermions as mff; print(mff.__version__)"` succeeds.
- No file imports `monitored_free_fermions_Z2`.

Verification commands:

```bash
python -m pip install -e ".[dev]"
python -c "import monitored_free_fermions as mff; print(mff.__version__)"
rg -n --glob '!IMPLEMENTATION_PLAN.md' "monitored_free_fermions_Z2|ProjectiveUpJump|projective_up|up unraveling|up_unraveling" .
```

## [x] Phase 2: Core state representation

Intent: implement the pure Gaussian state container with lazy synchronization between `P` and `chi`.

Source files to inspect:

- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/state.py`
- `/home/fsdias/projects/mff-research/tests/test_state_adaptive_bogoliubov_qr.py`

Implementation tasks:

- Implement `State.__init__(*, P=None, chi=None, validate=True, atol=1e-10)`.
- Enforce exactly one representation on construction.
- Validate `P` shape `(2L, L)`, rank `L`, finite values, and `P.conj().T @ P ~= I`.
- Validate `chi` square even shape `(2L, 2L)`, finite values, Hermiticity, and projector-like purity when `validate=True`.
- Implement lazy `P` and `chi` properties with dirty flags.
- Implement property setters that invalidate the other representation.
- Implement `copy()` as a deep copy of cached arrays and dirty flags.
- Implement `occupations()` from `P` when available and from `chi` otherwise.
- Keep private helpers for polar/QR reorthonormalization if needed by solver evolution, but avoid exposing them in the top-level API.

Done criteria:

- Valid `P` frames produce `chi = P @ P.conj().T`.
- `State(P=...)` rejects shape `(2L, rank)` when `rank != L`.
- `State(P=...)` rejects rank-deficient and non-orthonormal inputs.
- `State(chi=...)` can round-trip to `P` for pure-state fixtures.
- Dirty flags update only through property setters or clearly localized internal methods.

Verification commands:

```bash
pytest tests/test_state.py
ruff check src/monitored_free_fermions/state.py tests/test_state.py
```

## [x] Phase 3: BdG/system/linalg helpers

Intent: implement validated BdG system storage and stable traceless generator handling.

Source files to inspect:

- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/system.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/model_specific/models/common.py`
- `/home/fsdias/projects/mff-research/tests/test_long_range_model.py`

Implementation tasks:

- Implement `FermionSystem` with the locked constructor and classmethod signatures.
- Move generic validation helpers into `linalg.py`: even-square checks, Hermiticity checks, orthonormal-frame checks, and optional BdG-shape helpers.
- Implement `from_effective_hamiltonian()` using the private stability convention:

```python
shift = -np.trace(H_eff).imag / H_eff.shape[0]
H_bdg = H_eff + 1j * shift * np.eye(H_eff.shape[0], dtype=np.complex128)
```

- Store `H_bdg` as complex128 and `decay_shift` as float.
- Cache Hermiticity/eigensystem helpers internally if solver or constant-rate evolution needs them, but do not expose extra public methods unless tests require it.

Done criteria:

- `get_generator()` returns the traceless matrix.
- `get_decay_rate()` returns the scalar shift.
- `from_effective_hamiltonian()` removes the imaginary trace contribution.
- Invalid non-square or odd-dimensional matrices are rejected.

Verification commands:

```bash
pytest tests/test_system.py
ruff check src/monitored_free_fermions/system.py src/monitored_free_fermions/linalg.py tests/test_system.py
```

## [x] Phase 4: Jump channels and Householder updates

Intent: implement the v1 jump API and efficient `P`-space updates for supported local operations.

Source files to inspect:

- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/jumps.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/householder.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/base.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/jump_sets/standard.py`
- `/home/fsdias/projects/mff-research/tests/test_householder.py`
- `/home/fsdias/projects/mff-research/tests/test_jump_sampling_methods.py`

Implementation tasks:

- Implement `JumpEvent` as a frozen dataclass.
- Implement public `JumpChannel` with `total_rate`, `sample`, and `apply`.
- Implement `LossJump(rate, *, site=None)` and `ProjectiveFilledJump(rate, *, site=None)`.
- Implement helper constructors `loss(rate, *, site=None)` and `projective_filled(rate, *, site=None)`.
- Port/refactor Householder helpers for `loss` and `measure_filled`.
- Keep operation names internal. Public API should say "loss" and "projective_filled", not "up".
- Implement scalar and per-site rate handling.
- Implement pinned-site validation for `site=int`.
- Implement chi fallback only for operations where the formula is correct and tested.
- Do not expose gain, empty, combined measurement, or site-dependent subclass APIs in v1.

Done criteria:

- `ProjectiveFilledJump` is importable from the package root.
- `ProjectiveUpJump` is not importable and does not appear in public docs/examples.
- `projective_filled(rate)` returns a usable jump or jump collection as documented by README.
- Householder update preserves `P` shape `(2L, L)` and orthonormal columns.
- Sampling probabilities are nonnegative and pinned-site sampling always returns the pinned site.

Verification commands:

```bash
pytest tests/test_householder.py tests/test_jumps.py
ruff check src/monitored_free_fermions/householder.py src/monitored_free_fermions/jumps.py tests/test_householder.py tests/test_jumps.py
python - <<'PY'
import monitored_free_fermions as mff
assert hasattr(mff, "ProjectiveFilledJump")
assert not hasattr(mff, "ProjectiveUpJump")
PY
```

## [x] Phase 5: Solver and result objects

Intent: implement single-trajectory and ensemble trajectory execution with memory-only results.

Source files to inspect:

- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/solver.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/result.py`
- `/home/fsdias/projects/mff-research/tests/test_run_parallel_tolerant.py`
- `/home/fsdias/projects/mff-research/tests/test_save_times.py`

Implementation tasks:

- Implement `JumpRecord`, `TrajectoryResult`, and `EnsembleResult`.
- Implement `QuantumTrajectorySolver.__init__(system, jumps=(), *, options=None)`.
- Implement timestep evolution using cached propagators by `(id(system), dt)`.
- Implement `run(initial_state, *, t_final, dt, observables=None, seed=None, save_times=None, store_states=False)`.
- Record time `0` and requested save times.
- Ensure each run copies `initial_state`.
- Implement jump selection from channel total rates. For a small public v1, a clear timestep method is acceptable if documented and tested.
- Apply at most one jump per small timestep unless a later explicit decision adds exact Gillespie sampling.
- Implement `run_parallel()` using `joblib.Parallel` and `delayed`.
- Preserve tolerant worker collection only when `tolerate_worker_errors=True`; it is not the default.
- Do not implement streaming, HDF5 saving, or cluster output paths.

Done criteria:

- Repeated runs with the same seed are reproducible.
- `save_times` controls recorded outputs and includes values within `[0, t_final]`.
- `store_states=True` returns independent state copies.
- `run_parallel()` returns means, standard errors, trajectories, and worker-error metadata when tolerated.
- All-worker failure raises even when tolerance is enabled.

Verification commands:

```bash
pytest tests/test_solver.py
pytest tests/test_solver.py -k parallel
ruff check src/monitored_free_fermions/solver.py src/monitored_free_fermions/result.py tests/test_solver.py
```

## [x] Phase 6: Observables

Intent: provide a small public observable layer suitable for README examples and basic physics checks.

Source files to inspect:

- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/model_specific/observables.py`
- `/home/fsdias/projects/mff-research/tests/test_observables_uv.py`

Implementation tasks:

- Implement `occupations(state) -> np.ndarray`.
- Implement `particle_number(state) -> float`.
- Implement `entropy(state, subsystem) -> float` for a contiguous subsystem specified by size or indices.
- Support observables in solver as callables and/or small objects with `name`.
- Prefer P-based reduced-correlation construction when `P` is current.
- Keep paper-specific observables, packed correlation snapshots, streaming-oriented observables, and fitting helpers out of v1.

Done criteria:

- Occupations match `State.occupations()`.
- Particle number equals `np.sum(occupations(state))`.
- Entropy returns finite values and behaves correctly on simple product states.
- Solver output names are stable and documented.

Verification commands:

```bash
pytest tests/test_observables.py
ruff check src/monitored_free_fermions/observables.py tests/test_observables.py
```

## [x] Phase 7: Model builders

Intent: expose clean public model builders for common free-fermion systems without research workflow baggage.

Source files to inspect:

- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/model_specific/models/xy.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/model_specific/models/long_range.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/model_specific/models/initial_states.py`
- `/home/fsdias/projects/mff-research/src/monitored_free_fermions_Z2/model_specific/models/common.py`

Implementation tasks:

- Implement `xy_chain(...) -> FermionSystem` with a documented BdG convention.
- Implement `long_range_chain(...) -> FermionSystem` selectively, keeping only the stable public parameters.
- Implement `product_state(L, kind="filled") -> State` or an equivalent public initial-state helper.
- Support at least `filled`, `vacuum`, `neel`, `neel_odd`, and `domain_wall` product states.
- Return `State(P=...)` when practical, not only `chi`, so public examples exercise the efficient path.
- Keep spectral-scan helpers, thermodynamic special-function helpers, paper-specific conventions, and long-range analysis routines out of public v1 unless needed by the basic builder.

Done criteria:

- Builders return valid `FermionSystem` or `State` objects.
- Boundary validation is clear.
- Long-range builder rejects unsupported combinations with useful errors.
- README example can construct a system and initial state without private imports.

Verification commands:

```bash
pytest tests/test_models.py
ruff check src/monitored_free_fermions/models.py tests/test_models.py
```

## [x] Phase 8: README and examples

Intent: document the public library as a small usable package, not as a research workflow mirror.

Source files to inspect:

- `/home/fsdias/projects/mff-research/README.md`
- `/home/fsdias/projects/mff-research/notebooks/` only for conceptual examples, not for copying generated outputs.

Implementation tasks:

- Write README with installation, import style, minimal trajectory example, observables example, and public API overview.
- Use `ProjectiveFilledJump` / `projective_filled` naming throughout.
- Add `examples/kitaev_projective_filled_unraveling.ipynb`.
- Keep the notebook small and runnable on a laptop.
- Do not include private data paths, HPC commands, paper-reproduction claims, or generated plots from `mff-research/data`.
- Do not use "projective_up" in filenames, headings, code, or markdown.

Done criteria:

- README example runs in a clean editable install.
- The example notebook imports `monitored_free_fermions as mff`.
- No example imports `monitored_free_fermions_Z2`.
- No example depends on files outside the public repository.

Verification commands:

```bash
python -m pip install -e ".[dev]"
python - <<'PY'
import monitored_free_fermions as mff
system = mff.xy_chain(L=4, h=0.5, gamma=1.0, eta=0.1)
state = mff.product_state(4, kind="filled")
solver = mff.QuantumTrajectorySolver(system, jumps=[mff.ProjectiveFilledJump(0.1)])
result = solver.run(state, t_final=0.2, dt=0.05, observables={"n": mff.occupations}, seed=1)
print(result.times.shape, result.observables["n"].shape)
PY
rg -n "projective_up|ProjectiveUp|monitored_free_fermions_Z2|/home/fsdias/projects/mff-research|data/" README.md examples src tests
```

## [x] Phase 9: Tests and cleanup audit

Intent: verify the public repo is clean, installable, and free of private workflow leakage.

Source files to inspect:

- All public `src/`, `tests/`, `README.md`, `examples/`, and packaging files.
- Private tests only as references for invariants, not for wholesale copying.

Implementation tasks:

- Add focused tests for public API imports and exclusions.
- Add tests for state validation, system decomposition, Householder updates, jump sampling/application, solver reproducibility, run_parallel tolerance, observables, and model builders.
- Run `ruff check src tests`.
- Run full `pytest`.
- Search for forbidden names and private paths.
- Inspect repository size and tree to confirm no data/HPC artifacts were copied.

Done criteria:

- All final acceptance checks pass.
- No private namespace imports remain.
- No generated data, SLURM files, command lists, HDF5 outputs, GPU package, or interacting workflows exist in the public repo.
- Public API exposes `ProjectiveFilledJump`, not `ProjectiveUpJump`.

Verification commands:

```bash
python -m pip install -e ".[dev]"
ruff check src tests
pytest
python -c "import monitored_free_fermions as mff; print(mff.__version__)"
rg -n --glob '!IMPLEMENTATION_PLAN.md' "monitored_free_fermions_Z2|ProjectiveUpJump|projective_up|scripts/slurm|sbatch|h5py|\\.h5|HDF5|interacting|gpu" .
find . -maxdepth 3 -type d | sort
```

# Port / Rewrite / Exclude Matrix

| Existing source | New destination | Action | Notes |
|---|---|---|---|
| `src/monitored_free_fermions_Z2/state.py` | `src/monitored_free_fermions/state.py` | Port/refactor | Keep lazy `P`/`chi` synchronization, copy semantics, occupations, and reorthonormalization helpers. Tighten public v1 validation so `State(P=...)` requires `(2L, L)`, rank `L`, and orthonormal columns. Constructor must be keyword-only. |
| `src/monitored_free_fermions_Z2/system.py` | `src/monitored_free_fermions/system.py` | Port/refactor | Change constructor to `FermionSystem(H_bdg, *, decay_shift=0.0, boundary="OBC", validate=True)`. Keep traceless generator and decay-shift stability rule. Add `from_effective_hamiltonian()`. |
| `src/monitored_free_fermions_Z2/householder.py` | `src/monitored_free_fermions/householder.py` | Port/refactor | Keep Householder basis updates for valid projective/local operations. Validate input shape. Preserve `P`-space update path for `loss` and `measure_filled`. |
| `src/monitored_free_fermions_Z2/jumps.py` | `src/monitored_free_fermions/jumps.py` | Port/refactor core parts | Keep generic local jump math needed for `LossJump` and `ProjectiveFilledJump`. Rewrite public method names to `total_rate`, `sample`, and `apply`. Do not expose gain/empty/combined classes in v1. |
| `src/monitored_free_fermions_Z2/base.py` | `src/monitored_free_fermions/jumps.py`, `observables.py`, or small private protocols | Rewrite | Avoid broad abstract hierarchy unless it makes the public API clearer. The required public `JumpChannel` contract is in this plan. |
| `src/monitored_free_fermions_Z2/solver.py` | `src/monitored_free_fermions/solver.py` | Rewrite | Preserve propagator caching, traceless generator use, and joblib parallelism. Drop streaming, HDF5, private options, and legacy solver call shape. |
| `src/monitored_free_fermions_Z2/result.py` | `src/monitored_free_fermions/result.py` | Rewrite | Use memory-only `TrajectoryResult` and `EnsembleResult`. No `.npz`, HDF5, streaming, or data-path save/load in v1. |
| `src/monitored_free_fermions_Z2/model_specific/observables.py` | `src/monitored_free_fermions/observables.py` | Rewrite public observables | Keep only basic public observables: occupations, particle number, entropy. Exclude packed snapshots, scan-specific helpers, and research-only diagnostics. |
| `src/monitored_free_fermions_Z2/__init__.py` | `src/monitored_free_fermions/__init__.py` | Rewrite public API exports | Export only locked v1 names. Include `__version__`. Do not export `ProjectiveEmptyJump`, gain/combined jumps, streaming, analysis, IO, or private model classes unless intentionally public. |
| `src/monitored_free_fermions_Z2/model_specific/models/xy.py` | `src/monitored_free_fermions/models.py` | Port selectively | Keep the nearest-neighbor XY/Kitaev BdG builder and clear boundary validation. Adapt to new `FermionSystem` constructor. |
| `src/monitored_free_fermions_Z2/model_specific/models/long_range.py` | `src/monitored_free_fermions/models.py` | Port selectively | Keep only the finite-size public long-range builder needed for examples/tests. Exclude spectral scans, thermodynamic helper complexity, and paper-specific analysis routines unless required by the builder. |
| `src/monitored_free_fermions_Z2/model_specific/models/initial_states.py` | `src/monitored_free_fermions/models.py` | Port selectively | Keep product-state presets. Prefer direct `P` construction for pure states. Exclude `maximally_mixed` from v1 unless mixed-state support is explicitly added. |
| `src/monitored_free_fermions_Z2/model_specific/models/common.py` | `src/monitored_free_fermions/models.py` or `linalg.py` | Port selectively | Keep only generic dissipation/BdG helpers required by `xy_chain()` and `long_range_chain()`. |
| `src/monitored_free_fermions_Z2/jump_sets/standard.py` | `src/monitored_free_fermions/jumps.py` | Port selectively | Keep `loss()` and `projective_filled()` helpers only. |
| `src/monitored_free_fermions_Z2/io/` | None | Exclude | HDF5, compact storage, streaming, and correlation snapshot IO stay out of v1. |
| `src/monitored_free_fermions_Z2/analysis/` | None | Exclude | Research analysis, spectral scans, long-range processing, and no-click entropy workflows stay out of v1. |
| `scripts/` | None | Exclude | Private entry points, command generation, SLURM scripts, and cluster helpers are not public v1 library code. |
| `data/` | None | Exclude | Generated simulation outputs and analysis artifacts must not be copied. |
| `scripts/slurm/` and command lists | None | Exclude | HPC workflows stay out of v1. |
| Generated notebooks | None | Exclude | Do not copy generated/private notebooks. Create only the new small public example notebook. |
| GPU package/scaffold | None | Exclude | GPU scaffolding is not part of public v1. |
| Interacting tests/workflows | None | Exclude | Public v1 targets pure Gaussian free-fermion trajectories only. |

# Testing and Acceptance Criteria

Final checks that must pass before treating the public extraction as implemented:

```bash
python -m pip install -e ".[dev]"
ruff check src tests
pytest
python -c "import monitored_free_fermions as mff; print(mff.__version__)"
```

Additional required acceptance criteria:

- README example runs from a clean editable install.
- `examples/kitaev_projective_filled_unraveling.ipynb` runs without private paths or private imports.
- No file imports from `monitored_free_fermions_Z2`.
- No copied `data/`, `scripts/slurm/`, command lists, HDF5 outputs, private generated notebooks, GPU package, or interacting-code workflows.
- `run_parallel()` uses `joblib`.
- `run_parallel()` defaults to `tolerate_worker_errors=False`.
- `State(P=...)` rejects non-`(2L, L)` inputs.
- `State(P=...)` rejects rank-deficient inputs.
- `State(P=...)` rejects non-orthonormal inputs when `validate=True`.
- Public API exposes `ProjectiveFilledJump`.
- Public API does not expose `ProjectiveUpJump`.
- Public helpers include `projective_filled`, not `projective_up`.
- Core results are memory-only and do not require `h5py`.
- `pyproject.toml` does not make `qutip` a required dependency.
- Import smoke test uses `import monitored_free_fermions as mff`.

Suggested cleanup audit commands:

```bash
rg -n --glob '!IMPLEMENTATION_PLAN.md' "monitored_free_fermions_Z2|ProjectiveUpJump|projective_up|projective up|scripts/slurm|sbatch|h5py|HDF5|\\.h5|data/|interacting|gpu" .
find . -maxdepth 4 -type f | sort
du -sh .
git status --short
```
