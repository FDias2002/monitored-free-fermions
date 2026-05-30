# monitored-free-fermions

Small public Python package for Gaussian free-fermion quantum trajectories in a
Nambu-basis orbital-frame representation.

## Install

```bash
python -m pip install -e ".[dev]"
```

```python
import monitored_free_fermions as mff
```

## Minimal Trajectory

```python
import monitored_free_fermions as mff

system = mff.xy_chain(L=4, h=0.5, gamma=1.0, eta=0.1)
state = mff.product_state(4, kind="filled")
jumps = [mff.ProjectiveFilledJump(0.1)]

solver = mff.QuantumTrajectorySolver(system, jumps=jumps)
result = solver.run(
    state,
    t_final=0.2,
    dt=0.05,
    observables={"n": mff.occupations, "N": mff.particle_number},
    seed=1,
)

print(result.times)
print(result.observables["n"])
```

## Public API

The root package exports the v1 surface:

- `State`
- `FermionSystem`
- `JumpChannel`, `JumpEvent`, `LossJump`, `ProjectiveFilledJump`
- `loss`, `projective_filled`
- `QuantumTrajectorySolver`
- `JumpRecord`, `TrajectoryResult`, `EnsembleResult`
- `occupations`, `particle_number`, `entropy`
- `xy_chain`, `long_range_chain`, `product_state`

Core trajectory results are kept in memory. The optional `qutip` extra is not
required for the public v1 workflow.

