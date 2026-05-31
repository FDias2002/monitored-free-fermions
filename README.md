# monitored-free-fermions

`monitored-free-fermions` simulates stochastic quantum-jump evolution in
monitored quadratic fermion systems. The target setting is a Lindblad equation
whose conditioned pure states remain Gaussian, so that a trajectory can be
propagated in a Bogoliubov-de Gennes (BdG) / Nambu representation instead of in
the full many-body Hilbert space.

The package is built around the quantum-trajectory unraveling of

$$
\frac{d\rho}{dt}
= -i[H,\rho]
+ \sum_\mu
\left(
L_\mu \rho L_\mu^\dagger
- \frac{1}{2}\{L_\mu^\dagger L_\mu,\rho\}
\right).
$$

Each realization is a conditioned measurement record: the state evolves under a
non-Hermitian effective Hamiltonian between random jumps,

$$
H_{\mathrm{eff}}
= H - \frac{i}{2}\sum_\mu L_\mu^\dagger L_\mu,
$$

and a jump of type $\mu$ occurs with infinitesimal probability

$$
p_\mu(t,t+dt)
\simeq
\langle \psi(t) | L_\mu^\dagger L_\mu | \psi(t)\rangle\,dt.
$$

Lindblad expectation values are recovered by averaging independent
trajectories. For a linear observable $O$,

$$
\langle O(t)\rangle
= \mathrm{Tr}[O\rho(t)]
\simeq
\frac{1}{M}\sum_{m=1}^{M}
\langle \psi_m(t)|O|\psi_m(t)\rangle.
$$

This gives access to both individual monitored dynamics and ensemble-averaged
open-system dynamics without explicitly storing $\rho(t)$.

## Physics Scope

The public version is focused on finite one-dimensional free-fermion chains.
It currently supports:

- Nearest-neighbor XY/Kitaev chains with open, periodic, or anti-periodic
  boundary conditions.
- Finite long-range Kitaev-style chains with Kac or non-Kac normalization.
- Pure Gaussian initial product states: filled, vacuum, Neel, odd Neel, and
  domain-wall states.
- Local particle-loss channels, corresponding to jumps of the form
  $L_i = \sqrt{\gamma_i}\,c_i$.
- Local projective-filled monitoring channels, corresponding to filled-outcome
  number-measurement jumps of the form
  $L_i = \sqrt{\eta_i}\,n_i$, with $n_i=c_i^\dagger c_i$.
- Scalar or site-dependent monitoring rates.
- Individual trajectory records: jump times, channels, and sampled sites.
- Gaussian observables such as site occupations, total particle number, and
  subsystem entropy.
- Trajectory-averaged estimates of Lindblad observables.

Quadratic Hamiltonians are represented in a doubled Nambu basis,

$$
\Psi=(c_1,\ldots,c_L,c_1^\dagger,\ldots,c_L^\dagger)^T,
\qquad
H=\frac{1}{2}\Psi^\dagger H_{\mathrm{BdG}}\Psi.
$$

Along each trajectory, the pure Gaussian state is stored as an orbital frame
$P\in\mathbb{C}^{2L\times L}$ satisfying

$$
P^\dagger P = I_L,
\qquad
\chi = P P^\dagger.
$$

The projector $\chi$ is generated when observables need it. This keeps the
trajectory calculation polynomial in $L$, while exact Hilbert-space methods
scale as $2^L$.

The package does not solve arbitrary interacting many-body Lindblad problems.
It also does not evolve a full density matrix directly. Lindblad dynamics is
accessed through stochastic unraveling and ensemble averages.

## What Is Simulated

For one stochastic trajectory, the output is a sequence

$$
\left\{
|\psi_m(t_k)\rangle,\,
\text{jumps}_m,\,
O_m(t_k)
\right\}_{k=0}^{N_t},
$$

where $\text{jumps}_m$ records the sampled jump times, channels, and sites. For
an ensemble of $M$ trajectories, the package computes sample means and standard
errors of requested observables.

For nonlinear trajectory observables, the order of operations matters. For
example, a trajectory-averaged entropy obeys in general

$$
\frac{1}{M}\sum_{m=1}^M S(\chi_m)
\neq
S\!\left(\frac{1}{M}\sum_{m=1}^M \chi_m\right).
$$

This distinction is often physically relevant in monitored systems: a single
conditioned trajectory describes measurement-resolved dynamics, while the
trajectory ensemble reconstructs the unconditioned Lindblad evolution.

## Install

For development from a local checkout:

```bash
python -m pip install -e ".[dev]"
```

For the optional small-system QuTiP checks used in examples:

```bash
python -m pip install -e ".[dev,qutip]"
```

Use the public package namespace:

`import monitored_free_fermions as mff`

## Main Entry Points

The main physics objects are:

- `xy_chain` and `long_range_chain` for finite quadratic fermion models.
- `product_state` for Gaussian product initial states.
- `loss` and `projective_filled` for the built-in monitored jump channels.
- `QuantumTrajectorySolver` for stochastic trajectory evolution and trajectory
  ensembles.
- `occupations`, `particle_number`, and `entropy` for basic Gaussian
  observables.

To represent Lindblad dynamics consistently, the dissipative contribution in
the effective quadratic system and the jump-channel rates should describe the
same physical monitoring process. For number monitoring at rate $\eta$, use
the same rate in the model builder and in the projective-filled jump channel.

## Examples

The notebook
`examples/kitaev_projective_filled_unraveling.ipynb` is the best starting
point. It demonstrates:

- One measurement-conditioned trajectory.
- Ensemble averaging of a linear observable.
- A nonlinear half-chain fluctuation, emphasizing the difference between
  trajectory averages and observables evaluated after averaging correlators.
- An optional small-system comparison with QuTiP.

The tests under `tests/` provide compact examples of the public API contracts.

## Public API Surface

The root package exports the v1 surface:

- `State`
- `FermionSystem`
- `JumpChannel`, `JumpEvent`, `LossJump`, `ProjectiveFilledJump`
- `loss`, `projective_filled`
- `QuantumTrajectorySolver`
- `JumpRecord`, `TrajectoryResult`, `EnsembleResult`
- `occupations`, `particle_number`, `entropy`
- `xy_chain`, `long_range_chain`, `product_state`

Core trajectory results are kept in memory. HDF5 storage, streaming writers,
cluster submission helpers, and generated-data conventions are outside the
public v1 scope.

## Numerical Notes

The solver uses a fixed timestep. At each step, jump probabilities are computed
from instantaneous rates as `total_rate * dt`, then clipped to at most one.
Choose `dt` small enough that jump probabilities remain well below one for the
rates being simulated.

The propagator is cached by system identity and timestep. Treat a
`FermionSystem` as immutable once it is used by a `QuantumTrajectorySolver`.

## Development

Run the test suite with `python -m pytest -q`.

Run the configured lint checks with `python -m ruff check .`.
