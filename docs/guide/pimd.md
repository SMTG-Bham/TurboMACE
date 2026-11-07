# Path-integral MD

`turbomace.pimd.pimd` adds nuclear quantum effects (zero-point motion, tunnelling-like delocalisation, isotope
effects) to MD with any TurboMACE model. Each atom becomes a ring polymer of `P` beads joined by harmonic springs.
Sampling the ring polymers at temperature `T` gives the quantum canonical ensemble of the nuclei, exact as `P`
grows. Every bead of every structure is one system of the engine's batched force call, so the model's batching,
tiling and GPU memory management carry over unchanged. Many walkers (independent structures, replicas or
umbrella windows) run together on one device.

```python
import turbomace as tm
from ase.build import molecule
from turbomace.pimd import pimd, PILE

model = tm.load("MACE-OFF23_small.tmace", device="cuda")
water = molecule("H2O")

classical = pimd(water, model, beads=1, temperature=300, timestep=0.5, steps=20000, thermostat=PILE(tau=100))
quantum = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000, thermostat=PILE(tau=100))
print(classical.mean("kinetic_cv", discard=200))   # (mean, standard error, statistical inefficiency), eV
print(quantum.mean("kinetic_cv", discard=200))     # well above 3N kT/2: zero-point motion
```

Every walker returns a {class}`~turbomace.pimd.PIMDResult`, in input order (one result for a single `ase.Atoms`):

| Attribute | Meaning |
| --- | --- |
| `atoms` | The input structure at the final centroid positions, with the masses used and the centroid momenta |
| `beads`, `bead_momenta` | Final bead positions and momenta `(P, N, 3)`; the paths are continuous, never wrapped bead by bead |
| `log` | One row per log step (below); with a checkpoint directory, the whole run across restarts |
| `trajectory`, `trajectory_steps` | Centroids `(frames, N, 3)`, or every bead `(frames, P, N, 3)` with `beads_in_trajectory=True` |
| `rgyr` | Radius of gyration of every atom's ring polymer `(frames, N)` (Å), at the trajectory frames |
| `steps`, `failed` | Steps completed; whether a non-finite energy or force stopped this walker (the others continue) |
| `config` | The run's configuration record (versioned; see Checkpoints) |
| `mean(field, discard)` | Mean of a log field with its correlation-aware standard error |

## Main options

| Argument | Default | Meaning |
| --- | --- | --- |
| `beads` | (required) | `P`, the same for all walkers of a call; `1` is classical dynamics |
| `temperature` | `300` | Physical temperature (K), one value or one per walker |
| `timestep` | `0.5` | Time step (fs) |
| `steps` | `1000` | Total steps (a restart continues up to this step) |
| `thermostat` | `PILE(tau=100)` | PILE-L with a centroid relaxation time `tau` (fs), or `None` for constant `H_P` |
| `masses` | `None` | Isotope masses: `{"H": 2.014}` (by symbol or atomic number), one array per walker, or `None` for `atoms.get_masses()` |
| `init` | `"classical"` | `"classical"` starts every bead at the input positions; `"free"` draws the internal modes from the free ring polymer |
| `seed` | `0` | Seed of the initial momenta and the thermostat noise |
| `log_interval`, `trajectory_interval` | `10`, `0` | Log every this many steps; keep frames every this many steps (`0`: none) |
| `checkpoint_dir`, `checkpoint_interval`, `keep` | `None`, `0`, `1` | Checkpoints and per-walker logs (below) |
| `walker_ids` | `0 .. W-1` | Stable ids: the noise of a walker depends on its id, not on its position in the call |
| `skin`, `max_atoms` | `0.5`, device budget | Verlet skin (Å); atoms per force call (larger runs are split into microbatches of whole beads) |

Units follow ASE (Å, eV, amu; bead momenta in ASE's momentum unit), with timesteps and relaxation times in fs.
Structures must be isolated (no periodic direction) or fully periodic. The cell is fixed. Polar models
(long-range electrostatics) are not supported.

## What is sampled

For `P` beads, physical masses `m` and `beta = 1/(kB T)`, the ring polymer has

```
H_P = sum_s [ sum_i p_si^2 / (2 m_i) + sum_i m_i omega_P^2 / 2 |q_si - q_{s+1,i}|^2 + V(q_s) ],   omega_P = P / (beta hbar)
```

with cyclic bead indices. It is sampled with the weight `exp(-beta H_P / P)`, so the ring polymer runs at the
numerical temperature `P T`; the temperature you set is always the physical one. The model gives the full physical
force on every bead.

The integrator is the PILE-L splitting of Ceriotti et al., J. Chem. Phys. 133, 124104 (2010):

```
O(dt/2)  B(dt/2)  A(dt)  [forces]  B(dt/2)  O(dt/2)
```

- **A:** the exact free ring-polymer motion in normal-mode coordinates (the springs and the centroid drift).
- **B:** the kick by the physical force (the springs are not added again).
- **O:** an exact Ornstein-Uhlenbeck step per normal mode. The friction is `gamma_k = 2 lambda omega_k` for the
  internal modes (`omega_k = 2 omega_P sin(pi k/P)`, `lambda = PILE(pile_lambda=...)`, default 1) and `1/tau`
  for the centroid.
- **Special cases:** `PILE(tau=None)` leaves the centroid unthermostatted. `thermostat=None` runs at constant
  `H_P`.

The free-ring step is exact, but the splitting still has resonances where `omega_k dt` approaches a multiple of
pi. So check that results converge in the timestep as well as in `P`.

## Log fields

Every field is per walker (eV unless noted):

| Field | Meaning |
| --- | --- |
| `potential` | `(1/P) sum_s V(q_s)`, the potential-energy estimator |
| `kinetic_cv` | Centroid-virial kinetic energy `3N/(2 beta) - 1/(2P) sum (q_si - qbar_i) . F_si`, with the forces of the potential only (no bias, no springs) |
| `kinetic_prim` | Primitive estimator `3NP/(2 beta) - (1/P) sum m omega_P^2/2 |q_s - q_{s+1}|^2`: the same average, with a variance that grows with `P` |
| `energy` | `kinetic_cv + potential`, the quantum total energy |
| `spring`, `kinetic_md` | Spring energy and kinetic energy of the fictitious bead momenta (diagnostics) |
| `temperature` | Physical-scale temperature of the bead momenta, `2 kinetic_md / (3 N P^2 kB)` (K); `T` on average |
| `conserved` | `H_P + P B + heat`, constant up to integration error |
| `bias`, `bias_ext` | The physical centroid bias `B` and `P B` (zero without a bias) |
| `rgyr` | Mean radius of gyration of the walker's ring polymers (Å) |

The kinetic estimators assume unconstrained three-dimensional nuclei. The centroid is not kept at rest; it
diffuses under its thermostat, which does not affect the estimators.

## Isotopes

Masses change the springs, the propagation, the momentum distribution and the thermostat noise; the atomic numbers
(and so the potential) stay. Compare H2O and D2O with the same model:

```python
h2o = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000)
d2o = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000, masses={"H": 2.01410178})
```

## Checkpoints and restarts

With `checkpoint_dir`, the run writes a checkpoint every `checkpoint_interval` steps and at the end. Each walker
also gets a log file, `walker_<id>/log.csv`. Calling `pimd` again with the same arguments and directory resumes
from the newest checkpoint and continues to `steps`. Pass a larger `steps` to extend a finished run.

- **Contents:** a checkpoint holds the positions and momenta, the masses, the image counters, the cells, the
  thermostat's accumulated heat, the cached forces the next step starts from, and the run's versioned
  configuration (`turbomace.pimd.PIMDConfig`: model fingerprint, beads, temperatures, timestep, masses, thermostat,
  seed, walkers, cadence).
- **Refused changes:** a restart refuses a configuration that would change the ensemble, the dynamics or the
  noise (for example another temperature, thermostat or model). The run length and output intervals may change.
- **Crash safety:** checkpoints are written atomically. A step directory is complete before `latest` points to
  it, so a crash leaves the previous checkpoint in force.
- **Truncated output:** a restart cuts every walker's log back to its size at the checkpoint, so rows written
  after the checkpoint are not repeated. `turbomace.pimd.read_log(checkpoint_dir, walker_id)` reads a whole log.
- **Same trajectory:** the noise is counter-based, so a restarted run follows the uninterrupted one. It is
  identical bit for bit when no neighbour list is involved, and agrees to rounding otherwise.

## Reproducibility and batching

- **Walker ids:** the random numbers depend only on `(seed, walker id, normal mode, atom, step)`. A walker therefore
  draws the same noise whether it runs alone or beside others, and whether its beads share one force call or are
  split into microbatches.
- **Batching:** splitting into microbatches leaves trajectories unchanged bit for bit. Running a walker beside
  others changes only the rounding of the normal-mode products.
- **Failures:** a walker whose energy or forces become non-finite stops at its last finite state and is marked
  `failed`; the other walkers continue.

## Accuracy checks

The tests check the following (see {doc}`../accuracy`):

- **Harmonic trap:** exact finite-`P` results for the bead variance, the potential and both kinetic estimators,
  the total energy, the centroid variance and the radius of gyration (P = 1, 4, 16, and an isotope).
- **Classical limit:** `P = 1` without a thermostat follows ASE's velocity Verlet to 1e-10, and `P = 1` with PILE
  gives the classical kinetic energy.
- **Timestep:** without a thermostat the fluctuation of `H_P` scales with `dt^2`.
- **i-PI:** statistical agreement for the same potential (harmonic trap, and a water molecule with MACE-OFF23
  small); i-PI is used as a black-box reference.
