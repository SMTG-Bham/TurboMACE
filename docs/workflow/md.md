# Molecular dynamics

`turbomace.md.md` runs molecular dynamics for many structures at once on the model's device: NVE, NVT with a Langevin, Bussi or Berendsen thermostat, or NpT with a thermostat and stochastic cell rescaling, optionally with constraints (fixed atoms, rigid bonds by RATTLE, ...). Like {doc}`relax`, it drives the engine directly, without torch-sim or ASE, and needs torch.

The dynamics is an ensemble object built from a thermostat and a barostat, each configured with its own arguments:

```python
import turbomace as tm
from turbomace.md import md, NVE, NVT, NPT, Langevin, Bussi, CRescale

model = tm.load("model.tmace", device="cuda", precision="fp32")
replicas = [atoms.copy() for _ in range(64)]                   # independent replicas of one structure
results = md(replicas, model, ensemble=NVT(Langevin(friction=0.01)), temperature=300, timestep=1.0, steps=10_000)
npt = md(replicas, model, ensemble=NPT(Bussi(tau=100), CRescale(pressure=0, compressibility=0.006, tau=500)))
for r in results:
    print(r.log["temperature"][-1], r.energy, r.atoms.get_velocities().shape)
```

Each result holds the final `ase.Atoms` with velocities and a `SinglePointCalculator` (final energy, forces and, for fully periodic structures, the potential stress), a `log` array, optional `trajectory` frames, `energy`, `failed` and `steps`. Results come back in input order; a single `ase.Atoms` (instead of a list) gives a single result. Positions are not wrapped into the cell.

## Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `ensemble` | `NVT(Langevin(friction=0.01))` | `NVE()`, `NVT(thermostat)` or `NPT(thermostat, barostat)` (see below) |
| `temperature` | `300` | Target temperature (K), one value or one per structure. It also sets the Maxwell-Boltzmann velocities of structures that carry none |
| `timestep` | `1.0` | Time step (fs) |
| `steps` | `1000` | Number of steps |
| `seed` | `0` | Seed of the initial velocities (per structure) and the thermostat noise (per batch) |
| `structure_ids` | `0 .. n-1` | Id of each structure's initial-velocity stream (`default_rng([seed, id])`); `MultiGPU.md` passes global ids so a structure gets the same velocities on any GPU |
| `fix_com` | `True` | Remove each structure's centre-of-mass momentum from the initial velocities and after every Langevin noise step; the temperature then counts `3n - 3` degrees of freedom |
| `skin` | `0.5` | Verlet skin (Å) of the neighbour list |
| `max_atoms` | auto | Atom budget of a batch. On CUDA it is estimated from free device memory and halved after an out-of-memory error; on the CPU it is 4096 |
| `max_systems` | unlimited | Cap on the structures in a batch (`1` runs them one at a time) |
| `log_interval` | `10` | Log every this many steps (and the first and last step) |
| `trajectory_interval` | `0` | Keep the positions every this many steps (`0`: none) |
| `callback` | | Called with an `MDFrame` (step, structure indices, energies, temperatures, pressures of one batch) at every log step; each call costs one host synchronisation |
| `return_stats` | `False` | Also return counters: steps, atom-steps, rebuilds, host syncs, batches, wall time |
| `noise` | `"auto"` | Thermostat random numbers: `"torch"` (one generator per batch), `"hash"` (counter-based: from the seed, the atom and the step, so independent of batching and of the number of GPUs) or `"auto"` (`"torch"`, and `"hash"` with `domains`) |
| `domains` | `None` | Run one structure over many GPUs (see below): `"auto"`, `(px, py, pz)` or a `turbomace.dd.Grid` |
| `gather` | `"auto"` | With `domains`: gather the final structure and trajectory frames on every rank (`"auto"`: up to 20 million atoms) |
| `checkpoint_dir`, `checkpoint_interval` | | With `domains`: checkpoint every `checkpoint_interval` steps and at the end (one file per rank, plus `ensemble.json` with `ensemble.to_dict()` and the components' per-system state); if the directory already holds a checkpoint the run resumes from it and runs to `steps` in total, so the same call can be repeated job after job. `turbomace.md.checkpoint_ensemble(dir)` returns the saved ensemble; resuming with a different one warns |
| `trajectory_dir` | | With `domains`: write the frames to one file per rank (`turbomace.dd.traj.read_frames` gathers them) instead of gathering them |
| `balance` | | With `domains`: balance the domains by work at the start and whenever the measured imbalance passes this threshold at a rebuild (e.g. `1.1`) |
| `constraints` | `"auto"` | Constraints and restraints (see below): `"auto"` converts each structure's `atoms.constraints`, `None`/`[]` uses none, a list applies to every structure, a list of lists gives one per structure |

Units are ASE's for the structures and results (Å, eV, amu; velocities in Å per ASE time unit, as `Atoms.get_velocities`). Structures that carry momenta keep their velocities (minus the centre-of-mass motion with `fix_com`); the others get Maxwell-Boltzmann velocities at their temperature, drawn from `seed` and their index (or `structure_ids`), so they do not depend on batching.

The `log` is a structured array with the fields `step`, `energy` (potential, eV), `kinetic` (eV), `temperature` (K) and `pressure` (GPa, including the kinetic term; NaN unless the structure is periodic in all three directions). The virial is computed only on log steps.

Batch limits (`max_atoms`, `max_systems`) must be positive integers or `None`.
`steps` and `trajectory_interval` must be nonnegative integers, and `log_interval`
must be a positive integer. Invalid values, including NaN and infinity, raise
`ValueError` before the simulation starts. The ensemble and component classes check their
own arguments when they are constructed (`ValueError` for a non-positive or non-finite time
constant, friction or compressibility, a non-finite pressure, a barostat in `NVT`, ...), and
`NPT` rejects a structure that is not periodic in all three directions. The strings of the
earlier API (`ensemble="nvt_langevin"`) raise `ValueError`; the keywords `friction`, `tau`,
`pressure`, `compressibility`, `tau_p` and `barostat` are gone (they are the classes' arguments).

## Ensembles, thermostats and barostats

| Class | Arguments (units) | Method |
| --- | --- | --- |
| `NVE()` | | velocity Verlet |
| `NVT(thermostat)` | | velocity Verlet with a thermostat |
| `NPT(thermostat, barostat)` | | velocity Verlet with a thermostat and a barostat; fully periodic structures |
| `Langevin(friction=0.01)` | friction (1/fs) | BAOAB Langevin dynamics |
| `Bussi(tau=100)` | time constant (fs) | stochastic velocity rescaling |
| `Berendsen(tau=100)` | coupling time (fs) | weak-coupling velocity scaling (not canonical: for equilibration) |
| `CRescale(pressure=0, compressibility=0.45, tau=1000, anisotropic=False)` | pressure (GPa), the barostat's estimate of the isothermal compressibility (1/GPa; water 0.45, solids about 0.005-0.03), time constant (fs) | stochastic cell rescaling, isotropic (the cell keeps its shape) or anisotropic (all cell lengths and angles fluctuate under the hydrostatic target). Any positive compressibility samples the right ensemble; with `tau` it sets how fast the volume relaxes |

Every class has a `repr` that is its constructor call and round-trips through `to_dict()` and
`turbomace.md.ensemble_from_dict`. The methods are written from the papers:

- **NVE**: velocity Verlet, Swope, Andersen, Berens and Wilson, J. Chem. Phys. 76, 637 (1982). It matches ASE's `VelocityVerlet` step for step.
- **Langevin**: the BAOAB splitting of Leimkuhler and Matthews, Appl. Math. Res. Express 2013, 34 (2013), with the exact Ornstein-Uhlenbeck step `v ← c₁ v + √((1 − c₁²) kT/m) ξ`, `c₁ = exp(−γ Δt)`.
- **Bussi**: velocity Verlet followed by stochastic velocity rescaling, Bussi, Donadio and Parrinello, J. Chem. Phys. 126, 014101 (2007), eq. A7. The chi-square variate is a sum of squared normals, so it is exact for any number of degrees of freedom.
- **Berendsen**: velocity Verlet followed by the weak-coupling rescaling `λ = √(1 + (Δt/τ)(T₀/T − 1))`, Berendsen, Postma, van Gunsteren, DiNola and Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11. The temperature relaxes to `T₀` with time constant `τ`, but the kinetic-energy fluctuations are suppressed, so it does not sample the canonical ensemble.

- **NpT** (`CRescale`): stochastic cell rescaling after the thermostat, isotropic: Bernetti and Bussi, J. Chem. Phys. 153, 114107 (2020), eq. 5, integrated with their Euler scheme: after each velocity Verlet step `ε = ln V` moves by `−(β_T/τ_P)(P₀ − P_int)Δt + √(2 kT β_T Δt/(V τ_P)) ξ` with `P_int = (2K − tr W)/(3V)` (W the engine's virial), positions and the cell scale by `exp(Δε/3)` and velocities by `exp(−Δε/3)`; forces are not recomputed after the volume change. The virial is computed every step. Fully periodic structures only. With `anisotropic=True` the cell matrix follows the fully anisotropic version, Del Tatto, Raiteri, Bernetti and Bussi, Appl. Sci. 12, 1139 (2022), eqs. 2.16 and 2.27-2.29: each step rescales the cell by `μ = I − (β_T/(3τ_P))[(P₀ − kT/V) I − P_int] Δt + √(2 β_T kT Δt/(3 V τ_P)) R` (P_int the pressure tensor from the kinetic tensor and the virial, R a matrix of standard normals), positions by μ and velocities by μ⁻¹. Rotations are removed by symmetrising μ (their Sec. 2.6), and the small rotation that products of symmetric steps still accumulate is undone after each step by rotating the whole system back to the input cell's orientation (polar decomposition).

The Langevin and Bussi kinetic energies follow the canonical (Gamma) distribution (`tests/test_md.py`). Both are coupling times, not instant temperature control: the kinetic energy relaxes to the target over `tau` (Bussi) or about `1/(2 friction)` (Langevin). Structures that are still releasing potential energy, such as rattled or strained starts relaxing towards a minimum, run hot by roughly the heating rate times that time until they settle (on strained, rattled 2–24 atom cells, Bussi with `tau=100` fs averaged 318 K over 0.5–1 ps and 301 K over 2–4 ps). Equilibrate before sampling, or use a shorter `tau` or a larger `friction` for the equilibration.

NpT check (MACE-OMAT-0 medium, SrTiO3, 135 atoms, 300 K, Bussi, `CRescale(compressibility=0.006, tau=500)`, 2 fs, 20 ps per seed with neighbour-list rebuilds under the changing cell): the mean pressure over six independent seeds is −0.12 ± 0.06 GPa for a 0 GPa target, and the lattice constant goes from 3.957 Å at 0 GPa to 3.879 Å at 10 GPa. The volume fluctuations sample the
ensemble: four 40 ps runs at 0 GPa (`tau=200`) give a compressibility from the fluctuations,
`var(V) / (<V> kT)`, of 0.00768/GPa, against 0.00749/GPa from the mean volumes at ±1 GPa (ratio 1.03), with a
mean pressure of −0.02 GPa. With `anisotropic=True` (same settings, four 40 ps runs) the fluctuation compressibility is 0.00722/GPa against 0.00755/GPa from the mean volumes at ±1 GPa (ratio 0.96), the mean pressure is −0.05 ± 0.02 GPa, and the cubic cell stays cubic on average (lengths within 0.5%, angles within 0.6° of 90°).

Pressure across neighbour-list rebuilds (E20, {doc}`validation`): the lists are reused under the changing cell by the strain-aware skin rule. Over 150 steps a reused list (`skin=0.5`, 6-7 builds) and one rebuilt every step (151 builds) give the same trajectory and pressure series to 1e-13 Å and 2e-15 eV/Å³ (`tests/qualification/test_q6_dynamics.py`), and over three 16 ps runs per setting on the real model above the mean pressures differ by 0.0004 GPa (isotropic) and 0.0002 GPa (anisotropic), against a seed-to-seed spread of 0.12 GPa.

## Constraints

`md(..., constraints=[...])` and `relax(..., constraints=[...])` take the same classes, from
`turbomace.constraints` (also exported by `turbomace.md` and `turbomace.relax`). Indices refer to each structure's
atoms; a list applies to every structure and a list of lists (one entry per structure, `None` for none) gives
structures of one batch different constraints. The default `constraints="auto"` converts each structure's ASE
constraints (`FixAtoms`, `FixCom`, `FixCartesian`, `FixedLine`, `FixedPlane`, `FixBondLength(s)`, `Hookean` to an
atom or a point with `rt`, `ExternalForce`, `FixSymmetry`, read through ASE's public `todict()`); any other ASE
constraint raises `ValueError` (pass `constraints=[]` to ignore them). Every class validates its arguments
(`ValueError`), has a `repr` that is its constructor call and round-trips through `to_dict()` /
`turbomace.constraints.Constraint.from_dict`.

| Class | Arguments (units) | Effect | Degrees of freedom removed |
| --- | --- | --- | --- |
| `FixAtoms(indices)` or `FixAtoms(mask=...)` | atom indices or a boolean per atom | forces and velocities zero, positions kept | 3 per atom |
| `FixCartesian(indices, mask=(True, True, True))` | `mask`: `True` = component fixed | those Cartesian components kept | 1 per fixed component |
| `FixedLine(indices, direction)` | direction (normalised) | each atom moves on the line through its start | 2 per atom |
| `FixedPlane(indices, direction)` | plane normal (normalised) | each atom moves in the plane through its start | 1 per atom |
| `FixCom()` | | centre of mass fixed (exact, every step) | 3 |
| `FixBondLengths(pairs, bondlengths=None, tolerance=1e-10, maxiter=500)` | lengths (Å; default: the starting ones), relative tolerance, sweeps | rigid bonds by RATTLE (e.g. rigid water: the pairs O-H, O-H, H-H) | 1 per pair |
| `Hookean(a1, a2, k, rt=0)` | `a2` an atom or a point (Å), `k` (eV/Å²), `rt` (Å) | restraint energy `k (d − rt)²/2` beyond `rt` | 0 |
| `ExternalForce(a1, a2, f_ext)` | `f_ext` (eV/Å; positive pulls apart) | energy `−f_ext d` | 0 |
| `FixSymmetry(symprec=0.01, adjust_positions=True, adjust_cell=True)` | `symprec` (Å) | relax only: keeps the space group (see {doc}`relax`) | |

The step is RATTLE, H. C. Andersen, J. Comput. Phys. 52, 24 (1983): after every drift the positions go back onto the
constraints (for bond lengths the SHAKE iteration of Ryckaert, Ciccotti and Berendsen, J. Comput. Phys. 23, 327
(1977), along the bond vectors of the previous positions with inverse-mass weights; for the linear constraints a
projection of the displacement) and the velocities take the same correction divided by the drift time (Andersen's
eqs. 2.4-2.9); after every force evaluation the forces are projected (restraint forces added first), and after the
second half kick and after every thermostat stage the velocities are projected onto the constraints' tangent space,
orthogonally in the mass metric (eqs. 2.10-2.12; for Langevin dynamics this is the noise step followed by the
projection, as in the geodesic BAOAB scheme of Leimkuhler and Matthews, Proc. R. Soc. A 472, 20160138 (2016)). The
SHAKE and velocity sweeps run colour by colour (no atom twice in a colour), which is the sequential sweep in
parallel; they check convergence every four sweeps (one host synchronisation each). Atoms fixed by `FixAtoms` take
part in bonds with zero inverse mass. When several constraint classes are present (a bond with one end in a
fixed plane, say), their projections are applied in turn until nothing changes (alternating projections, von
Neumann), which converges to the projection onto all of them; one class takes a single pass. This is
generic in `turbomace.md.stepper.MDStepper`: thermostats need not know about constraints.

The temperature, Bussi's and Berendsen's kinetic-energy targets and the Bussi chi-square variate use `3n` minus the
constrained degrees of freedom, minus 3 when `fix_com` acts. A structure anchored by a constraint (`FixAtoms`,
`FixCartesian`, `FixedLine`, `FixedPlane`, a `Hookean` spring to a point) has no free centre of mass, so `fix_com`
neither removes its centre-of-mass motion nor counts those 3 degrees of freedom; `FixCom` fixes it exactly. Initial
velocities are drawn as without constraints and then projected (the first steps start slightly below the
target). Restraint energies are part of the logged and returned potential energy; constraint and restraint forces
are not in the virial or the logged pressure.

Tests (`tests/test_constraints.py`, Lennard-Jones stand-in): bond lengths within 1e-9 (relative) at every step of NVE
with RATTLE (dimers and coupled triangles), `r_ij · v_ij = 0`, total energy conserved; fixed atoms do not move and the
centre of mass stays put; atoms stay on their lines and planes; Langevin and Bussi temperatures average the target
with the constrained count (a wrong count would read 23-35% low); restraint forces against finite differences of
their energy; a batch with a different constraint list per structure equals each structure run alone.

Not implemented (`NotImplementedError`): constraints with a barostat (`NPT`) and with `domains`; `FixSymmetry` in MD.
ASE's `FixInternals`, `FixScaled`, `FixSubsetCom`, `FixLinearTriatomic`, the parametric relations, `MirrorForce`,
`MirrorTorque` and `Hookean` to a plane have no equivalent.

## Adding a method

The driver runs one velocity-Verlet skeleton per step and calls the ensemble's components at named stages
(`turbomace.md.Stage`): `PRE_STEP` (before the first half kick), `AFTER_KICK`, `MID` (between two half drifts:
the drift is split only when a component acts there, as BAOAB's O step does), and `POST_STEP` (after the second
half kick; thermostat first, then barostat). A new thermostat or barostat is one subclass of
`turbomace.md.Thermostat` or `turbomace.md.Barostat` that declares its `stages` and constructor `params` and
implements `apply(state, stage)`; neither the single-GPU nor the multi-GPU driver changes. The state gives
per-atom tensors of this process (`pos`, `vel`, `forces`, `mass`, `system`, noise keys), per-system ones (`kt`,
`dof`, `cell`, `volume`, the virial `W` when `needs_virial`) and `state.sum`, which sums over the atoms of each
system on every rank. Per-run state is declared in `state_tags` (`"sys"` or `"atom"` rows, as the relax
optimisers' tags) and created by `init_state`, so requeued batches and migrating atoms carry it. `Berendsen` in
`turbomace/md/thermostats.py` is the smallest example:

```python
class Berendsen(Thermostat):
    stages = (Stage.POST_STEP,)
    params = ("tau",)

    def __init__(self, tau=100.0):
        self.tau = positive("tau", tau)

    def apply(self, st, stage):
        k = st.kinetic()                               # per system, summed over every rank
        ok = (st.dof > 0) & (k > 0)
        ratio = 0.5 * st.dof * st.kt / torch.where(ok, k, torch.ones_like(k))   # T0 / T
        lam = torch.sqrt((1 + (st.timestep / self.tau) * (ratio - 1)).clamp_min(0))
        st.vel.mul_(torch.where(ok, lam, torch.ones_like(lam))[st.system][:, None])
```

## Batching

Every structure runs the same number of steps, so a batch never changes while it runs. Structures wait in a queue; a batch is filled up to `max_atoms` (and `max_systems`) in input order, runs to the end, and the next one starts. Small structures are therefore evaluated many at a time, and large ones fill the device on their own.

Each step evaluates the whole batch in one engine call and reads one small status tensor from the device: whether the neighbour list must be rebuilt, and whether the previous evaluation produced a non-finite energy or force. That is the only host synchronisation of a step; logs and trajectory frames are copied to the host asynchronously.

A structure whose energy or forces become non-finite is returned as `failed`, with its input geometry; the other structures of its batch go on from their last step. On CUDA, an out-of-memory error halves the atom budget and continues the batch's structures from their last completed step in smaller batches; a single structure that does not fit on its own is returned as `failed`.

Velocity Verlet does not depend on the batching: a structure's NVE trajectory is the same alone or in any batch. By default the thermostat noise comes from one random generator per batch, so a Langevin or Bussi trajectory depends on how the structures were batched (its statistics do not); with `noise="hash"` it does not.

## Many GPUs

`md(structure, model, ..., domains="auto")` runs one large structure over the ranks of a `torch.distributed` job,
one GPU per rank, with {doc}`compute`'s `turbomace.dd` underneath: the structure is split over a grid of domains,
each rank integrates its atoms, and ghost features are exchanged per layer. Every rank calls `md` with the same
arguments and gets the same result:

```python
from turbomace import load
from turbomace.domain import init_from_slurm
from turbomace.md import NVT, Langevin, md

rank, size, device = init_from_slurm()             # srun: one task per GPU
model = load("model.tmace", device=device, precision="fp32")
r = md(atoms, model, ensemble=NVT(Langevin()), temperature=300, timestep=2.0, steps=100_000, domains="auto")
```

The step is the same code as above (`turbomace.md.stepper.MDStepper`, NpT included: the grid's cell follows the
barostat, the domains keep their fractional bounds, and neighbour lists are rebuilt by the strain-aware skin rule),
with the per-structure sums (kinetic energy, centre-of-mass momentum, the Bussi chi-square variate, the kinetic
tensor) reduced over the ranks. Initial velocities come from the structure's
single-GPU stream and the thermostat noise is counter-based (`noise="hash"`, the default here), so a trajectory
does not depend on the number of GPUs: `md(atoms, model, noise="hash")` on one GPU gives the same trajectory to
rounding (`tests/test_md_domains.py`: NVE, Langevin, Bussi, Berendsen and NpT, eight ranks against one GPU, positions within
1e-8 Å after 30 steps with rebuilds and migration). Results come back in the same form (`MDResult`, `log`,
`trajectory`), gathered on every rank; `result.domain` is this rank's `DomainSystem`. For systems too large to
replicate, pass a `turbomace.dd.DistributedAtoms` instead of an `ase.Atoms`, `gather=False` (`result.atoms` is
then `None`) and `trajectory_dir` for per-rank trajectory files. Long runs checkpoint and resume through the same
call (`checkpoint_dir`, `checkpoint_interval`: a chain of jobs repeats one command), and `balance` moves the
domain boundaries by measured work. `domains` needs a fully periodic structure, a positive `skin` and one
structure per call: batches of structures go to `turbomace.MultiGPU`.

## Neighbour lists

The driver uses TurboMACE's own lists, as the relaxer does: the GPU cell list ({func}`turbomace.neighbors.cuda_neighbor_list`) on CUDA, the native list once per structure on the CPU. Lists are built at `r_max + skin` and reused while no pair can have entered the cutoff; a reused list gives the same trajectory as rebuilding every step.

## Benchmarks

`bench/compare_md.py` compares speed and accuracy with torch-sim's `integrate` (driving `TorchSimModel`) and ASE's MD classes (driving `TurboMACECalculator`); `bench/sweep_md.py` measures speed against structure size, also against mace-torch. See {doc}`performance` and `bench/README.md`.
