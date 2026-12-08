# Path-integral MD

`turbomace.pimd.pimd` adds nuclear quantum effects (zero-point motion, tunnelling-like delocalisation, isotope
effects) to MD with any TurboMACE model. Each atom becomes a ring polymer of `P` beads joined by harmonic springs.
Sampling the ring polymers at temperature `T` gives the quantum canonical ensemble of the nuclei, exact as `P`
grows. Every bead of every structure is one system of the engine's batched force call, so the model's batching,
tiling and GPU memory management carry over unchanged. Many walkers (independent structures, replicas or
umbrella windows) run together on one device. Independent walkers and windows can also run across CUDA devices
with {doc}`multi-gpu`. The {doc}`issue inventory <../development/pimd-handover-wip>` records verification by method.

```python
import turbomace as tm
from ase.build import molecule
from turbomace.pimd import pimd, PILE

model = tm.load("MACE-OFF23_small.tmace", device="cuda")
water = molecule("H2O")

classical = pimd(water, model, beads=1, temperature=300, timestep=0.5, steps=20000, thermostat=PILE(tau=100))
quantum = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000, thermostat=PILE(tau=100))
print(classical.mean("kinetic_cv", discard=500))   # (mean, standard error, statistical inefficiency), eV
print(quantum.mean("kinetic_cv", discard=500))     # well above 3N kT/2: zero-point motion; discard: fs
```

Every walker returns a {class}`~turbomace.pimd.PIMDResult`, in input order (one result for a single `ase.Atoms`):

| Attribute | Meaning |
| --- | --- |
| `atoms` | The input structure at the final centroid positions, with the masses used and the centroid momenta; `atoms.calc` is `None` (see Conventions). A failed walker returns its input geometry |
| `energy` | Final potential energy estimator in eV, also logged as `potential`. The mean uses even beads for Suzuki–Chin and all beads otherwise. A failed walker returns NaN |
| `beads`, `bead_momenta` | Final bead positions and momenta `(P, N, 3)`; the paths are continuous, never wrapped bead by bead. For a failed walker, the positions at which the model returned the non-finite value |
| `log` | One row per log step (below); with a checkpoint directory, the whole run across restarts |
| `trajectory`, `trajectory_steps` | Centroids `(frames, N, 3)`, or every bead `(frames, P, N, 3)` with `beads_in_trajectory=True`; `None` without frames, like the per-frame arrays below. With a checkpoint directory, the whole run's frames across restarts, read from disk |
| `rgyr` | Radius of gyration of every atom's ring polymer `(frames, N)` (Å), at the trajectory frames |
| `kinetic_cv_atoms` | Centroid-virial kinetic energy of every atom `(frames, N)` (eV), at the trajectory frames; each row sums to the log's `kinetic_cv` at that step |
| `exchanges` | With replica exchange: `(attempts, accepted)` of the swaps with the next walker up the group, across restarts. `None` otherwise |
| `trajectory_cells` | With a barostat: the cell `(frames, 3, 3)` at the trajectory frames; `atoms` then has the final cell. `None` otherwise |
| `kinetic_cv_tensors` | With `kinetic_cv_tensors=True`: the centroid-virial kinetic-energy tensor of every atom `(frames, N, 3, 3)` (eV, symmetric), at the trajectory frames; its trace is `kinetic_cv_atoms` (below, "Kinetic-energy tensors"). `None` otherwise |
| `centroid_dipole` | For polar models, bead-averaged total dipole in e Å at each trajectory frame on the continuous polarization branch. Suzuki–Chin uses the even beads |
| `centroid_momenta` | Centroid momenta `(frames, N, 3)` (ASE units) at the trajectory frames; the centroid velocity is `centroid_momenta / mass` |
| `centroid_forces` | Bead average of the potential's forces `(frames, N, 3)` (eV/Å, no bias) at the trajectory frames |
| `steps`, `failed` | Steps completed; whether a non-finite energy or force, or a runaway force above 1e4 eV/A, stopped this walker (the others continue) |
| `config` | The run's configuration record (versioned; see Checkpoints) |
| `mean(field, discard, reweight=None, temperature=None)` | Mean of a log field over the rows at times of at least `discard` fs, with its correlation-aware standard error; `turbomace.pimd.replica_mean(results, field, discard)` combines replica walkers. `reweight="ti"`: the Takahashi-Imada estimator (below) |

## Main options

| Argument | Default | Meaning |
| --- | --- | --- |
| `beads` | (required) | `P`, the same for all walkers of a call; `1` is classical dynamics |
| `device`, `precision`, `radial`, `spline_tol`, `dispersion`, `elements`, `spline_mem_budget`, `num_threads`, `head` | `None` | Options of `turbomace.load` for a model given as a `.tmace` path (CPU fp64 by default, fp32 on Metal); with a loaded model they must match it (`ValueError`), and with another potential any of them raises (#474) |
| `temperature` | `300` | Physical temperature (K), one value or one per walker |
| `timestep` | `0.5` | Time step (fs) |
| `steps` | `1000` | Total steps (a restart continues up to this step) |
| `thermostat` | `PILE(tau=100)` | PILE-L with a centroid relaxation time `tau` (fs), `PILE(tau, centroid="global")` for PILE-G (below), a fitted {doc}`PIGLET thermostat <piglet>` for static sampling, or `None` for constant `H_P` |
| `masses` | `None` | Isotope masses: `{"H": 2.014}` (by symbol or atomic number; every element must occur in some walker), one array per walker (one array for a single `Atoms`), or `None` for `atoms.get_masses()` |
| `free_ring` | `"exact"` | The free ring-polymer step: `"exact"` or `"cayley"` (below) |
| `splitting` | `"obabo"` | The order of a step: `"obabo"` or `"bcocb"` (below; with `"cayley"`, the choice for timesteps above 0.25 fs) |
| `contraction` | `None` | Evaluate a smooth correction on fewer beads with `Contraction(full, beads=P2)` (below) |
| `path_integral`, `omega_max` | `"trotter"`, `None` | The ring-polymer springs: Trotter, or `"eco"` with the highest vibrational wavenumber `omega_max` (cm^-1) to fit up to (below, "Economised path integrals"). Use `"suzuki-chin"` and an even bead count for the {doc}`fourth-order action <suzuki-chin>` |
| `init` | `"classical"` | `"classical"` starts every bead at the input positions; `"free"` draws the internal modes from the free ring polymer |
| `initial_beads` | `None` | One `(P, N, 3)` array of bead positions per walker to start from (replaces `init`); the momenta are drawn fresh at `P T`. Used by `rpmd` |
| `freeze_centroid` | `None` | One boolean `(N, 3)` mask per walker: those centroid coordinates stay fixed (their centroid momentum is removed); for dividing surfaces and centroid free-energy profiles |
| `constrain_centroid` | `None` | A pair `(cv, at)`: the collective variable `cv` (`CartesianCV`, `DistanceCV`) of every walker's centroid stays at `at` (one value or one per walker) by RATTLE on the centroid; isolated structures, not with `freeze_centroid` (see "RPMD rate constants") |
| `seed` | `0` | Seed of the initial momenta and the thermostat noise |
| `log_interval`, `trajectory_interval` | `10`, `0` | Log every this many steps (at least 1; the first and last steps are always logged); keep frames every this many steps (`0`: none) |
| `beads_in_trajectory` | `False` | Keep every bead in the frames instead of the centroids |
| `kinetic_cv_tensors` | `False` | Also keep every atom's centroid-virial kinetic-energy tensor in the frames (needs `trajectory_interval`) |
| `log_stress` | `False` | Also log the centroid-virial pressure and stress tensor of fully periodic walkers (GPa; below, "Pressure and stress") |
| `hma` | `None` | Collect harmonically mapped energy and heat-capacity estimates for a fixed-cell crystal. See {doc}`crystal-free-energy` |
| `barostat` | `None` | `CentroidBarostat(pressure, compressibility, tau)`: isotropic constant pressure (below, "Constant pressure") |
| `exchange` | `None` | `ReplicaExchange(interval, groups)`: swaps between walkers on a temperature ladder or between umbrella windows (below, "Replica exchange") |
| `checkpoint_dir`, `checkpoint_interval`, `keep` | `None`, `0`, `1` | Checkpoints, per-walker logs and frame files (below) |
| `callback` | `None` | Called with a `PIMDFrame` (step, input indices, structure ids, log rows, centroids) at every log step, as `md`'s |
| `return_stats` | `False` | Also return `PIMDStats`: steps, rebuilds, host syncs, speculative chunks and replays, and stage times |
| `structure_ids` | `0 .. W-1` | Stable ids, as in `md`: the noise of a walker depends on its id, not on its position in the call |
| `skin`, `max_atoms` | `1.0`, all | Verlet skin (Å; twice `md`'s large-call skin, since beads move about `sqrt(P)` times faster than atoms; `"auto"` also gives 1.0); atoms per force call (default: every bead of every walker in one call, which the engine tiles if needed; an out-of-memory error halves it) |
| `bias` | `None` | A centroid bias: `PlumedBias([...])` or `DistanceRestraint(...)` (below) |

Units follow ASE (Å, eV, amu; bead momenta in ASE's momentum unit), with timesteps, relaxation times and
equilibration (`discard`) in fs.
Structures must be isolated (no periodic direction) or fully periodic. The cell is fixed unless a barostat is given
(below, "Constant pressure"). Of ASE's constraints,
`FixAtoms`, `FixCartesian` and `FixCom` are supported (below, "Fixed atoms" and "Fixed centre of mass"); any other
raises `NotImplementedError`
(remove it with `atoms.set_constraint()`). Input momenta are ignored, with a `TurboMACEWarning` when any structure carries
non-zero momenta: the bead momenta are drawn at `P T` from the seed, because classical momenta say nothing about
the internal modes. Continue a path-integral run from its `checkpoint_dir` instead. Models may run on
the CPU, CUDA or Metal (below). A HIP model
raises `NotImplementedError` until path-integral runs are qualified on AMD (#269). Dispersion-corrected
models (D3, D4 with `atoms.info["total_charge"]`) work where the backend supports dispersion: every bead gets its
walker's cell, periodicity and charge. Polar models also receive the walker’s spin multiplicity and external field.
Each bead has its own electrostatic sum. Its atomic charges and dipoles are available on `BeadForces`.
At trajectory frames, `result.centroid_dipole` gives the bead average of the total dipole in e Å, evaluated
on continuous bead coordinates. For a charged system the chosen origin matters.

### Walkers on several CUDA devices

Pass a `turbomace.MultiGPU` pool to `pimd` or `umbrella`, or call `pool.pimd(structures, beads=32, ...)`.
Whole independent walkers and their PLUMED inputs are assigned to devices by bead-atom count. Structure IDs
keep their noise streams. Checkpoints live under `checkpoint_dir/cuda_N`, and a restart checks the original
assignment. A callback receives global walker indices from the worker threads. With `return_stats=True`
the second return value maps each device to its counters and timings. Replica exchange across a split, and
custom shared bias objects, require a single-device run. On two A100s, eight 64-water walkers at 32 beads run
1.91 times as fast as on one ({doc}`multi-gpu`).

### Metal models

A model loaded with `device="metal", precision="fp32"` evaluates the bead forces in float32 on the Apple GPU,
while the ring-polymer state, the integrator, the thermostat and the biases stay in float64 on the CPU (the
model reads and writes the host arrays through unified memory). `pimd`, `bead_energies` and the drivers built
on them (`rpmd`, `isotope_fep`, `rpmd_rate`, `umbrella`) accept such a model. Microbatches, shared centroid lists (`TM_PIMD_CENTROID=1`),
biases and checkpoints work as on the CPU, and Metal runs are deterministic: a rerun or a restart gives the same
trajectory bit for bit. Over 20 steps of a crystal and a molecule (P = 4), Metal beads stay within 3e-9 Å and the
potential within 2e-7 eV of the CPU fp64 run. Limits:

- the Metal model's own limits apply: fp32 and spline radial functions only, and dispersion as
  {doc}`dispersion` documents it;
- an out-of-memory error is not retried with smaller microbatches (only CUDA does that): set `max_atoms` for
  calls that do not fit;
- the half steps run eagerly, without CUDA graphs or speculative chunks (`TM_PIMD_SYNC` defaults to 1, as on the CPU);
- a checkpoint records the model's device and precision, so a run started on the CPU or CUDA cannot be continued
  with a Metal model (or the reverse): the restart raises `ValueError`. Start a new `checkpoint_dir`, with
  `initial_beads` from the last frame if needed.

### Cost of all-bead dispersion

Dispersion costs most of a step when evaluated on every bead (#137). Ring-polymer beads move about
`sqrt(P)` times faster than atoms, so the dispersion neighbour list (`Dispersion(skin=0.5)` by default) is rebuilt
often. Each rebuild enumerates the periodic images out to the dispersion cutoff (60 bohr for D3), so a small cell
costs more per rebuild than a large one. Give the dispersion a larger skin in path-integral runs:

```python
model = tm.load("model.tmace", device="cuda", dispersion=tm.Dispersion(model="d3", method="pbe", skin=2.0))
```

At P = 32 (MACE-OFF23 small, fp32, A100) D3 then costs 16 instead of 47 ms per step on 32 waters, 16 instead of 24 on
64 waters and 36 instead of 57 on a 768-atom benzene crystal. Without dispersion the step takes 3.9, 4.8 and 14 ms
(`bench/pimd_dispersion.py`, `bench/baselines/pimd-a100-80gb-2026-11-16/pimd-dispersion-skin.json`). D4 costs 0.6-3.2 s
per step at the default skin.

### Ring-polymer contraction of dispersion

Evaluate a short-range model on all beads and a slowly varying correction on fewer beads.
Load the full potential on the same device. For example, the following evaluates D3 at the centroid.

```python
from turbomace.pimd.forces import Contraction

base = tm.load("model.tmace", device="cuda")
full = tm.load("model.tmace", device="cuda", dispersion=tm.Dispersion(model="d3", method="pbe", skin=2.0))
result = pimd(atoms, base, beads=32, contraction=Contraction(full, beads=1))
```

The lowest normal modes give the contracted coordinates. TurboMACE evaluates the difference between the full and
base potentials there and distributes its forces over the original beads using the gradient of the contracted
energy. Choosing as many contracted beads as original beads runs the full model directly. This implementation
supports fixed-cell dynamics.

For 32 water molecules with 32 beads, the archived A100 run took 66.8 ms/step with D3 on every bead, 19.6 ms
with four contracted beads and 12.5 ms with one. The separately averaged potential and centroid-virial kinetic energies agreed within
the reported sampling uncertainties. A paired RTX 4080 SUPER comparison on four 1 ps walkers resolved
increases of 0.246 ± 0.024 and 0.308 ± 0.063 meV per molecule in centroid-virial kinetic energy with
four and one D3 beads respectively (95% intervals). The corresponding potentials agreed within the
paired uncertainty. The largest RMS change among the three intermolecular RDFs was 0.0063.
Run `python -m bench.pimd contraction --summarize bench/baselines/pimd-rtx4080s-2026-11-20/water-contraction.json`
to calculate the speedups and the paired mean and standard error for each energy and RDF bin from the archived
walkers. New equilibrium runs that include the `full` case save these comparisons under `case_minus_full`.

A fixed-path comparison measures the direct change in forces and estimators at identical
coordinates. Three new 32-water paths used 40 classical preparation steps and eight base-model
PIMD steps, starting with coincident beads. Their final RMS bead spreads were 0.094–0.099 Å.
The table gives per-path ranges relative to all 32 D3 beads.

| D3 beads | Potential change (meV/molecule) | Centroid-virial kinetic change (meV/molecule) | Force component RMS change (meV/Å) |
|---:|---:|---:|---:|
| 8 | +0.067 to +0.081 | +0.111 to +0.157 | 3.13–3.98 |
| 16 | +0.036 to +0.039 | +0.069 to +0.072 | 2.45–2.71 |

Sixteen beads reduce all three discrepancies on each path. Establishing the equilibrium
energy and RDF differences requires trajectories sampled separately with each Hamiltonian.
An A100 equilibrium comparison of eight paired 2 ps walkers did this (#137). With 16 D3 beads the
centroid-virial kinetic energy changed by +0.085 ± 0.095 and the potential by −1.31 ± 1.75 meV per
molecule (95% intervals), both consistent with zero. The intermolecular RDFs agreed bin by bin after
a Bonferroni adjustment, and the step was 1.77 times as fast. With four D3 beads the kinetic-energy
increase, +0.141 ± 0.138 meV per molecule, was again just resolved, at 4.27 times the speed. The
results are archived in `bench/baselines/pimd-water-contraction-a100-2026-11-27/`. Eight D3 beads, paired with the same
full-D3 walkers, gave +0.101 ± 0.100 meV per molecule in K_cv and +1.17 ± 2.13 in the potential, with no RDF bin
resolved after the Bonferroni adjustment, at 3.18 times the speed
(`bench/baselines/pimd-water-contraction-a100-2026-11-29/`). From 4 to 16 contracted beads the kinetic energy rises by
about 0.1 meV per molecule (0.03%), less than a twentieth of the 2.3 meV by which 64 Trotter beads still fall short of
128 in this box.
The following command reproduces the fixed-path screen with CPU fp32 MACE-OFF23 small.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.pimd contraction \
  --device cpu --fixed-paths --cases 8 16 --walkers 3 --steps 8 --box-equilibration 40 \
  --max-atoms 384 --output fixed-paths.json
```

### Shared centroid neighbour lists

Set `TM_PIMD_CENTROID=1` before starting a run to search for candidate pairs once per walker and replicate
them across its beads. If the largest bead distance from its centroid is `s`, the search radius is
`r_max + skin + 2*s`. The triangle inequality guarantees that every pair within the ordinary Verlet radius
of every bead is included. The existing displacement check still covers both centroid motion and growing
bead spread; the model ignores the additional pairs outside its cutoff. Microbatches, periodic image shifts
and CUDA allocation retries use the same candidates.

This option can shorten rebuilds, but retaining additional pairs can increase force time and memory.
Per-bead searches remain the default. Compare complete runs with `python -m bench.pimd --neighbor-list bead`
and `--neighbor-list centroid` using the same model, bead count and skin. Shared searches fall back to the
per-bead path for one bead, when `s > (r_max + skin)/4`, for at least `2^20` bead atoms, for regenerated
graphs, or when coincident centroids prevent a search even though the beads themselves are valid.

### Fixed atoms

ASE's `FixAtoms` and `FixCartesian` in `atoms.constraints` fix atoms or Cartesian components (#527), for example
the bottom layers of a slab with hydrogen on its surface. A fixed coordinate is classical and immobile: every bead
stays at its input position, with zero momentum. The thermostat draws its noise and discards it, so the free atoms'
noise, which is keyed by atom, does not depend on the fixed ones. The estimators count only the free coordinates.
`kinetic_cv`, `kinetic_prim` and `temperature` count `kB T/2` per free coordinate, and a fixed atom has no
kinetic energy, no bead spread and no Takahashi-Imada term. `rgyr` averages over the atoms with a free coordinate.
`kinetic_cv_tensors` have zero rows and columns for fixed components. The potential includes the fixed atoms.

```python
from ase.build import add_adsorbate, fcc100
from ase.constraints import FixAtoms

slab = fcc100("Cu", size=(3, 3, 4), vacuum=8.0)
add_adsorbate(slab, "H", 1.0, "hollow")
slab.pbc = True
slab.set_constraint(FixAtoms(mask=slab.get_tags() > 2))   # the two bottom layers
res = pimd(slab, model, beads=16, temperature=300, timestep=0.25, steps=4000, trajectory_interval=10)
```

- **Combines with:** Trotter and Eco springs, both splittings and free-ring steps, `freeze_centroid`, centroid
  biases, contraction, `kinetic_cv_tensors`, `rpmd` (the fixed atoms stay at rest), and `isotope_free_energy` and
  `isotope_fep`, whose classical part `delta_f_classical` counts `kB T/2` per free component (a fixed atom's mass
  does not matter).
- **Refused:** `constrain_centroid`, `rpmd_rate`, `FixCom` and `mean(..., reweight="ti")` with fixed atoms, and
  other constraints (`FixBondLengths`, `FixInternals`, ...). `initial_beads` must keep fixed coordinates at their
  input positions.
- **Restarts:** the configuration records the fixed coordinates, and a restart refuses others.
- **Checked:** in a harmonic trap with whole atoms and one component fixed, the free coordinates give the exact
  finite-P values of the free subsystem (`kinetic_cv`, `kinetic_prim`, the potential less the fixed atoms'
  constant, the temperature, and per-atom kinetic energies of 3, 2 and 0 components). Fixed beads never move, for
  every splitting and with Eco springs. Without a thermostat `H_P` is conserved to second order in the timestep.
  The free atoms follow the same trajectory, to rounding, with or without fixed atoms appended, and restarts
  continue bit for bit. Mass TI and FEP give the exact substitution free energy of the free components.
  `examples/pimd/slab_hydrogen.py` runs a Cu(100) slab with hydrogen and its bottom layers fixed.

### Fixed centre of mass

ASE's `FixCom` in `atoms.constraints` fixes the walker's centroid centre of mass (#527), as `FixCom` does in
`turbomace.md`: after every kick and thermostat step, and in the initial momenta, the walker's total centroid
momentum is removed, `m_i/M` of it from every bead of atom `i`. Every bead of an atom gets the same shift, so the
internal modes, and with them the centre of mass's own ring-polymer spread, are untouched. In the thermostat step
the removal comes before the step's heat is counted, so `conserved` stays exact. Only the centroid is fixed: it stays
at its input centre of mass to rounding. Walkers exchanging paths must share the same fixed centre of mass.

The estimators then describe the motion relative to the centre of mass. `kinetic_cv` and `kinetic_prim` lose the
centre of mass's `(3/2) kB T`, and each atom's `kinetic_cv_atoms` its mass share `(3/2) kB T m_i/M` (and its
`kinetic_cv_tensors` `(kB T/2) m_i/M` on the diagonal). `temperature` counts three fewer bead momenta. The
centroid-virial pressure of `log_stress` uses the same kinetic tensor, so a molecule alone in a box has none.

```python
from ase.constraints import FixCom

liquid.set_constraint(FixCom())
res = pimd(liquid, model, beads=16, temperature=300, timestep=0.25, steps=4000,
           thermostat=PILE(tau=100, centroid="global"))
```

- **Combines with:** Trotter and Eco springs, both splittings, PILE-L and PILE-G (which then rescales three fewer
  centroid degrees of freedom), centroid biases, contraction, `log_stress`, `kinetic_cv_tensors`, `rpmd`, and
  replica exchange when every walker has `FixCom`. Walkers with and without it can share a run.
  A centroid bias's total force on the walker is removed with the rest, so a bias that pulls the whole walker
  (one atom towards a point) is partly cancelled.
- **Refused:** `FixCom` on a single atom, with fixed atoms (`FixAtoms`, `FixCartesian`) on the same walker, with a
  barostat, `freeze_centroid` or `constrain_centroid`, on some walkers of a replica exchange only, and in
  `isotope_free_energy`, `isotope_fep`, `quantum_excess_free_energy`, `rpmd_rate`, `kinetic_isotope_effect` and
  `mean(..., reweight="ti")`.
- **Restarts:** the configuration records which walkers have it, and a restart refuses a change.
- **Checked:** H-D pairs joined by a harmonic spring (P = 8, 300 K) separate into a free centre of mass and a
  relative oscillator of the reduced mass. With `FixCom` the potential, `kinetic_cv`, `kinetic_prim` and the
  temperature are the relative oscillator's exact finite-P values within errors, under PILE-L with OBABO and Trotter
  or Eco springs, and PILE-G with BCOCB. Each atom's kinetic energy is the share `m_j/M` of the relative one (the
  other atom's mass) and the trace of its tensor, and the centroid centre of mass stays put to 1e-12 A, also with a
  bias, contraction, `rpmd` and replica exchange. Without `FixCom` `kinetic_cv` is higher by `(3/2) kB T`. One pair
  in a periodic box has zero centroid-virial pressure within errors; the centre of mass's share would add the
  `kB T / V` of a free molecule. Without a thermostat `H_P` is conserved, a walker without `FixCom` gives the same
  bits beside one with it, and restarts and speculative chunks give the single-step bits.
Changing the neighbour strategy can change floating-point summation order; it does not change the potential.

## Conventions

`pimd` and its drivers follow `turbomace.md.MD` where both have the same thing to say (#95):

- **Ids:** `structure_ids`, as in `md` and `MultiGPU.md`.
- **Method selection:** `pimd` takes `thermostat=PILE(...)`, a {doc}`fitted PIGLET thermostat <piglet>` or `None` (constant `H_P`), and a restart refuses a
  different one through the thermostat's record in the configuration. PILE acts on the normal modes, not on atom
  velocities, so it is not one of `md`'s `Ensemble`/`Thermostat` components. `rpmd` chooses its dynamics with a
  string, `method="rpmd"` or `"trpmd"`, like `md`'s `noise="auto"`.
- **Results:** a `PIMDResult` has `energy` like `MDResult`, `None` for a trajectory without frames, and the input
  geometry for a failed walker. `atoms.calc` stays `None`: the model is evaluated at the beads, never at the
  centroid, so a calculator on the centroid geometry would report an energy that was not computed there.
- **Equilibration:** `discard` is a time in fs everywhere (`PIMDResult.mean`, `umbrella_pmf`,
  `isotope_free_energy`, `rpmd_rate`). The array helper `mean_and_error(x, skip)` counts samples instead.
- **Temperatures:** in K everywhere, including `turbomace.pimd.analysis.wham`.
- **Logging:** `log_interval` is at least 1, as in `md`; the first and last steps are always logged.
- **Seeds:** the multi-stage drivers (`rpmd`, `rpmd_rate`) give their later stages seeds hashed from `seed`
  (`turbomace.pimd.noise.stage_seed`), so calls with seeds `s` and `s + 1` share no noise.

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

`free_ring="cayley"` (Korol, Bou-Rabee and Miller 2019) replaces the exact rotation of each internal mode by its
Cayley transform. That is still an exact rotation of the same oscillator, but by `2 atan(omega_k dt/2)`, which
stays below a half turn for every mode, so the conserved quantity is unchanged and the splitting cannot resonate.
For water (MACE-OFF23 small, P = 32, 300 K) the exact step diverges at 1.25 fs with PILE and at 1.0 fs at
constant `H_P`, where the Cayley step stays stable, and its timestep bias is smaller at every timestep. That bias
comes from the physical O-H stretch, though, and is still 9% in `K_cv` at 1.0 fs with the default splitting.

`splitting="bcocb"` reorders a thermostatted step as B(dt/2) C(dt/2) O(dt) C(dt/2) B(dt/2), with C the free
ring-polymer step over half a step (BAOAB-like; Korol, Bou-Rabee and Miller 2019, Rosa-Raices et al. 2021). Its
configurational averages carry much less timestep error. Water molecule, P = 32, Cayley step, `K_cv` against exact
OBABO at 0.25 fs (`examples/pimd/cayley_bcocb_water.py`):

| dt (fs) | OBABO | BCOCB |
| --- | --- | --- |
| 0.5 | +1.6% | -0.1% (within errors) |
| 0.75 | +4.2% | +0.2% (within errors) |
| 1.0 | +8.7% | +0.7% |
| 1.25 (the exact step diverges) | +14.7% | +1.6% |

So `free_ring="cayley", splitting="bcocb"` runs water at three times the timestep with no measurable bias, and at
five times within 2%. Momentum-dependent estimators (the primitive kinetic energy) are better with OBABO, and RPMD
and TRPMD dynamics do not depend on the splitting (no O step, or the internal modes only). The defaults stay
`"exact"` and `"obabo"`, so existing runs are unchanged.

### PILE-G

`PILE(tau, centroid="global")` is PILE-G (Ceriotti et al. 2010, #530): the internal modes keep their Langevin
thermostats, and each walker's centroid momenta are rescaled together by stochastic velocity rescaling (Bussi,
Donadio and Parrinello 2007) with relaxation time `tau`. The centroid kinetic energy stays canonical and the static
averages are PILE-L's, but each atom's centroid velocity is disturbed far less, so diffusion and other dynamics of
the sampling run stay closer to the unthermostatted ones:

```python
res = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000,
           thermostat=PILE(tau=100, centroid="global"))
```

- **Degrees of freedom:** the rescaled kinetic energy counts each walker's free centroid coordinates: three per
  atom, less fixed components (`FixAtoms`, `FixCartesian`) and `freeze_centroid` coordinates, and less three with
  `FixCom`.
- **Noise:** the rescaling's normal and chi-square variate come from the centroid mode's counter-based normals of the
  same O step (the ones PILE-L would use), so a walker's trajectory does not depend on the batch, and restarts
  continue bit for bit. The rescaling's energy goes into the heat and so into `conserved`.
- **Limits:** `tau=None` is `PILE(tau=None)` exactly. `constrain_centroid` is refused with it.
- **Checked:** in a harmonic trap (P = 8, `tau` = 10 fs) the centroid kinetic energy has the canonical mean and
  variance of its 24 coordinates and the kinetic and potential energies are exact. For free particles the centroid
  velocity autocorrelation keeps more than 80% of its value after two relaxation times (PILE-L: about `exp(-2)`).
  Fixed atoms and frozen coordinates are left out of the count. A huge `tau` follows `PILE(tau=None)`. In LJ liquid
  argon (108 atoms, 110 K, P = 4, `tau` = 50 fs) the centroid diffusion coefficient is 32.8 +- 1.8 x 1e-5 A^2/fs
  under PILE-G and 4.1 +- 0.1 under PILE-L, against 36.2 +- 2.1 without a centroid thermostat (slow test).

### Economised path integrals

`path_integral="eco"` replaces the Trotter spring frequencies by the economised (Eco) ones of Zeng and
Manolopoulos, J. Chem. Phys. 165, 134104 (2026) ([arXiv 2607.06414](https://arxiv.org/abs/2607.06414)).

```python
res = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000,
           path_integral="eco", omega_max=4000.0)
```

- **What changes:** only the springs. Any spring matrix that is a symmetric circulant with a zero centroid
  eigenvalue has the Trotter normal modes and keeps the Trotter estimators (the centroid virial, bead averages,
  RDFs from the beads), so its `floor(P/2)` internal-mode frequencies are free. Eco fits them to the exact radius
  of gyration of harmonic ring polymers with physical frequencies up to `omega_max`. `H_P` becomes
  `sum_s [p^2/2m + V(q_s)] + sum_k m omega_k^2/2 |Q_k|^2` with the fitted `omega_k`, used by the free ring-polymer
  step, PILE (`gamma_k = 2 lambda omega_k`), `init="free"`, the spring energy and the primitive kinetic energy.
  A step makes the same force calls as with Trotter springs.
- **What it gains:** in the paper, ice at 100 K with Eco at 48 beads is closer to the converged energies than
  Trotter at 128. Convergence is about fourth order in `1/P` (second for Trotter). The O-H and H-H RDFs reach 1%
  with about half the beads, and the MOF-5 heat capacity converges by 256 beads, where Trotter would need over a
  thousand. The harmonic best case for water at 300 K (`omega_max = 4000`): the O-H stretch's quantum energy is
  within 0.3% at 24 Eco beads, as with 128 Trotter beads, and within 1e-4 at 32 (Trotter: 3.6%). Unlike
  Takahashi-Imada reweighting it has no weights, so it keeps working in large systems. Measure the gain for
  your system: `examples/pimd/eco_water.py` sweeps the beads against a converged Trotter reference.
- **Choosing `omega_max`:** the highest physical vibrational wavenumber of the system, not a band centre (about
  4000 cm^-1 with O-H or C-H stretches; the paper took 3500 for MOF-5 from its phonons). Below a mode's frequency
  the fit no longer covers it: with `omega_max = 3500`, the 3700 cm^-1 error at 32 beads and 300 K is 15 times
  larger than with 4000. For isotope substitutions, take it for the lightest isotope and keep it along the path.
  In 32-water MACE-OFF23 small at 300 K and 16 beads (eight 3 ps walkers, 0.25 fs, against 64-bead Trotter), ΔK_cv
  is −6.5 ± 0.5, −5.0 ± 0.5 and −3.2 ± 0.5 meV/molecule with `omega_max` 3500, 4000 and 4500 (ΔV −4.5, −4.9 and
  −1.9, each ± 1.7); `bench/baselines/pimd-water-schemes-a100-2026-11-29/water-eco-w*`. The 64-bead reference is
  itself about 2.3 meV/molecule low in K_cv against 128 beads, where 16 Eco beads give ΔK_cv −7.4 ± 0.3 and 32 Eco beads
  −0.7 ± 0.3 (ΔV −0.1 ± 1.2), within 5 meV/molecule where 64 Trotter beads are not. These 300 K errors are the
  within-walker ones the example reported then. All eight walkers started from one box, and at 250 K the same V
  errors came out 2–3.8 times smaller than the scatter of the walker means, so the 300 K ΔV values are less
  resolved than they look; K_cv's errors matched the walker scatter. At 250 K (eight 3 ps walkers, 1 ps
  discarded), V is not resolved at 5 meV/molecule: a V difference has a walker-scatter error of 2–4 meV/molecule on
  its own, and several runs still drift in V after the discard. K_cv is resolved: against 256 beads, 32 Eco beads
  give ΔK_cv −0.9 ± 0.5 meV/molecule and 128 Trotter beads −0.5 ± 0.6, while 64 Trotter beads are 3.2 ± 0.5 low
  (`bench/baselines/pimd-water-schemes-a100-2026-11-29/water-250K.*`; the 256-bead run and the walker analysis are
  on [#373](https://github.com/SMTG-Bham/TurboMACE/issues/373)). For new sweeps, take V errors from the walkers
  (`--assess ... --walker-sem`) and start them from separate boxes (`--independent-boxes`; box seed 100 × seed base +
  walker). `--seed-base` replaces the base 11 of every case's PIMD seed (11 reproduces the archived runs), and
  `--discard-ps` sets the equilibration discarded from each walker (default 1 ps, or half of a shorter run). Both are
  stored in a sweep's settings only when set, so older sweeps still resume.
- **The fit:** one per walker temperature, through `x_max = beta hbar omega_max`, in under a second for most `P`
  (`turbomace.pimd.eco.eco_fit`). It is the paper's regularised Newton method, which stops when a step no longer
  helps, when the rms fractional error in `R^2` reaches 1e-7, or after 10 000 steps. Above about `3 x_max`
  (beyond about 64 beads for water at 300 K), many tables fit to better than 1e-7. The table then depends on that
  rule and on rounding, so the configuration records the table each walker temperature used (with its rms error,
  the Trotter one, the steps taken and why it stopped), and a restart runs on the saved table instead of fitting
  again. The slowest fit measured, 256 beads at 60 K (`x_max = 84`), took about 7 s on one CPU core.
- **Temperature dependence:** the Eco springs depend on the temperature through `x_max`, so runs at different
  temperatures use different springs. That is fine for `E(T)` and the heat capacity from a fit of it, as in the
  paper.
- **Supported with:** both free ring-polymer steps and both splittings, several walker temperatures, centroid
  biases, frozen and constrained centroids, contraction, and isotope free energies (`isotope_free_energy`,
  `isotope_fep`). The Eco springs do not depend on the masses, so `dF/dm_i = -<K_i>/m_i` holds unchanged.
- **Not supported:** `rpmd` and `rpmd_rate` refuse Eco springs (RPMD and TRPMD with them are not validated), and
  Takahashi-Imada reweighting is Trotter's only (an Eco run logs `ti_correction` as NaN).
- **Checked:** the trend of the paper's Fig. 1, and in the harmonic trap the exact finite-`P` Eco values for every
  free-ring step and splitting, the substitution free energy, the spring energy against the bead-space circulant
  matrix, and restarts on the saved tables (`tests/pimd/test_pimd_eco.py`). A timestep series (0.25, 0.5 and
  1 fs, P = 16) for each free-ring step and splitting keeps `kinetic_cv` within 0.1% of its exact value and the
  potential within its error (0.5%); the primitive estimator's timestep error reaches 3.4% at 1 fs with the exact
  step and OBABO, 2.6% with the Cayley step and OBABO, and 0.7-0.9% with BCOCB (slow test). Trained-model bead sweeps and CUDA runs
  are not yet archived (#373).

## Log fields

Every field is per walker (eV unless noted):

| Field | Meaning |
| --- | --- |
| `potential` | `(1/P) sum_s V(q_s)`, the potential-energy estimator |
| `kinetic_cv` | Centroid-virial kinetic energy `3N/(2 beta) - 1/(2P) sum (q_si - qbar_i) . F_si`, with the forces of the potential only (no bias, no springs) |
| `kinetic_prim` | Primitive estimator `3NP/(2 beta) - (1/P) sum m omega_P^2/2 |q_s - q_{s+1}|^2` (with Eco springs, `- (1/P) sum_k m omega_k^2/2 |Q_k|^2`): the same average, with a variance that grows with `P` |
| `energy` | `kinetic_cv + potential`, the quantum total energy |
| `spring`, `kinetic_md` | Spring energy and kinetic energy of the fictitious bead momenta (diagnostics) |
| `temperature` | Physical-scale temperature of the bead momenta, `2 kinetic_md / (3 N P^2 kB)` (K); `T` on average |
| `conserved` | `H_P + P B + heat`, constant up to integration error |
| `bias`, `bias_ext` | The physical centroid bias `B` and `P B` (zero without a bias) |
| `rgyr` | Mean radius of gyration of the walker's ring polymers (Å) |
| `ti_correction` | Takahashi-Imada correction `dV = (eps^2 hbar^2/(24 P)) sum_{s,i} |F_si|^2/m_i`, `eps = beta/P`, from the potential's forces (see below; NaN with Eco springs) |
| `pressure_cv` | Only with `log_stress=True` (the log is then `LOG_STRESS_DTYPE`): the centroid-virial pressure (GPa) of a fully periodic walker (below); NaN for an isolated one |
| `volume` | Only with a barostat (the log is then `LOG_NPT_DTYPE`, with the pressure and stress fields too): the cell's volume (A^3) |
| `stress_cv_xx`, ..., `stress_cv_xy` | Only with `log_stress=True`: the Voigt components `xx, yy, zz, yz, xz, xy` of the centroid-virial stress (GPa, ASE's sign: `-trace/3` is `pressure_cv`); NaN for an isolated walker |

The kinetic estimators and `temperature` count three degrees of freedom per atom, less its fixed components
(see "Fixed atoms"). The centroid is not kept at rest; it
diffuses under its thermostat, which does not affect the estimators.

### Takahashi-Imada reweighting

The primitive (Trotter) path integral converges static averages as `1/P^2`. The Takahashi-Imada (TI)
factorisation converges the partition function and its thermodynamic energy derivatives as `1/P^4`. Its partition function is the Trotter one reweighted by `w = exp(-beta dV)`,
where `dV` is the logged `ti_correction`, and it needs only the forces each step already computes:

```python
res = pimd(atoms, model, beads=16, temperature=300.0, steps=20000, init="classical")
v, err, g = res.mean("potential", discard=500, reweight="ti")   # <w (potential + 2 dV)> / <w>
k, err, g = res.mean("kinetic_prim", discard=500, reweight="ti")  # <w (kinetic_prim + dV)> / <w>
e, err, g = res.mean("energy", discard=500, reweight="ti")       # <w (kinetic_prim + potential + 3 dV)> / <w>
```

The reweighted `potential`, `kinetic_prim` and `energy` are derivatives of the TI partition function.
For a centroid-virial estimate, use `res.mean("kinetic_cv", discard=500, reweight="ti")`. This adds the
ordinary mean of `kinetic_cv - kinetic_prim` to the TI primitive kinetic estimate. Both terms use the same
rows. The reported error includes their covariance and time correlations. The estimate uses the forces
already evaluated by the integrator. [Derivation, equation 22](https://doi.org/10.1021/ct400911m).

`res.mean("rgyr", reweight="ti")` weights the logged mean radius of gyration in Å. It measures the geometry
of the finite-bead TI paths. Fourth-order convergence of the thermodynamic energies gives no such guarantee
for this path observable. Reweighting requires unbiased sampling with unconstrained centroids and full-bead
forces.

- **Uneven weights:** `turbomace.pimd.statistics.effective_sample_fraction` gives Kish's effective sample size over
  the number of samples. The spread of `beta dV` grows as the square root of the number of atoms, so the weights
  become uneven in large systems and at low temperature (Ceriotti, Brain, Riordan and Manolopoulos, Proc. R. Soc. A
  468, 2 (2012)). `mean(..., reweight="ti")` warns below 0.1 (`turbomace.pimd.driver.TI_MIN_SAMPLE_FRACTION`). In
  liquid water at 300 K (MACE-OFF23 small) the fraction is 0.94 / 0.61 / 0.13 / 0.06 at P = 16 for 1 / 8 / 32 / 64
  molecules per walker, but 0.62 / 0.05 / 0.008 at P = 8. At P = 16, the 32-molecule box's TI energies are within
  2-6 meV per molecule of the converged limit, where plain P = 16 is 25-54 meV off ({doc}`../accuracy`, "Takahashi-Imada
  reweighting"). Where the fraction is small, more beads cost less than the lost samples.
- **Timestep:** the TI primitive kinetic and total energies contain the primitive kinetic energy, whose timestep bias grows
  with `P` (liquid water at 0.25 fs: 1, 4 and 19 meV per molecule below the centroid-virial value at P = 8, 16
  and 64). Check it at the timestep you use.
- The temperature defaults to the walker's sampling temperature.
  Logs written before `ti_correction` existed read it as NaN, and `reweight="ti"` refuses them.
- The correction is derived for Trotter springs: Eco runs log it as NaN and `reweight="ti"` refuses them.

### Pressure and stress

With `log_stress=True` the log (then `turbomace.pimd.driver.LOG_STRESS_DTYPE`, which `read_log` reads back) gets the
centroid-virial pressure and stress of every fully periodic walker
(Martyna, Hughes and Tuckerman, J. Chem. Phys. 110, 3275 (1999)), in GPa like `turbomace.md`'s:

`Pi = (1/V) [2 K_cv + (1/P) sum_s W_s]`, `pressure_cv = trace(Pi)/3`, `stress = -Pi`,

with `K_cv` the walker's centroid-virial kinetic-energy tensor (the sum of `kinetic_cv_tensors`, symmetrised) and
`W_s = -dE_s/dstrain` the model's virial of bead `s` (periodic images included, no unwrapping). It follows from the
volume derivative of the path-integral partition function: the primitive tensor
`(1/V) [N P kB T delta - (2/P) S + (1/P) sum_s W_s]`, with `S` the spring tensor, becomes the centroid-virial one
by equipartition over the internal modes, whose spring energy is quadratic in them for Trotter and Eco springs
alike. At `P = 1` it is the classical `(N kB T delta + W)/V`, with `N kB T` in place of the instantaneous
kinetic tensor of `turbomace.md`'s pressure (the same mean).

The model's strain derivative is then evaluated at every step: about 1% more time per step on the CPU
(synthetic model, 64 atoms, and MACE-MP-0 medium, 32 Cu atoms, P = 8). A centroid bias's virial is left out, as its
forces are left out of `kinetic_cv`. With `Contraction` the contracted difference's strain derivative is included.
Fixed atoms, `freeze_centroid` and `constrain_centroid` are refused with it, and a restart refuses to change it.

On an RTX 4080 SUPER, 16 waters at 16 beads with MACE-OFF23 small in fp32 took a median
1.24 ms/step with stress disabled and 1.29 ms/step with strain evaluated every step. A fixed-cell
prototype that evaluated strain only on the logging steps took 1.32 ms/step. These were six interleaved
80-step runs per mode with a 0.25 fs timestep and a log every eight steps. The timings support keeping
the single force schedule on this workload. On an A100-PCIE-40GB (same model and precision, best of three
200-step runs, a shared node), 32 waters took 2.76 and 2.90 ms/step at 16 beads and 4.06 and 4.27 at 32 beads
without and with `log_stress` (about 5%). At 64 waters the difference was within the timing noise (3.91 and 3.83;
6.03 and 6.03). Use `python -m bench.pimd` with `--log-interval 8`
and toggle `--log-stress` to measure the logging cost on other systems.

Checked: for a periodic Einstein crystal whose spring constant depends on the volume (`k(V) = k0 (V0/V)^gamma`),
the mean pressure at P = 8 and 300 K matches `-dF/dV` of the exact finite-P free energy within its standard error
of 0.5%, with Trotter and with Eco springs, far from the classical value. At P = 1 the first logged stress is the
engine's stress less `N kB T/V` (a MACE model, to 1e-9 GPa). A contraction to all `P` beads gives the full model's
stress, and isolated walkers log NaN.

### Replica exchange

`exchange=ReplicaExchange(interval, groups)` lets walkers of one structure (same atoms, masses and cell; `groups`
of input indices, default all) swap their paths every `interval` steps (#526). Each walker keeps its temperature or
window, so its log, frames and estimators stay those of that temperature or window. Attempts alternate between the
pairs `(0, 1), (2, 3), ...` and `(1, 2), (3, 4), ...` of each group, and the decisions are counter-based, so
restarts and batching repeat them.

```python
from turbomace.pimd import ReplicaExchange, pimd

ladder = pimd([atoms.copy() for _ in range(8)], model, beads=32, temperature=[200, 220, 242, 266, 293, 322, 354, 390],
              steps=40000, exchange=ReplicaExchange(interval=100))
ladder[0].exchanges            # (attempts, accepted) with the next temperature up
```

- **Temperature ladder** (walkers at different temperatures, no bias): the spring frequencies depend on the
  temperature, so a plain swap of paths carries a spring term that grows with `P` and the system size (four
  trapped hydrogens, 300 to 330 K: acceptance 0.70 at P = 8, 0.37 at P = 32). The swap therefore keeps each path's
  centroid and scales every internal mode onto the new temperature, `Q_k -> s_k Q_k` with
  `s_k^2 = beta_old omega_k(T_old)^2 / (beta_new omega_k(T_new)^2)` (per mode with Eco springs), which leaves
  `(beta/P) U_T` unchanged; the two Jacobians cancel. The acceptance then needs only the bead-sum potentials of
  the moved paths, `D = (beta_i/P)(V(q_a) - V(q_a')) + (beta_j/P)(V(q_b) - V(q_b'))`: one force call per attempt,
  whose forces the accepted walkers keep. Momenta are scaled by `sqrt(T_new/T_old)`. With it the same ladder
  accepts 82-90% of swaps at both P = 8 and P = 32.
- **Umbrella windows.** Each window can have its own centre and stiffness. For a native `DistanceRestraint` or
  generated `UmbrellaWindows.proton_transfer`, the cross energies give
  `D = -beta [B_a(x_b) + B_b(x_a) - B_a(x_a) - B_b(x_b)]`. Pass `exchange=ReplicaExchange(interval=...)` to
  `umbrella` to exchange its generated PLUMED windows. Each COLVAR records the accepted coordinates once per PRINT
  interval, including after a restart, so `umbrella_pmf` can use the window directories directly.
- **Bookkeeping:** each swap's jump of `H_P` (plus `P B`) goes into the thermostat's heat, so `conserved` stays
  continuous. An exchange step is a single step of its own (speculative chunks end before it), and the neighbour
  lists are rebuilt after it.
- **Compatibility.** Every member of a group must share its physical model inputs, including charge, spin, field,
  head, and atom embeddings. Fixed atoms and Cartesian components must have identical masks and reference positions.
  Frozen centroid masks and coordinates must match, as must the targets for a centroid CV constraint.
  Ring-polymer contraction evaluates the selected paths at both bead counts after a proposal.
- **Isotropic pressure.** An isotropic barostat exchanges the whole cell with the path. Replicas must share the
  same normalized cell shape. On a temperature ladder the log acceptance gains
  `(beta_a - beta_b) p0 (V_a - V_b)`, with volumes in Å³ and pressure in eV/Å³. At a shared temperature this term
  vanishes for umbrella windows.
- **Checked:** on a harmonic ladder (P = 8 and 32, two groups of four temperatures) every temperature's potential
  and `kinetic_cv` are its exact finite-P values, also with Eco springs; eight windows across a double well give the
  same MBAR centroid PMF with and without exchange; without a thermostat `conserved` stays continuous across swaps;
  restarts, runs extended from a checkpoint and speculative chunks repeat the run bit for bit. A two-temperature,
  four-bead harmonic ladder also agrees with i-PI `remd` in potential and centroid-virial kinetic energy.
- **Precision at matched force cost.** On a double well with an orientational barrier, 15 distance windows
  at 300 K exchanged every 10 steps. Across 72 independent four-bead ladders, each method used 1,801 batched
  force calls per run. The MBAR barrier (outer minimum to central bin) was 0.20311 ± 0.00255 eV with ordinary
  windows and 0.20259 ± 0.00210 eV with exchange. The independent equilibrium integral was 0.20004 ± 0.00038 eV
  in the 48-ladder confirmation. The standard-error ratio was 0.88 on the first 24 ladders and 0.79 on the
  next 48 (paired-bootstrap 95% interval 0.63–1.01 for the confirmation). The pooled ratio was 0.82 at equal
  force cost, or an estimated 0.84 at equal wall time on one CPU thread. With only eight windows the
  gated model gave a ratio of 1.06, and the simpler radial double well gave 1.17. Check precision for the
  observable and window spacing of interest. Reproduce the independent batches with
  `python -m bench.pimd_exchange --gated --n-windows 15` and the same command with `--groups 48 --seed 3626`.
- Pair decisions, walker masks and acceptance counters remain on the device between checkpoints and results.
  On an RTX 4080 SUPER, a fixed-atom umbrella ladder reproduced the swaps, bead coordinates and momenta bit
  for bit across direct execution, CUDA graph replay with speculative chunks, and checkpoint continuation.

### Constant pressure

`barostat=CentroidBarostat(pressure, compressibility, tau)` samples the isothermal-isobaric ensemble of fully periodic
walkers with an isotropic cell (#65), by first-order stochastic cell rescaling (Bernetti and Bussi, J. Chem. Phys.
153, 114107 (2020)) applied to the centroids:

```python
from turbomace.pimd import CentroidBarostat, pimd

res = pimd(ice, model, beads=32, temperature=100, timestep=0.25, steps=40000,
           barostat=CentroidBarostat(pressure=0.0, compressibility=0.1, tau=1000))   # GPa, 1/GPa, fs
res.log["volume"], res.log["pressure_cv"], res.trajectory_cells
```

- **What scales:** a volume change scales the cell and the centroids; every bead of an atom moves with its centroid,
  and the internal displacements and all momenta are unchanged. With that choice the instantaneous centroid-virial
  pressure `pressure_cv` (see "Pressure and stress") is exactly the generalised force on the volume (derived in
  `turbomace.pimd.barostat`; Martyna, Hughes and Tuckerman, J. Chem. Phys. 110, 3275 (1999) treat constant-pressure
  path integrals with the same estimator).
- **The step**, once per step before the thermostat and kicks:
  `d eps = -(beta_T/tau) (P0 - P_cv) dt + sqrt(2 kB T beta_T dt / (V tau)) xi`, `eps = ln V`, then
  `cell -> mu cell` and `qbar -> mu qbar` with `mu = exp(d eps / 3)`. It is overdamped Langevin dynamics of `ln V` in
  the joint density `exp(-beta P0 V) V^(N+1) exp(-beta H_P / P)`; the Ito term of the volume-dependent diffusion
  cancels its `kB T / V` (the derivation is in `turbomace.pimd.barostat`). `xi` is one counter-based normal per
  walker and step, so restarts and batching do not change a trajectory. As in `turbomace.md.CRescale`, the forces of
  the scaled configuration are not recomputed; the next force call, after the free ring-polymer step, is at the new
  cell.
- **Parameters:** any positive `compressibility` (`beta_T`, 1/GPa) and `tau` (fs) give the same ensemble; they set
  how fast the volume relaxes. One step changes the volume by about `sqrt(2 kB T beta_T dt / (V tau))`, which
  should stay well below 1%.
- **Outputs:** the log is `LOG_NPT_DTYPE`, with the volume and the pressure and stress fields; the frames keep their
  cells (`trajectory_cells`, and `read_trajectory`'s `cells`); `atoms` has the final cell. The model's strain
  derivative is evaluated at every step. The neighbour lists keep integer images and are rebuilt when the strain
  since the last rebuild uses up the skin.
- **With a bias:** a centroid bias `B` (a `DistanceRestraint` or `PlumedBias`) enters the sampled density once, as
  `exp(-beta B)` (it is `P B` in `H_P + P B`), so the barostat's pressure adds its strain derivative once:
  `P_cv - tr(dB/dstrain) / (3 V)`, from the `dB/dstrain` the bias returns (PLUMED's virial; PLUMED gets the current
  cell at every step). The logged `pressure_cv` stays the model's. A custom `CentroidBias` must return
  `dB/dstrain`. The checkpoint keeps the bias's last strain derivative.
- **Not with:** Metal models, isolated walkers, fixed atoms, `freeze_centroid`, `constrain_centroid`, `Contraction`,
  Takahashi-Imada reweighting, or the RPMD and isotope drivers (they refuse it). Anisotropic cells are not
  supported. `conserved` does not include the barostat's exchange of energy, so it is not conserved under the
  barostat.
- **Checked:** an ideal gas (P = 2) has the exact gamma-distributed volume (mean `(N+1) kB T / P0` and its variance)
  and the free ring polymer's spread while the box breathes; in an LJ argon crystal at P = 4 the mean
  `pressure_cv` equals the target (0.199 +- 0.003 GPa against 0.2) while the lists are rebuilt; at one bead the
  volume's mean and variance agree with `turbomace.md.CRescale` (mean 1214.7 +- 1.3 against 1213.2 +- 1.8 A^3); a
  crystal compressed on the C++ engine (a synthetic MACE model, in one call and in microbatches) and an LJ crystal
  have final logged potentials equal to fresh evaluations of their final beads in their final cells; restarts and
  runs extended from a
  checkpoint continue bit for bit (without neighbour lists; to rounding with them, as above); speculative chunks
  give the single-step bits. With two atoms of an ideal gas held together by a `DistanceRestraint`, the volume has
  the shape-`N` gamma distribution (mean `N kB T / P0`; without the bias's virial it would be `(N+1) kB T / P0`), and
  biased runs restart bit for bit. Against i-PI's Bussi-Zykova-Parrinello path-integral barostat on the same LJ
  argon crystal (32 atoms, 60 K, 0.2 GPa, P = 4): volume 1221.1 +- 1.5 against 1222.3 +- 0.3 A^3, potential
  -1.5057 +- 0.0010 against -1.5044 +- 0.0014 eV, `pressure_cv` 0.2017 +- 0.0024 against 0.2004 +- 0.0005 GPa.
  CUDA runs follow the CPU engine, with and without a bias.

### Kinetic-energy tensors

With `kinetic_cv_tensors=True` (and `trajectory_interval`) the frames also keep every atom's centroid-virial
kinetic-energy tensor, `PIMDResult.kinetic_cv_tensors` `(frames, N, 3, 3)` (eV):
`K_i,ab = (kB T/2) delta_ab - 1/(2P) sum_s sym[(q_si - qbar_i)_a F_si,b]`, the outer product where
`kinetic_cv_atoms` takes a dot product, symmetrised. Its trace is `kinetic_cv_atoms`. It resolves the quantum
kinetic energy along and across a bond, which is what studies of anisotropic proton momentum distributions (for
example from deep-inelastic neutron scattering) compare with.

In the laboratory frame the tensor of a rotating molecule averages to an isotropic one.
`turbomace.pimd.estimators.bond_frame` turns an atom's tensors into a frame that moves with a bond: axis 1 along
the bond, axis 2 perpendicular to it in the plane of a third atom, axis 3 perpendicular to both. Pass `cell` if the
input positions were wrapped into the cell (the centroid paths are continuous, so a molecule given whole stays
whole). For the first hydrogen of a water molecule (atoms O, H, H):

```python
from turbomace.pimd.estimators import bond_frame

res = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000, trajectory_interval=10,
           kinetic_cv_tensors=True)
k = bond_frame(res.kinetic_cv_tensors, res.trajectory, atom=1, bonded=0, plane=2)
print(k[200:].mean(0).diagonal())   # along O-H, in the molecular plane, out of it (eV)
```

Checked: in an anisotropic harmonic trap each principal component matches the exact finite-P kinetic energy of
its one-dimensional oscillator (P = 8, standard errors of 0.1-0.2%), the off-diagonal components average to zero,
and the traces equal `kinetic_cv_atoms` and sum to the logged `kinetic_cv`.

## Isotopes

Masses change the springs, the propagation, the momentum distribution and the thermostat noise; the atomic numbers
(and so the potential) stay. With Eco springs (`path_integral="eco"`) the spring frequencies stay too, since they
depend on `omega_max` and the temperature only; take `omega_max` for the lightest isotope. Compare H2O and D2O
with the same model:

```python
h2o = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000)
d2o = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000, masses={"H": 2.01410178})
```

With `trajectory_interval`, `kinetic_cv_atoms` gives the quantum kinetic energy `<K_i>` of each atom, so the
isotopes in one walker are told apart (masses may differ atom by atom). It is the integrand of isotope free energies
by mass thermodynamic integration, `dF/dm_i = -<K_i>/m_i` (Ceriotti and Markland, J. Chem. Phys. 138, 014112
(2013)):

```python
res = pimd(water, model, beads=32, temperature=300, timestep=0.25, steps=20000, trajectory_interval=10)
k_h = res.kinetic_cv_atoms[200:, 1:].mean()  # the two hydrogens, after equilibration
```

### Isotope free energies

`isotope_free_energy` integrates `dF/dm_i = -<K_i>/m_i` from the initial masses to the target masses. The path is
linear in `m^(-1/2)`, on which `dF/dlambda = sum_i 2 <K_i> sqrt(m_i) (m1_i^(-1/2) - m0_i^(-1/2))`. Quantum kinetic
energies scale roughly as `m^(-1/2)`, so the integrand changes little along the path. For a harmonic oscillator,
three Gauss-Legendre points are within 5e-7 of the exact result. Every point and replica is one walker of a single
batched run:

```python
from turbomace.pimd import isotope_free_energy

ti = isotope_free_energy(water, model, {"H": 2.01410178}, beads=32, temperature=300, points=3, replicas=4,
                         steps=20000, discard=500, timestep=0.25)   # discard: fs
print(ti.delta_f, ti.error)            # F(D2O) - F(H2O), eV, with its sampling error
print(ti.delta_f_classical)            # -(3/2) kB T sum ln(m1/m0), exact
print(ti.quantum_excess)               # the nuclear quantum part
```

- **What it computes:** the substitution free energy `F(m1) - F(m0)` of one system at fixed temperature,
  including the classical kinetic term `delta_f_classical`, which depends only on the masses.
- **Exchange and fractionation:** these are differences of two substitutions with the same atoms changed. For D in
  site A against site B, `Delta Delta F = Delta F_A - Delta F_B`; the classical terms cancel and the fractionation
  factor is `exp(-Delta Delta F / (kB T))`.
- **Convergence:** converge the result in `beads` (the quantum free energy is the large-`P` limit), in `points`
  (compare 2 and 3) and in sampling (`error` is the correlation-aware standard error; it does not include the
  quadrature error).
- **Restarts:** pass `run_dir` (and `checkpoint_interval` for checkpoints within the run); calling again with
  the same arguments resumes and gives the uninterrupted result. See "Restartable drivers" below.
- **Not supported:** a `bias` (it changes the ensemble).

### Quantum excess free energy

`quantum_excess_free_energy` gives the nuclear quantum part of the free energy, `F_quantum - F_classical`, at the
structure's masses (or `masses=`), by mass thermodynamic integration from the classical limit (#535). It is the
quantum step of the {doc}`crystal free-energy workflow <crystal-free-energy>`. To compute just this contribution, use

```python
from turbomace.pimd import quantum_excess_free_energy

r = quantum_excess_free_energy(crystal, model, beads=32, temperature=300, points=6, replicas=4, steps=20000)
r.delta_f, r.error             # F_q - F_cl (eV)
```

- **Path:** masses `m / lambda^2`, from infinitely heavy (`lambda = 0`, classical) to the given masses
  (`lambda = 1`). `isotope_free_energy`'s classical term diverges for an infinite starting mass, so the excess is
  integrated instead: `F_q - F_cl = int_0^1 sum_i 2 (<K_i> - (d_i/2) kB T) / lambda d lambda`, with `d_i` the free
  Cartesian components of atom `i`. The integrand vanishes like `lambda` at the classical end, and Gauss-Legendre
  nodes avoid it. Every (node, replica) is a walker of one batched run; `run_dir` resumes it.
- **Checked:** for trapped hydrogens (P = 8) the excess matches the exact finite-P value at the hydrogen and the
  deuterium mass; one bead gives exactly zero; a fixed atom adds nothing.
- The mass integration uses a fixed cell. For isotropic constant pressure, integrate the resulting Helmholtz
  free energies over a volume grid with `crystal_gibbs_free_energy`.

### Free-energy perturbation

`isotope_fep` gives the same `F(m1) - F(m0)` from one run at the initial masses, with no mass path:

```python
from turbomace.pimd import isotope_fep

r = isotope_fep(atoms, model, {"H": 2.01410178}, beads=32, temperature=300, replicas=8, steps=20000)
r.delta_f, r.error, r.quantum_excess
```

- **Estimator** (Ceriotti and Markland 2013): every frame's beads of the changed atoms are scaled about their
  centroid by `sqrt(m0/m1)`, which keeps the spring energy, and
  `F(m1) - F(m0) = -(3/2) kB T sum ln(m1/m0) - kB T ln <exp(-beta dV)>` with `dV` the bead-averaged change of
  the potential. For a nontrivial substitution at multiple beads, each frame costs two energy evaluations of all beads (frames every `trajectory_interval` steps
  after `discard`; the run keeps its beads, `beads_in_trajectory=True`).
- **When to use it:** small mass changes (H -> D of a few atoms). The exponential average's variance grows with the
  mass ratio and the number of changed atoms; compare with `isotope_free_energy`, or chain smaller changes. At
  `P = 1` it is the classical value exactly.
- **Site by site:** `per_atom=True` also substitutes each changed atom on its own. For a single changed atom the
  joint and site estimates use the same evaluation. For multiple changed atoms, each site costs one extra scaled
  path per frame. `r.delta_f_atoms` holds each site's `F(D) - F(H)`, and `r.delta_v_atoms` the per-replica
  series for errors of site averages. One run then gives every site of a liquid or a molecule, which is what
  fractionation needs (`examples/pimd/water_fractionation.py`).
- **Thermodynamic estimator** (`method="td"`, #528; Ceriotti and Markland 2013): at fixed bead positions the
  mass enters only through the spring energy (linear in it, for Trotter and Eco springs) and the kinetic prefactor,
  so `F(m1) - F(m0) = -(d P/2) kB T sum ln(m1/m0) - kB T ln <exp(-(beta/P) sum_i (m1_i/m0_i - 1) U_i)>`, with
  `U_i` atom `i`'s spring energy and `d` its free Cartesian components. It needs no potential evaluations, so
  `per_atom=True` is free too. Its variance grows quickly with `P` and the mass ratio, because the average cancels
  the large prefactor term: for H -> D at P = 8 its error is several times the scaled-coordinate one's, and its
  finite-sample bias becomes visible. Use it for small mass changes (a few tens of percent), or as a cheap check;
  it weights the spring-energy distribution, which is more sensitive to the timestep than the potential. Checked
  against the exact harmonic substitution free energy with Trotter and Eco springs (a 25% mass change, P = 8) and
  classical at `P = 1`.
- **Fractionation between sites** (#528): `r.fractionation(a, b)` (with `per_atom=True`) returns
  `F(a substituted) - F(b substituted)` and its error from the one run, with either estimator: the direct estimator
  of Cheng and Ceriotti (J. Chem. Phys. 141, 244112 (2014)). The value is `delta_f_atoms[a] - delta_f_atoms[b]`;
  the error accounts for the correlation of the two exponential averages over the same frames. The heavy isotope's
  fractionation factor between `b` and `a` is `exp(value / (kB T))`. Checked against the exact value for two
  trapped sites of different stiffness. Each argument may also be a group of interchangeable sites.
  A group's substitution partition ratio is the mean of its site ratios. `r.site_substitution(indices)`
  returns the corresponding free energy and its correlated error. The water example uses one group per phase.
- **Isotope exchange acceptance (#528).** To estimate how often a proposed exchange would succeed,
  pass two assignments that swap the masses of two atoms of the same element to
  `isotope_fep(..., initial_masses=m0, masses=m1, method="both")`. Both `r.sc.swap_acceptance()` and
  `r.td.swap_acceptance()` return the mean Metropolis acceptance and its correlation-aware error on
  the saved equilibrium paths at `m0`. TD keeps bead coordinates fixed. SC rescales each isotope's
  internal path about its centroid by the square root of its old-to-new mass ratio. This preserves
  its spring action and requires evaluating the displaced paths' potential energy. For two free sites
  the combined coordinate Jacobian is one. With `reweight="ti"` the average includes the
  sampling-mass fourth-order weights. Use equilibrium paths sampled with the mass assignments reversed
  to measure the reverse probability. These diagnostics analyze saved frames without attempting moves during MD.

  A 300 K harmonic check used 2,048 independent draws per assignment at 16 beads and two sites with
  stiffnesses 1 and 4 eV/Å². With masses of 1 and 2 amu, TD accepted a heavy isotope moving from the
  soft site to the stiff site with probability 0.0402 ± 0.0037 and the reverse with 0.0172 ± 0.0024.
  SC gave 0.9992 ± 0.0002 and 0.4275 ± 0.0039. For forward and reverse acceptances `a` and `b`,
  detailed balance gives the equilibrium heavy occupation at the stiff site as `a / (a + b)`.
  The SC estimate was 0.700 versus the exact finite-bead harmonic value 0.6997.
- **Fourth-order direct isotope estimators (#528).** Set `reweight="ti"` with either `method="td"` or
  `method="sc"` on an unconstrained, full-bead Trotter run. The Takahashi–Imada potential contributes
  the bead-mean of the squared forces divided by the corresponding isotope masses, multiplied by
  `(beta hbar/P)^2/24`. Each estimate is a ratio of exponential averages, including the reference
  weight at the sampling mass. Both weights enter the correlated error. TD needs one force evaluation
  per saved bead and reuses it for all target masses and sites. SC evaluates the forces at the
  reference and every scaled geometry, including interactions with unchanged atoms. Inspect the
  spread of `r.ti_reference` and repeat with more beads or replicas when a few frames dominate.
  The force-squared correction can contribute even for one bead. A harmonic test integrates the measured
  per-mode weights and compares the result to the analytic finite-P fourth-order partition functions.
  [Cheng and Ceriotti (2014), Appendix B](https://arxiv.org/abs/1412.1308)
- **Comparing estimator costs.** `method="both"` evaluates both estimators on the same configurations.
  With fourth-order reweighting, they share the force squares at the original coordinates. Each
  estimate's `bead_evaluations` counts the bead geometries it would require on its own.
  The paired result's `bead_evaluations` counts actual work once, `shared_bead_evaluations` counts
  the overlap, and `analysis_seconds` measures combined analysis wall time after sampling.
- **Independent water comparison.** The water fractionation example accepts `--mass-ti-points N`
  to integrate the mass of one hydrogen independently in each phase. Its single-site comparison
  uses that same atom for both perturbation estimators and the primitive mass integration. It also
  reports a pooled estimate from all hydrogen-site substitution weights in each phase. The mass integration
  uses independent seeds and its sampling error excludes uncertainty from the number of integration nodes.
- **Starting paths:** both isotope drivers default to `init="free"`, which draws the internal modes of the free ring
  polymer. In a dense system with an ML potential a light atom's bead can land on another atom and the walker blows
  up in a few steps (seen for liquid water with MACE-OFF23 small at P = 32); pass `init="classical"` there and leave
  the thermostat to spread the beads during `discard`.
- **Restarts:** `run_dir`, as for `isotope_free_energy`.

The following single-site results are $1000\ln\alpha$ for one gas molecule and a four-water
periodic cell at 298.15 K (MACE-OFF23 small, RTX 4080 SUPER, fp32). Errors are one sampling
standard error. At four beads both estimates differ from independent mass integration by less
than 1.5 combined standard errors. At 32 beads the TD weights for the pooled sites gave only
6.1 effective frames in the gas and 5.9 in the liquid out of 108 each, before autocorrelation.
The large uncertainty limits the 32-bead comparison.

| Beads | Scaled-coordinate FEP | Thermodynamic FEP | Mass integration |
| ---: | ---: | ---: | ---: |
| 4 | 96 ± 67 | 240 ± 92 | 199 ± 27 |
| 32 | −254 ± 169 | 2255 ± 1022 | 96 ± 77 |

Reproduce from the repository root using these short runs.

```bash
python examples/pimd/water_fractionation.py --device cuda --precision fp32 --method both \
  --mass-ti-points 4 --molecules 4 --replicas 4 --gas-replicas 4 --beads 4 --steps 2400 --interval 12 --equilibration 480
python examples/pimd/water_fractionation.py --device cuda --precision fp32 --method both \
  --mass-ti-points 3 --molecules 4 --replicas 2 --gas-replicas 2 --beads 32 --steps 1024 --interval 16 --equilibration 240
```

For production, add `--run-dir fractionation-P32 --checkpoint-interval 500` and repeat the
same command after an interruption. The directory holds the prepared liquid geometry, separate
gas and liquid checkpoints for FEP and mass integration, and each completed phase's FEP estimates
in `gas-fep.npz` or `liquid-fep.npz`. The archives include the Kish effective frame counts and
free-energy uncertainties. Use a separate directory for each bead count and sampling length.

## RPMD and TRPMD

PIMD sampling time is not physical. `rpmd` approximates quantum dynamics with ring-polymer molecular dynamics
(Craig and Manolopoulos 2004): Kubo-transformed correlation functions of the centroid, `<A(q_c(0)) B(q_c(t))>`. RPMD
is exact at `t = 0`, exact at all times in a harmonic potential (for linear operators) and exact in the classical
limit; elsewhere it is an approximation that is accurate at short times. TRPMD (Rossi, Ceriotti and Manolopoulos
2014) also thermostats the internal modes, `gamma_k = 2 lambda omega_k` with `lambda = 0.5`, and leaves the
centroid free; it removes the spurious internal-mode peaks of RPMD spectra. Both run Trotter springs only:
`rpmd` and `rpmd_rate` refuse `path_integral="eco"`.

```python
from turbomace.pimd import rpmd

c = rpmd(water, model, beads=32, temperature=300, trajectories=64, steps=4000, timestep=0.25,
         method="trpmd", sample_interval=4, equilibration=4000)
c.times, c.velocity, c.velocity_error   # fs, centroid <v(0) v(t)> per component ((A/fs)^2), standard errors
c.position                              # <dq_c(0) dq_c(t)> (A^2), deviations from the average centroid
```

- **Starting points:** every trajectory is a walker, equilibrated for `equilibration` steps with PILE-L
  (`prep_thermostat`, default `PILE(tau=100)`) from free ring-polymer paths. Walkers have independent noise, so
  their final paths are independent canonical samples. A run with a bias, or a thermostat that was simply switched
  off, does not prepare this ensemble.
- **Dynamics:** from those paths (`pimd(..., initial_beads=...)`), with momenta drawn fresh at `P T` with the
  physical masses: constant `H_P` (`method="rpmd"`) or `PILE(tau=None, pile_lambda=trpmd_lambda)` (`"trpmd"`).
- **Averages:** each trajectory averages over all its time origins (the dynamics is stationary); the errors are
  standard errors over trajectories. `select` restricts the averages to some atoms; the correlation functions are
  per Cartesian component.
- **Building blocks:** `pimd(..., initial_beads=...)` starts from given paths with fresh momenta, and
  `PIMDResult.centroid_momenta` records the centroid momenta at the trajectory frames, for other estimators.
- **Starting paths:** `init="free"` (default) or `"classical"` for the equilibration.

### Spectra

`spectrum(times, correlation)` Fourier transforms a Kubo-transformed autocorrelation; the velocity autocorrelation
gives the power spectrum (vibrational density of states):

```python
from turbomace.pimd import rpmd, spectrum

c = rpmd(atoms, model, beads=32, temperature=300, trajectories=64, steps=4000, timestep=0.25, method="trpmd")
nu, power = spectrum(c.times, c.velocity, temperature=300)   # cm^-1; (A/fs)^2 x fs
```

- **Transform:** `I(w) = 2 int_0^t_max C(t) W(t) cos(w t) dt` with a Hann window `W` (`window="none"` for none), so
  the area `int_0^inf I dw / pi` is `C(0)` (`kB T / m` for the velocity), whatever the window. The resolution is about
  `1 / t_max`, set by `max_lag` and the trajectory length; `padding` only refines the grid.
- **Line shape:** with `temperature`, the Kubo-transformed spectrum is multiplied by
  `beta hbar w / (1 - exp(-beta hbar w))`, which gives the standard quantum line shape.
- **TRPMD for spectra:** RPMD's internal modes resonate with the centroid motion and add spurious peaks near the
  ring-polymer frequencies; TRPMD's internal-mode friction removes them at the cost of some broadening (Rossi,
  Ceriotti and Manolopoulos 2014). Neither method gets the full quantum red shift of high-frequency stretches.
- **Water:** `examples/pimd/water_spectra.py` runs TRPMD (P = 32) and classical MD on a 32-molecule box with
  MACE-OFF23 small. The H power spectrum's O-H stretch is red-shifted by 129 +- 15 cm^-1 at the maximum
  (3657 -> 3528 cm^-1) and 140 +- 6 cm^-1 in band mean. Rossi et al. (2014) find about 50 cm^-1 for q-TIP4P/F,
  which was fitted to reproduce infrared frequencies in quantum simulations; a potential fitted to DFT keeps more of
  the stretch's anharmonicity.
- **Thermostat broadening** (#531): a Langevin thermostat broadens every line of a velocity spectrum. A harmonic
  mode at `w0` under friction `gamma` has the spectrum `(kB T/m) 2 gamma w^2 / ((w0^2 - w^2)^2 + gamma^2 w^2)`, a
  resonance of width `gamma` with the same area. `turbomace.pimd.rpmd.deconvolve(nu, power, friction)` removes it:
  it inverts that kernel (`rpmd.langevin_kernel`) for a non-negative spectrum by image space reconstruction
  (`f <- f K^T y / K^T K f`, as Rossi, Kapil and Ceriotti, J. Chem. Phys. 148, 102301 (2018) use for thermostatted
  spectra) and returns the residual after every iteration. More iterations sharpen the lines towards the input's own
  resolution and amplify noise, so stop where the residual stops falling. It applies where every degree of freedom
  feels the same friction: classical `turbomace.md` with `Langevin(friction)`, and the centroid of a PILE-L run
  (`friction = 1/tau`), exactly for harmonic modes and approximately otherwise. It does not apply to TRPMD (its
  friction acts on the internal modes and reaches the centroid only through their anharmonic coupling, so there is
  no kernel to invert; use RPMD with a long `tau`, or TRPMD with a small `trpmd_lambda`, instead), nor to PILE-G or
  Bussi, which rescale globally and barely broaden lines. Checked: hydrogens in a 1642 cm^-1 trap under a 20 fs
  Langevin thermostat have a 295 cm^-1 wide line; deconvolved it is 91 cm^-1 wide at 1646 cm^-1, against 84 cm^-1
  without a thermostat (the width of a 400 fs correlation). Classical water (MACE-OFF23 small, 32 molecules): the O-H band under a 50 fs Langevin thermostat is 382 cm^-1
  wide against 319 cm^-1 unthermostatted; deconvolved, 333 cm^-1, with its centre within 10 cm^-1: the anharmonic band
  keeps part of the broadening.
- **Dense systems:** pass `rpmd(..., init="classical")` (see "Isotope free energies": free ring-polymer starting
  paths can put a light atom's bead onto another atom).
- **Infrared spectra with a polar model.** `corr.infrared_spectrum()` on an RPMD or TRPMD result
  gives wavenumbers and the relative absorption line shape from its centroid dipoles. The power spectrum above
  uses velocities and weights modes differently.

## RPMD rate constants

`rpmd_rate` gives `k = k_QTST kappa` (Craig and Manolopoulos 2005) along one Cartesian component of one atom's
centroid, `xi = q_c[atom, axis]`, with the dividing surface at `x_barrier`:

```python
from turbomace.pimd import rpmd_rate

r = rpmd_rate(atoms, model, atom=0, axis=0, x_reactant=-2.3, x_barrier=0.0, beads=48, temperature=200,
              points=12, replicas=4, sampling_steps=4000, discard=250, shooting=512, shooting_steps=240)
r.k, r.k_error              # A/fs: flux per unit reactant density along xi
r.k_qtst, r.kappa_plateau   # the two factors
r.nodes, r.mean_force       # the integrand of the centroid free-energy profile; r.delta_f = F(x_b) - F(x_r)
r.times, r.kappa            # the transmission coefficient against time
```

- **QTST:** the coordinate's centroid is frozen (`pimd(..., freeze_centroid=...)`) at Gauss-Legendre nodes
  between `x_reactant` and `x_barrier`; the internal modes and every other coordinate are thermostatted. The mean
  centroid force (`PIMDResult.centroid_forces`) integrates to the centroid free-energy difference (a Cartesian
  coordinate needs no Jacobian term). `k_QTST = (2 pi beta m)^(-1/2) exp(-beta (F(x_b) - F(x_r)))`, so
  `x_reactant` must be where the reactant is unbound along the coordinate (a scattering problem).
- **Bound reactant** (`reactant="bound"`): the nodes are a uniform grid from `x_reactant`, inside the reactant's
  wall where the centroid density is negligible, to `x_barrier`. `r.profile` is the centroid free energy on it
  (cumulative trapezoid, relative to its minimum), `r.delta_f` the centroid barrier and
  `k_QTST = (2 pi beta m)^(-1/2) / int exp(-beta (F(x) - F(x_b))) dx` a rate in 1/fs. Use enough points to
  resolve the well (compare two grids).
- **Transmission coefficient:** ring polymers sampled on the dividing surface are released with fresh momenta at
  `P T` and run as RPMD. `kappa(t) = <v0 h(xi(t) - x_b)> / <v0 h(v0)>`, towards the product side; the plateau is the
  value at the last time, so check that `r.kappa` is flat at the end.
- **The constrained ensemble:** the frozen coordinate's centroid momentum is removed after every kick and thermostat
  step, so the centroid stays exactly on the surface. A stiff umbrella would only approximate this.

### General collective variables

`cv=` replaces `atom` and `axis` with a collective variable of the centroid: `CartesianCV(atom, axis)` (the same as
`atom`, `axis`) or `DistanceCV(pairs, coefficients)`, `xi = sum_k c_k |q_c[j_k] - q_c[i_k]|`, for example the
bond-distance difference of a proton transfer from O to N:

```python
from turbomace.pimd import DistanceCV, rpmd_rate

xi = DistanceCV([(0, 1), (1, 2)], [1, -1])       # r_OH - r_HN (atoms O, H, N)
r = rpmd_rate(atoms, model, cv=xi, x_reactant=-0.8, x_barrier=0.0, beads=32, temperature=300,
              reactant="bound", points=17, replicas=8, sampling_steps=4000, shooting=512, shooting_steps=200)
```

- **Constraint:** `pimd(..., constrain_centroid=(xi, at))` holds `xi(q_c) = at` by RATTLE on the centroid. The
  centroid momentum along `M^-1 grad xi` is removed after every kick and thermostat step; after each free ring-polymer
  step three Newton steps (no host synchronisation, so the half steps stay CUDA graphs) move the centroid back onto
  the surface. The internal modes are free. `rpmd_rate` moves the input structure onto each node along
  `M^-1 grad xi`.
- **Reweighting:** the constrained ensemble weights a configuration by `Z^(1/2)`, `Z = sum_i |grad_i xi|^2 / m_i`,
  relative to the surface `delta(xi - s)` (the blue-moon factor). The mean force is
  `-dF/ds = <Z^(-1/2) (f_c . b + kB T div b)> / <Z^(-1/2)>` with `b = grad xi / |grad xi|^2`; `div b` is the
  Jacobian term, `2 kB T / r` for a distance. The flux factor `(2 pi beta m)^(-1/2)` becomes
  `(2 pi beta)^(-1/2) <Z^(1/2)>` on the dividing surface, the shooting uses `v0 = grad xi . v_c` and weights each
  trajectory by `Z^(-1/2)` of its start. For a distance `Z` is constant; for a bond-distance difference it follows
  the angle at the transferred atom.
- **Units:** `k` is per unit reactant density along `xi` for an unbound reactant, as for a Cartesian coordinate. For a
  distance between two fragments that is not the bimolecular rate; it lacks the `4 pi R^2` of the reactant's
  relative motion, which you supply.
- **Ends of the range:** `r_OH - r_HN` cannot exceed `r_ON`. As `s` approaches it the surface pinches around N,
  `r_HN` can become small, and the `1/r_HN` term of the Jacobian makes the mean force heavy-tailed: a node at
  `s = r_ON` came out 0.15-0.25 kB T high in tests. Keep the nodes and the dividing surface clear of the ends.
- **Not yet:** periodic structures (the distances are between continuous centroids) and variables other than
  linear combinations of distances.

### Kinetic isotope effects

`kinetic_isotope_effect` gives the ratio of the centroid QTST rates of two isotopologues from one batched run of the
light one (#536), by path-integral free-energy perturbation (PI-FEP; Major and Gao, J. Chem. Theory Comput. 3, 949
(2007)):

```python
from turbomace.pimd import kinetic_isotope_effect

r = kinetic_isotope_effect(atoms, model, {"H": 2.01410178}, beads=16, x_reactant=-2.3, x_barrier=0.0, atom=0,
                           axis=0, temperature=600, replicas=8, steps=6000, timestep=0.25)
r.ratio, r.error              # k_H / k_D
```

- **Method:** replicas of the light isotope run with the coordinate's centroid held at `x_reactant` and at
  `x_barrier`, as `rpmd_rate` holds it. At each point every frame's beads of the changed atoms are scaled about their
  centroids by `sqrt(m0/m1)` (`isotope_fep`'s scaled coordinates, which keep the centroid) and evaluated, giving
  `dF(x) = F_m1(x) - F_m0(x)` less a classical term that is the same at both points. For a reactant free along the
  coordinate, `k_QTST = (2 pi beta m_a)^(-1/2) exp(-beta (F(x_b) - F(x_r)))`, so
  `k(m0)/k(m1) = sqrt(m1_a/m0_a) exp(-beta (dF(x_r) - dF(x_b)))`. At `P = 1` only the prefactor remains.
- **RPMD rates:** multiply by `kappa_m0 / kappa_m1`, the transmission coefficients of `rpmd_rate` for each isotope
  (near 1 above the crossover temperature).
- **Bound reactant** (`reactant="bound"`, `points`): `k = (2 pi beta m_a)^(-1/2) / int exp(-beta (F(x) - F(x_b))) dx`
  as in `rpmd_rate`. The light isotope's profile comes from the mean centroid force on a grid from `x_reactant`
  (inside the reactant's wall) to `x_barrier`, the heavy one's from it plus `dF` at every node, and the ratio is
  `sqrt(m1_a/m0_a) int exp(-beta G_m1) / int exp(-beta G_m0)`, with a bootstrap error over the replicas.
  `r.nodes`, `r.profile` and `r.delta_f_profile` hold the grid and the profiles.
- **Collective variable** (`cv=DistanceCV(...)` instead of `atom` and `axis`, for example the bond-distance
  difference `r_OH - r_HN` of a proton transfer): the points are held by RATTLE on the centroid, as in
  `rpmd_rate(cv=...)`, which samples them with the blue-moon weight `Z^(1/2)`, `Z = sum_i |grad_i xi|^2 / m_i` at
  the light masses. The exponential averages, the bound profile's mean force (with its Jacobian term) and the flux
  factor are reweighted by `Z_m0^(-1/2)`, and the prefactor becomes the ratio of the flux factors `<Z^(1/2)>` on the
  dividing surface, each in its isotope's ensemble (the heavy one's weighted by `exp(-beta dV)`), returned as
  `r.prefactor`. For one distance `Z` is constant and the prefactor is `sqrt(mu_1/mu_0)` of the reduced masses. The
  error is a bootstrap over the replicas. `cv=CartesianCV(a, x)` is `atom=a, axis=x`.
- **Limits:** isolated structures without constraints.
- **Checked:** H against D on the Eckart barrier at 600 K (P = 16) gives 1.681 +- 0.004 against the exact quantum
  ratio 1.729 and the classical 1.414, and the ratio of two `rpmd_rate` QTST calculations is 1.676 +- 0.019; one
  bead gives the prefactor exactly. For a bound double well at 300 K (P = 16) it gives 4.61 +- 0.04 against
  4.57 +- 0.14 from two bound-reactant `rpmd_rate` calculations (prefactor 1.41). Along a collective variable, one
  distance at one bead gives `sqrt(mu_D/mu_H)` exactly. Along `r_OH - r_HN` with H in a soft trap off the O-N axis,
  where `Z` varies with the geometry, one bead gives `<Z_H^(1/2)> / <Z_D^(1/2)>` of the exact Gaussian centroid
  density on the surface within 0.05% (unweighted, the constrained runs would give 0.2% more). For a proton transfer
  along it (a double well in `r_OH - r_HN` added, bound, P = 16, 300 K) it gives 2.95 +- 0.06 against
  3.29 +- 0.47 from two `rpmd_rate(cv=...)` calculations (prefactor 1.40); PI-FEP's error is eight times smaller.
  `examples/pimd/malonaldehyde_kie.py` runs malonaldehyde's intramolecular proton transfer with a trained model:
  with MACE-OFF23 small at 300 K, 4.79 +- 0.23 at P = 16 and 5.64 +- 0.13 at P = 32 (classical 1.39). Seven A100
  runs at P = 32 to 256 (4-16 replicas, two seeds) gave 5.27-5.72 with no trend in P, so the converged value is
  5.5 +- 0.15 (mean and run-to-run spread; the bootstrap errors of single runs are about 1.5 times smaller than that
  spread). Records: `bench/baselines/pimd-kie-malonaldehyde-a100-2026-11-28/`.

Pass `shooting_steps` to estimate both RPMD transmission coefficients from the light-isotope barrier
ensemble. Each independent replica supplies its last retained path. The heavy shot starts on the
mass-scaled path with weight `exp(-beta dV)`; both ensembles include the original constrained-surface
metric when needed. Paired Maxwell momentum draws reduce the noise of the isotope ratio.
Read `result.transmission.light`, `.heavy` and `result.rpmd_ratio` against `result.transmission.times`.
Use the time interval over which both coefficients have reached a plateau. The reported `ratio_error`
is the paired standard error of the transmission ratio alone. `heavy_effective_samples` measures
the overlap among the barrier paths used for shooting.

#### Reweighting umbrella windows with MBAR

For a bound reactant, the same H/D calculation can use ordinary umbrella windows. Record the
target mass of the transferring proton alongside the light-isotope trajectories. For malonaldehyde
the atom order below follows `examples/pimd/malonaldehyde_kie.py`.

```python
from turbomace.pimd import UmbrellaWindows, umbrella, umbrella_isotope_effect

windows = UmbrellaWindows.proton_transfer(0, 2, 1, np.linspace(-1.2, 0.3, 16),
                                          kappa=6., run_dir="malon-H", stride=10)
target = molecule.get_masses()
target[2] = 2.01410178
umbrella(molecule, model, windows, beads=64, temperature=300., steps=steps,
         isotope_masses=target, checkpoint_interval=500)
# Analysis can run in another process, without PLUMED or the force model.
edges = np.arange(-1.225, 0.326, 0.05)  # zero is at the centre of a bin
result = umbrella_isotope_effect("malon-H", bins=edges, barrier=0., discard=500.)
print(result.ratio, result.error, result.barrier_shift)
print(result.bootstrap_disconnected, result.bootstrap_draws)
```

Each saved frame contains the centroid CV, the change in bead-averaged potential when the
internal coordinates are scaled by $\sqrt{m_0/m_1}$, and both square-root flux metrics.
The trajectory interval must be a multiple of the PLUMED PRINT stride. The sampler checks
the saved CVs against the corresponding COLVAR rows, including after restart. Each call
with `isotope_masses` replaces `isotope_windows.npz` with the complete set of re-evaluated
frames. A COLVAR-only trajectory lacks the bead coordinates needed to reconstruct the weights.

MBAR removes the light-isotope harmonic umbrella bias. Multiplying its weights by
$\exp(-\beta\Delta V)$ gives the heavy distribution, including for a sampled contracted potential.
The two PMFs are in eV relative to the dividing bin. The bound-reactant rate uses the probability
in the basin between the outer bin edge and the dividing coordinate, the density in the dividing bin,
and its weighted mean flux metric. `reactant_side="right"` selects the opposite basin.
For a single bead the PMFs coincide and only the flux factor contributes to the KIE.

Check `overlap` between neighbouring windows and `heavy_effective_samples` in every populated bin.
Repeat with narrower dividing bins and a larger reactant range. Circular block bootstraps preserve
correlations within each window and resample windows together when they exchange. An uncertainty is
NaN if its observable is missing in a bootstrap draw. If a resample loses the bridge between
windows, the result retains the full-data estimates and reports NaN for the profile and rate
uncertainties. `bootstrap_disconnected` counts those resamples out of `bootstrap_draws`.
A disconnected full dataset still raises an error. `last_time` records the last analysed frame in fs.

The malonaldehyde example samples the full range from the reactant wall to the dividing surface.
This short 300 K MACE-OFF23 small run starts two independent walkers at each of five umbrella
centres between −1.2 and 0 Å. It writes their trajectories and checkpoints to `malon-64`.

```bash
python examples/pimd/malonaldehyde_kie.py --method umbrella --run-dir malon-64 --beads 64 \
  --device cpu --points 5 --replicas 2 --steps 12 --timestep 0.1 --stride 2 --discard 0.4 \
  --kappa 1.5 --basin-bins 4 --bootstrap 8 --max-atoms 1024 --checkpoint-interval 4
```

Increasing `--steps` to 16 with the same directory preserved every earlier frame. Changing
to `--beads 96 --run-dir malon-96` starts a separate ensemble. At both bead counts the initial
1.2 fs produced five retained frames per walker, with all eight bootstrap draws connected.
Extending to 1.6 fs at 64 beads shifted the estimated H/D rate ratio from 2.90 to 3.17.
That short check exercises the workflow only. A sampled run with the example's defaults (13 centres with eight
replicas each, 4 ps of 0.25 fs steps per walker, 64 beads, fp64 on an A100, 28 minutes of sampling) gives
k_H/k_D = 5.48 ± 0.11 (500 fs discarded, 30-draw block bootstrap), the constrained estimator's 5.5 ± 0.15. Through
1.2, 2, 3 and 4 ps it reads 5.26, 5.38, 5.51 and 5.48. Disjoint pairs of replicas give 4.8-5.8 at 1.2 ps, and the
basin's outer edge (−1.2 to −0.9 Å) and bin count (12-48) move it between 5.0 and 5.5
(`bench/baselines/pimd-kie-malonaldehyde-umbrella-a100-2026-11-29/`).

For a two-bead radial double well at 300 K, seven umbrella centres with four independent walkers
each gave a light-to-heavy transition-state rate ratio of 1.998 ± 0.099. Separate constrained
light and heavy trajectories gave 1.800 ± 0.041 for the same dividing surface and reactant basin.
Direct quadrature gave 1.830. With one walker per centre, changing the sampling length shifted the
result by more than its within-run error. Independent walkers therefore give an additional check
on the uncertainty from reweighting rare configurations.

### Instanton rates

Below the crossover temperature `instanton_rate` gives the ring-polymer instanton rate (#143; Richardson and
Althorpe, J. Chem. Phys. 131, 214106 (2009)), where RPMD rates of deep tunnelling become less reliable:

```python
from turbomace.pimd import instanton_rate

r = instanton_rate(ts, model, beads=64, temperature=150, reactant="unbound", reactant_atoms=far)
r.k, r.crossover, r.path          # A/fs here (per unit reactant density); 1/fs for a bound reactant
```

- **Method:** the instanton is the first-order saddle point of the ring-polymer potential
  `U_N = sum_i [m/(2 beta_N^2 hbar^2) |x_i - x_(i+1)|^2 + V(x_i)]`, `beta_N = beta/N`, found by eigenvector-following
  Newton steps from a ring spread along the transition state's unstable mode, with the Hessians of the potential
  from finite differences of the forces (all beads' displaced geometries in one batched call). The rate is Eq. 22 of
  Richardson, J. Chem. Phys. 144, 114106 (2016):
  `k Z_r = (1/(beta_N hbar)) sqrt(B_N / (2 pi beta_N hbar^2)) prod'_k 1/(beta_N hbar |eta_k|) exp(-beta_N U_N)`,
  in mass-weighted coordinates, the prime leaving out the instanton's zero mode.
- A bound reactant uses a harmonic partition at its minimum. Set `rigid_rotor=True` for an isolated freely
  rotating molecule. The instanton's and the reactant's external translations and rotations are projected from
  the Hessians and integrated using the mass and principal moments of the entire bead path at $\beta/N$.
- For two isolated reactants use `reactant="fragments", fragments=[[...], [...]]`. Each index list specifies
  one molecule in a stationary, well-separated reactant geometry. Its independent centre of mass and
  rotational partition are included. Two fragments give Å³/fs, with labelled orientations for one reaction channel.
  `reactant="unbound"` retains the single-atom scattering convention in Å/fs.
  [Richardson (2018)](https://doi.org/10.1080/0144235X.2018.1472353)
- **Crossover:** at or above `T_c = hbar omega_b / (2 pi kB)` the ring collapses and the rate is refused. Converge the
  rate in `beads` (more at lower temperatures).
- **Checked:** on the Eckart barrier the rate converges in the bead number (64 against 128 within 2%) and is 0.91
  (H, 200 K), 0.88 (H, 150 K), 0.94 (D, 150 K) and 0.91 (D, 100 K) of the exact quantum rate, far above classical
  transition-state theory; the finite-difference Hessians match the analytic curvature; a bound double well's rate
  converges and exceeds the harmonic transition-state rate several-fold.
- Pass `initial_path=r.path` to continue a cyclic instanton to another temperature or bead count. The previous
  path is interpolated periodically in imaginary time.
- For both rates and splittings, use isolated structures or a nonsingular cell periodic in all three directions.
  The structures must use the same resolved masses and model inputs, such as charge, spin, external field,
  head and embedding features. A single `masses` argument can set the masses for both structures.

### Ground-state tunnelling splitting

```python
from turbomace.pimd.splitting import instanton_splitting

first = instanton_splitting(left_minimum, right_minimum, model, beads=64, temperature=75)
refined = instanton_splitting(left_minimum, right_minimum, model, beads=128, temperature=50,
                              initial_path=first.path)
print(refined.splitting, refined.action)  # splitting in eV, action / hbar
```

The end beads stay at the two stationary, symmetry-equivalent minima. Lower the temperature parameter to extend
the imaginary-time interval, and raise the bead count to converge the discretization. The fluctuation determinant
removes the time-shift mode of the optimized crossing. For one hydrogen in the quartic well
$V(x)=0.5[(x/0.5)^2-1]^2$ (eV and Å), the 160-bead, 50 K result is 72.35 μeV, versus 65.63 μeV for the two lowest
levels of an independent one-dimensional Schrödinger calculation. The result is for a single path and two wells.
[Richardson and Althorpe (2011)](https://doi.org/10.1063/1.3530589)

For an isolated, freely rotating molecule, pass `rigid_rotor=True` to project onto the rotational ground
state ($J=0$). The left well fixes the laboratory frame. The optimizer aligns the right well to the last
interior bead, and the fluctuation prefactor integrates over the endpoint orientation. Use identical atom
labelling at both wells. A 96-bead radial dimer gives 0.884324 meV against 0.884326 meV for the equivalent
one-dimensional problem at the same discretization. A four-atom pyramidal inversion gives the same splitting
when the wells are exchanged and independently reoriented. Linear molecules require a collinear path, since
a bent path has an additional continuous family of equivalent orientations. Dissociating fragments and
rotationally excited states require different boundary conditions.
[Lawrence, Dušek and Richardson (2023)](https://doi.org/10.1063/5.0155579)

## Restartable drivers

`isotope_free_energy`, `rpmd` and `rpmd_rate` take `run_dir` (#144). Every stage is a `pimd` run that checkpoints
in its own subdirectory: `sampling` for the isotope integration; `equilibration` and `dynamics` for `rpmd`;
`profile`, `surface` and `shooting` for `rpmd_rate`. Its frames go to disk with it. Calling the driver again with
the same arguments restores the finished stages, resumes the unfinished one from its last checkpoint and returns
the result of an uninterrupted run (bit for bit where `pimd` restarts are). Pass `checkpoint_interval` to
checkpoint within a stage; without it a stage checkpoints only at its end.

```python
r = rpmd_rate(atoms, model, atom=0, axis=0, x_reactant=-2.3, x_barrier=0.0, beads=48, temperature=200,
              run_dir="/runs/rate-200K", checkpoint_interval=500)   # run the same call in the next job to resume
```

`run_dir/driver.json` records the driver's arguments, and a call with other ones raises. Arguments that only shape
the analysis may change: `discard`, and `rpmd`'s `max_lag` and `select`. The stages' `pimd` configurations also
record the frozen-coordinate masks and a digest of the starting paths (`initial_beads`), so a restart cannot
continue from other ones.

## Checkpoints and restarts

With `checkpoint_dir`, the run writes a checkpoint every `checkpoint_interval` steps and at the end. Each walker
also gets a log file, `walker_<id>/log.csv`. Calling `pimd` again with the same arguments and directory resumes
from the newest checkpoint and continues to `steps`. Pass a larger `steps` to extend a finished run.

- **Contents:** a checkpoint holds the positions and momenta, the masses, the image counters, the cells, the
  thermostat's accumulated heat, the cached forces the next step starts from, and the run's versioned
  configuration (`turbomace.pimd.config.PIMDConfig`: model fingerprint, beads, temperatures, timestep, masses,
  thermostat, seed, structure ids, cadence).
- **Refused changes:** a restart refuses a configuration that would change the ensemble, the dynamics or the
  noise (for example another temperature, thermostat, model, `path_integral`, `omega_max`, fixed atoms or the
  barostat). A barostat run's checkpoint keeps its cells and the last strain derivative. The run length and
  output intervals may change. An Eco run continues on the frequency tables saved in its checkpoint; it does not
  fit them again.
- New checkpoints also record the resolved dispersion correction and the input supplied to the potential for each
  walker, including D4 charge, polar charge, spin and field, head selection and embedding features. Version 1
  recorded both models and their inputs for contracted runs. For other version-1 runs, restart checks the energy
  and forces of every surviving bead and any saved strain derivative at the checkpoint geometry before appending
  output. This checks agreement at the saved geometry only. Resume a legacy run with its original model settings.
- **Crash safety:** checkpoints are written atomically. A step directory is complete before `latest` points to
  it, so a crash leaves the previous checkpoint in force.
- **Frames on disk:** with `trajectory_interval`, each walker's frames (positions, radii of gyration, per-atom
  kinetic energies, centroid momenta and forces, steps) are appended to raw files in `walker_<id>/trajectory/`
  instead of being held in memory. The result's per-frame arrays are read from them at the end and cover the whole
  run across restarts. `turbomace.pimd.read_trajectory(checkpoint_dir, structure_id)` reads them later, and with
  `mmap=True` maps them without loading them.
  `beads_in_trajectory` and `kinetic_cv_tensors` (which adds a tensor file) cannot change on a restart.
- **Truncated output:** a restart cuts every walker's log and frame files back to their sizes at the checkpoint,
  so rows and frames written after the checkpoint are not repeated. `turbomace.pimd.read_log(checkpoint_dir,
  structure_id)` reads a whole log.
- **Same trajectory:** the noise is counter-based, so a restarted run follows the uninterrupted one. It is
  identical bit for bit when no neighbour list is involved, and agrees to rounding otherwise.

## Biases on the centroid

A bias `B` on the centroids `qbar = (1/P) sum_s q_s` enters the Hamiltonian as `H_P + P B(qbar)`. Sampled at
`exp(-beta H_P / P)`, it weights the centroid by `exp(-beta B)`: the physical bias at the physical temperature.
The force on every bead is the **full** centroid force `-dB/dqbar`, not divided by `P`. The log reports the
physical `bias` and the `bias_ext = P B` of `H_P` separately, and a window's reduced bias is `beta B`, with no
factor `P`.

A free-energy profile along a CV of the centroids is a **centroid PMF**. For a nonlinear CV it differs in
general from the profile of the same CV measured bead by bead.

`DistanceRestraint(i, j, at, kappa)` is a harmonic restraint on one centroid distance (0-based atoms; one `at`
per walker gives umbrella windows) evaluated on the device. With `pbc=True`, it uses the shortest periodic
centroid separation in each walker's current cell for both the bias and exchange acceptance. For skewed cells,
setup reduces the lattice basis once. Isotropic barostat moves preserve that basis, and exchange partners
have the same cell shape. A skew-cell run with this restraint needs a new checkpoint directory if its
previous trajectory used the older fractional-rounding convention. Orthogonal-cell runs resume normally.
`PlumedBias` drives PLUMED:

```python
from turbomace.pimd import PlumedBias

# one input per walker, each writing its own absolute paths
inputs = ["/runs/pt/window_000/plumed.dat", "/runs/pt/window_001/plumed.dat"]
res = pimd([mol, mol], model, beads=16, temperature=300, timestep=0.25, steps=50000,
           bias=PlumedBias(inputs), checkpoint_dir="/runs/pt/checkpoint", checkpoint_interval=1000)
```

Each context writes a PLUMED log beside its input, with the input's name and the suffix `.log` (`plumed.dat` gives
`plumed.log`, `w0.dat` gives `w0.log`), so inputs may share a directory. Pass `logs=[...]` to choose the paths.

with, for an isolated donor-H-acceptor (one-based atoms 1, 2, 3):

```text
UNITS LENGTH=A ENERGY=eV TIME=fs
dh: DISTANCE ATOMS=1,2 NOPBC
ah: DISTANCE ATOMS=3,2 NOPBC
pt: COMBINE ARG=dh,ah COEFFICIENTS=1,-1 PERIODIC=NO
umbrella: RESTRAINT ARG=pt AT=0.0 KAPPA=1.0
PRINT ARG=pt,umbrella.bias STRIDE=10 FILE=/runs/pt/window_000/COLVAR
```

### PLUMED contexts and units

- **Contexts:** every walker gets its own PLUMED context. It is never shared between walkers and never called
  concurrently.
- **Exchanged data:** each step, the walker's centroids are copied once from the device into the context's
  float64 host buffers, together with the isotope masses and, for periodic walkers, the cell. The forces come
  back to the device.
- **Units:** the exchanged arrays are in Å, eV, fs and amu. The `UNITS` line of the input only sets the units of
  the input and output files. PLUMED gets the physical `kB T` (`setKbT`).
- **eV in the input:** the MD energy unit handed to PLUMED is PLUMED's own eV (96.48530749925792 kJ/mol), so an
  input written in eV means exactly that many eV. ASE's eV is 2.6e-7 larger, which matters only for inputs
  written in kJ/mol.
- **Virial:** PLUMED's virial is the strain derivative `+dB/dstrain`, the engine's convention; this is checked by
  finite differences. It is kept for a future NPT; at fixed cell it is not used.

### Tested input subset

Only these actions are accepted; anything else raises before PLUMED starts:

| Action | Keywords |
| --- | --- |
| `UNITS` | `LENGTH`, `ENERGY`, `TIME` |
| `DISTANCE` | two `ATOMS`, `NOPBC` |
| `COMBINE` | `ARG`, `COEFFICIENTS`, `POWERS`, `PARAMETERS`, `PERIODIC=NO` |
| `RESTRAINT` | `ARG`, `AT`, `KAPPA`, `SLOPE` |
| `PRINT` | `ARG`, `STRIDE`, `FILE`, `FMT` |
| `METAD` | `ARG`, `SIGMA`, `HEIGHT`, `PACE`, `BIASFACTOR` (> 1), `TEMP` (must equal the physical temperature), `FILE`, `FMT`: fixed-width, fixed-pace well-tempered metadynamics |
| `ENDPLUMED` | |

Rejected keywords and actions include adaptive hills (`ADAPTIVE`), grids (`GRID_*`), multiple or shared walkers
(`WALKERS_*`), `ACCELERATION`, `CALC_WORK`, `CALC_RCT`, `INTERVAL`, `TAU`, `COMPONENTS`, `INCLUDE`, `RESTART` (restarts are managed by
`pimd`), charge- or energy-dependent CVs, and any other action or keyword. Every `FILE` must be an absolute path,
and no two walkers may write the same file: a relative path would resolve against the process directory, which
every walker shares. Inputs that need the potential energy are also refused at run time (`isEnergyNeeded`).

### Step lifecycle and restarts

1. **Startup:** at step 0 the model and the bias are evaluated once and PLUMED makes one update.
2. **Each step:** after the model's forces (including any out-of-memory retry), the bias is evaluated once
   (`performCalcNoUpdate`). The step then finishes (second kick, thermostat) and PLUMED makes exactly one
   `update`. The centroids reach the host in one copy per step, which also carries the non-finite check. The force that was used is cached and never recomputed.
3. **Checkpoint steps:** PLUMED is asked to flush (`doCheckPoint`) before the calculation. The checkpoint
   records the size of every PLUMED output file.
4. **Restart:** those files are cut back to the recorded sizes. The contexts restart (`setRestart`), and one
   non-propagating evaluation and update runs at the checkpoint step. Its forces are discarded in favour of the
   cached ones, and its PRINT record is listed in `<file>.continuation.json`.
   `turbomace.pimd.read_colvar` drops that record, so a restarted COLVAR reads exactly like an uninterrupted one.

PLUMED's own kernel version is read from its log and recorded in the run's configuration. A kernel other than
2.10.2 warns, since the restart protocol depends on the release. See `build_tools/README.md` for building
PLUMED 2.10.2 (`PLUMED_KERNEL`).

## Metadynamics on the centroid

Well-tempered metadynamics with a fixed hill width and pace runs through the same `PlumedBias` (one history per
walker; shared-history walkers are out of scope):

```text
UNITS LENGTH=A ENERGY=eV TIME=fs
pt: ...                      # a CV of the centroids, as above
m: METAD ARG=pt SIGMA=0.05 HEIGHT=0.01 PACE=100 BIASFACTOR=10 FILE=/runs/md/walker_000/HILLS
PRINT ARG=pt,m.bias STRIDE=100 FILE=/runs/md/walker_000/COLVAR
```

The history is checkpointed together with the ring polymers:

- **Checkpoints:** at every checkpoint step PLUMED flushes its files, and a snapshot of each HILLS file goes into
  the checkpoint with the positions, momenta, cached forces and thermostat state. A checkpoint is published only
  once both are on disk.
- **Restart:** the snapshot replaces the live HILLS file, so an older checkpoint is never resumed with newer
  hills. PLUMED then restarts and reads its hills back.
- **Bootstrap:** a non-propagating update runs at the checkpoint step. PLUMED 2.10.2's metadynamics deposits
  nothing on its first update, and the run checks that the bootstrap added no hill (it raises otherwise). The
  bootstrap's forces are discarded, and its PRINT record is excluded from `read_colvar`.
- **Fresh runs:** a fresh run makes its first PLUMED update at step 0 without a hill, then deposits at steps
  `PACE, 2 PACE, ...`.

Restarts give the uninterrupted run's hill times and counts exactly. This holds with checkpoints just before, on
and after a deposition step, and at `PACE=1`. Hill centres, heights, biases and trajectories agree to about
1e-12, because PLUMED reads the restored hills back from text. The protocol is specific to the tested release
and input subset; another PLUMED version warns.

## Umbrella sampling and the centroid PMF

`UmbrellaWindows` writes one PLUMED input per window from a template, each in its own directory and with
absolute paths. `umbrella` runs every window as a walker of one batched `pimd` call: one GPU and one force call
per step for every window and bead. It checkpoints, so calling it again after an interruption continues the run.
`umbrella_pmf` reads the windows' COLVAR files, drops restart bootstrap records, and reconstructs the centroid PMF:

```python
import numpy as np
from turbomace.pimd import PILE, UmbrellaWindows, umbrella, umbrella_pmf

windows = UmbrellaWindows.proton_transfer(donor=0, hydrogen=2, acceptor=1, centres=np.linspace(-0.9, 0.9, 13),
                                          kappa=6.0, run_dir="/runs/malonaldehyde")
umbrella(mol, model, windows, beads=16, temperature=300, timestep=0.25, steps=20000,
         thermostat=PILE(tau=50), checkpoint_interval=1000)        # call again to resume after a crash
pmf = umbrella_pmf("/runs/malonaldehyde", method="mbar", bins=np.linspace(-0.9, 0.9, 25), discard=500.0)
print(pmf.label)                                    # "centroid PMF of pt"
print(pmf.grid, pmf.free_energy, pmf.error)         # eV, bootstrap standard errors
print(np.diag(pmf.overlap, 1))                      # neighbour overlap; below ~0.03 add windows
```

- **Templates:** a template has the placeholders `{AT}`, `{KAPPA}`, `{DIR}` and `{STRIDE}`. Use
  `UNITS LENGTH=A ENERGY=eV` so that `KAPPA` is in eV per CV unit squared.
- **The run directory is enough:** `windows.json` holds the centres, force constants, CV, stride and template, and
  `umbrella` adds the run's temperature, beads, timestep and checkpoint directory on its first call. A later job
  resumes with `umbrella(mol, model, UmbrellaWindows.load(run_dir), ...)`, and a call with other values for those
  four raises. `umbrella_pmf(run_dir)` takes the recorded temperature, and refuses a different one.
- **Temperature:** all windows share one physical temperature, and the reduced bias of window `k` is
  `beta B_k`.
- **Analysis:** `turbomace.pimd.free_energy_profile` does the same analysis on any CV series with any bias
  function.
- **Correlation:** each window's series is thinned to roughly independent samples using its statistical
  inefficiency (`decorrelate=False` keeps every sample).
- **Methods:** MBAR (Shirts and Chodera 2008, solved by Newton's method) and histogram WHAM (Kumar et al. 1992)
  give the profile.
- **Errors:** the error is a bootstrap over the thinned samples.
- **Overlap:** the MBAR overlap matrix shows whether neighbouring windows overlap. Windows that fall into groups
  with no overlap at all, or a window left without samples, raise `ValueError` naming them.
- **Equilibration:** establish it, for example by comparing profiles from the first and second halves.
- **Unbiased averages:** other observables from biased windows need reweighting with the MBAR weights.

`examples/pimd/umbrella_restart.py` runs the full workflow on malonaldehyde with MACE-OFF23 small (13 windows,
16 beads), interrupting and resuming it halfway.

## Driving i-PI with TurboMACE forces

`turbomace-ipi` (or `python -m turbomace.ipi`, or `turbomace.ipi.serve` from Python) answers an i-PI server's force
requests with a TurboMACE model, through ASE's implementation of i-PI's socket protocol. This route also provides
i-PI methods such as anisotropic and flexible-cell barostats and PIGS.

```bash
i-pi input.xml &                                    # <ffsocket mode='unix'><address>driver</address></ffsocket>
turbomace-ipi --model model.tmace --structure init.xyz --unix driver --device cpu
```

- `--structure` gives the species in i-PI's atom order (any ASE-readable file); positions and cell come with each
  request. The virial is returned for periodic structures (`serve(..., stress=)` overrides it, as in `compute`;
  `virial=` is the older name and still accepted).
- `serve(model, ...)` takes the load options of `turbomace.load` (`device`, `precision`, `radial`, `spline_tol`,
  `dispersion`, `elements`, `spline_mem_budget`, `num_threads`, `head`) for a model given as a path, by the ASE calculator's
  rule (#474); `turbomace-ipi` has `--device` and `--precision`.
- **Speed:** each request is one bead, so the batching of `turbomace.pimd` is lost, and i-PI's server loop, not the
  force call, limits the rate. Water molecule, P = 32, MACE-OFF23 small fp64, PILE-L at 300 K and 0.25 fs, 400 steps
  (`python -m bench.pimd_ipi --system molecule`; A100 80 GB PCIe, main 71bf968, 16 November 2026,
  `bench/baselines/pimd-a100-80gb-2026-11-16/`):

  | Forces | Bead evaluations/s |
  | --- | --- |
  | i-PI 3.3.1 + 1 `turbomace-ipi` client on the GPU | 655 |
  | i-PI 3.3.1 + 4 clients on the GPU | 492 |
  | `turbomace.pimd` on the GPU, 1 / 8 / 64 walkers | 40,279 / 200,256 / 609,406 |

  Use the client for what only i-PI does; use `turbomace.pimd` otherwise.
- **Agreement:** i-PI at P = 32 served by four clients matches `turbomace.pimd` on the potential and the
  centroid-virial kinetic energy of a water molecule (`tests/pimd/test_pimd_ipi.py`, `slow`, with `TM_IPI` and
  `TM_PIMD_MODEL`).

## Reproducibility and batching

- **Structure ids:** the random numbers depend only on `(seed, structure id, normal mode, atom, step)`. A walker
  therefore draws the same noise whether it runs alone or beside others, and whether its beads share one force call
  or are split into microbatches.
- **Batching:** splitting into microbatches leaves trajectories unchanged bit for bit. Running a walker beside
  others changes only the rounding of the normal-mode products.
- **Failures:** a walker whose energy or forces become non-finite, or whose largest bead force passes 1e4 eV/A (a
  runaway, for example a bead on top of another atom; `RUNAWAY_FORCE` in `turbomace.pimd.driver`), stops and is
  marked `failed`, and the other walkers continue. Its `atoms` are the input structure (as in `md`) with the masses used, its `beads` and
  `bead_momenta` the state at which the model (or the bias) returned the non-finite value, its `energy` NaN, and
  `steps` counts the steps completed before that. The checkpoint keeps these, so a restarted run returns the same
  result for the failed walker, and a per-walker bias (one `at` per walker, or one PLUMED input per walker) keeps
  each surviving walker's own value. A bias object is not changed by a run, so one can drive several calls.
- **Fewer host syncs:** on CUDA the half steps replay as CUDA graphs. Without a host-side bias, steps run in
  speculative chunks of up to `TM_PIMD_SYNC` steps (default 16 on CUDA, 1 on the CPU) with one host sync each. A
  chunk in which a step needed a neighbour-list rebuild or met a non-finite value goes back to its start, takes
  its good steps again and runs the failing step with its checks. Because the noise is counter-based and the
  engine deterministic, the trajectory is the same bit for bit as with `TM_PIMD_SYNC=1` and `TM_PIMD_GRAPH=0`.
  `DistanceRestraint` runs inside chunks; `PlumedBias` gets exactly one evaluation and one update per step, in a
  single host transfer that also carries the non-finite check and, when the bound's growth predicts no rebuild,
  the neighbour-list check.

## Accuracy checks

The tests check the following (see {doc}`../accuracy`):

- **Harmonic trap:** exact finite-`P` results for the bead variance, the potential and both kinetic estimators,
  the total energy, the centroid variance and the radius of gyration (P = 1, 4, 16, and an isotope). The
  per-atom kinetic energy of H and D in the same walker matches each mass's exact value, and its atoms sum to the
  logged `kinetic_cv`.
- **RPMD and TRPMD:** in a harmonic trap, the centroid position and velocity autocorrelations follow
  `kB T/k cos(omega t)` and `kB T/m cos(omega t)` within four standard errors at every lag; TRPMD gives the same
  centroid trajectories (the harmonic centroid is decoupled from the internal modes). For the quartic oscillator of
  Craig and Manolopoulos (2004), `V = x^4/4` at `beta = 1` and 8 (`slow` tests), RPMD's `C_xx` matches an exact
  DVR calculation at `t = 0`, stays within 5% of `C(0)` up to `t = 1.5`, and at `beta = 1` loses amplitude at long
  times, as in the paper.
- **RPMD rates:** with one bead, `rpmd_rate` reproduces classical TST on an Eckart barrier (the frozen-coordinate
  mean force is the exact force, `kappa = 1`). For a hydrogen atom on the symmetric Eckart barrier of Craig and
  Manolopoulos (2005) (`slow` tests), RPMD is within 10% of the exact quantum rate at 600 K, above the 283 K
  crossover, and within 40% at 200 K, where tunnelling raises the exact rate about 110-fold over classical TST.
  The power spectrum of a TRPMD harmonic trap has its line at the trap frequency (within half the resolution) and
  the area `kB T / m` (10%); `spectrum` of an exact cosine keeps the area to 0.2% with either window.
  `freeze_centroid` keeps frozen coordinates fixed to 1e-12, with the exact harmonic mean force `-k x0`.
  `constrain_centroid` with a `CartesianCV` reproduces `freeze_centroid` to rounding, and with a bond-distance
  difference keeps `xi` to 1e-9 and `d xi / dt` to 1e-12. Along `DistanceCV` in harmonic traps (centroids exactly
  Gaussian at any `P`), the mean force matches `-kB T r / s^2 + 2 kB T / r` (the Jacobian term resolved at every
  node) and `k_QTST` the exact value; along a bond-distance difference with an off-axis proton trap, the profile
  matches a Monte Carlo reference, and the constrained runs carry the blue-moon weight (`<Z^(-1/2)>` equals
  `1/<Z^(1/2)>` of the exact density within 2% where it changes by 36%) (`tests/pimd/test_pimd_cv.py`).
  For a bound reactant in a double well, one bead gives the classical profile and the classical TST rate; with
  P = 32 at 300 K (well `hbar omega` about 7 kB T), the centroid barrier drops from 0.25 to 0.17 eV and the QTST
  rate rises about 15-fold.
- **Isotope free energies:** the exact harmonic substitution free energy at finite `P`
  (`(kB T/2) sum_k ln((k/m1 + omega_k^2)/(k/m0 + omega_k^2))` per component). It reduces to the classical value at
  `P = 1`, tends to the quantum value as `P` grows, and has the derivative `-<K>/m`. The quadrature on the
  `m^(-1/2)` path converges (errors 7e-3, 6e-5, 5e-7, 3e-9 for 1-4 points). Sampled H -> D runs at `P = 8` and 16
  match it within four standard errors at each node and in total (about 0.1%), and `P = 1` gives the classical
  value with no sampling error.
- **Takahashi-Imada:** in a harmonic trap the TI path integral is the Trotter one with a stiffer trap, so its
  finite-`P` energies are exact derivatives of a closed-form `ln Z`; they converge as `1/P^4` (Trotter: `1/P^2`).
  Sampled hydrogens at `P = 4` (`beta hbar omega = 2.5`) give TI potential, primitive kinetic and total energies
  within one standard error of those values (0.1% from the quantum value, against 3.9% for the plain estimators),
  and a reweighted mean with equal weights is the plain mean (`tests/pimd/test_pimd_ti.py`).
- **Classical limit:** `P = 1` without a thermostat follows ASE's velocity Verlet to 1e-10, and `P = 1` with PILE
  gives the classical kinetic energy.
- **Timestep:** without a thermostat the fluctuation of `H_P` scales with `dt^2`.
- **Metal:** bead energies, forces and strain derivatives of a crystal, a molecule and a lone atom match the CPU
  engine within the spline targets (1e-6 eV/atom, 1e-5 eV/A), in one call or one call per system, with per-bead
  or centroid lists; a 20-step run follows the CPU trajectory and restarts exactly (`tests/pimd/test_pimd_metal.py`).
- **i-PI:** statistical agreement for the same potential (harmonic trap, a water molecule with MACE-OFF23
  small, and constant pressure on an LJ crystal); i-PI is used as a black-box reference.
