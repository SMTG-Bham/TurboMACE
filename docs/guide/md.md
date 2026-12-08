# Molecular dynamics

`turbomace.md.MD` runs molecular dynamics for one structure or many at once on the model's device:
NVE, NVT with a choice of thermostats, and NPT with a choice of barostats. Like {doc}`relax`, it
drives the engine directly and needs PyTorch. Structures in a batch advance together, sharing engine
calls; the speedup depends on their sizes, the model and the hardware. CPU, CUDA and Metal models are
supported. Native HIP MD is not implemented; use the {doc}`ASE calculator <interfaces>` with an ASE
integrator for host-driven HIP simulations. For quantum nuclei, see {doc}`pimd`.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import MD, NVT, Langevin

model = tm.load("model.tmace", device="cpu")          # "cuda" for a GPU
atoms = bulk("Cu", cubic=True) * (3, 3, 3)

replicas = [atoms.copy() for _ in range(4)]           # four independent replicas
simulation = MD(model, ensemble=NVT(Langevin(friction=0.01)),
                timestep=2.0, log_interval=50, seed=1)
results = simulation.run(replicas, temperature=300, steps=500)
for r in results:
    print(r.failed, r.steps, r.energy)
```

`MD` stores reusable configuration. Ensemble, timestep, seed, constraints, logging intervals and
backend settings belong in its constructor. Pass structures, temperature, step count, callback,
structure IDs and `return_stats` to `run()`; checkpoint and trajectory directories also belong to
that call. Each call creates fresh dynamics, random streams, graphs and statistics:

```python
simulation = MD(model, ensemble=NVT(Langevin()), seed=1)
first = simulation.run(replicas, temperature=300, steps=500)
second = simulation.run(replicas, temperature=600, steps=200)
```

Configuration attributes are read-only; construct another object to change settings. Native
models retain workspaces, so calls sharing a model must run sequentially. Model paths load lazily
once per configuration. An explicit existing checkpoint directory resumes saved state; merely
reusing the configuration never resumes the preceding call.

A model given as a `.tmace` path takes the options of `turbomace.load` as keywords of the configuration: `device`,
`precision`, `radial`, `spline_tol`, `dispersion`, `elements`, `spline_mem_budget`, `num_threads` and `head` (#474, #549; CPU
fp64 by default, fp32 on Metal). With a loaded model they must match its configuration or `ValueError` is raised,
and with a `SumModel`, `Electrostatics` or `MultiGPU` any of them raises (configure the models inside instead). For example `MD("model.tmace", device="cuda", precision="fp32")`.

The inputs are not modified. You get one {class}`~turbomace.md.MDResult` per structure, in input
order (one for a single `ase.Atoms`):

| Attribute | Meaning |
| --- | --- |
| `atoms` | Final structure with velocities, and a calculator holding the final energy, forces and (fully periodic structures) potential stress. Positions are not wrapped into the cell; failures return the input geometry and velocities |
| `log` | Structured array, one row per log step (below) |
| `trajectory`, `trajectory_steps` | Positions `(frames, N, 3)` and their steps, if `trajectory_interval` is set |
| `energy` | Final potential energy (eV), NaN on failure |
| `failed` | The structure blew up and was stopped (see [Failures](#failures)), or it alone did not fit on the GPU |
| `steps` | Last completed step number, including `first_step` or a resumed checkpoint's steps |

## Main options

Constructor options for `MD(model, ...)`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `ensemble` | `NVT(Langevin(friction=0.01))` | `NVE()`, `NVT(thermostat)`, `NPT(thermostat, barostat)` or `Contour(...)` |
| `timestep` | `1.0` | Time step (fs) |
| `seed` | `0` | Seed of the initial velocities and the thermostat noise |
| `log_interval` | `10` | Log every this many steps (and at the first and last) |
| `trajectory_interval` | `0` | Keep positions every this many steps (`0`: none) |
| `fix_com` | `True` | Remove centre-of-mass motion; without constraints the temperature counts `3N - 3` degrees of freedom. Constraints adjust this count ({doc}`constraints`) |
| `constraints` | `"auto"` | Constraints from `atoms.constraints`, or your own ({doc}`constraints`) |
| `skin` | `"auto"` | Verlet skin (Å) of the neighbour list: `"auto"` is 1.0 on a CUDA model when an engine call of the run has under 1024 atoms (few rebuilds; small GPU calls are not limited by their pairs) and 0.5 otherwise |
| `noise` | `"auto"` | `"torch"` for ordinary runs, `"hash"` with `domains`; see [Reproducibility and batching](#reproducibility-and-batching) |
| `log_stress` | `False` | Include the kinetic-plus-virial stress tensor in the log, in GPa |
| `hma` | `None` | `HMA(...)` adds crystal averaging estimators; see [HMA](#faster-averages-for-crystals-hma) |

Options for `simulation.run(structures, ...)`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `temperature` | `300` | Target temperature (K): one value, a `Ramp`, or one of either per structure (see [Temperature ramps](#temperature-ramps)) |
| `steps` | `1000` | Number of additional steps; a domain checkpoint resumes to this total step number |
| `first_step` | `0` | Steps an earlier call already ran (see [Continuing a run](#continuing-a-run)) |
| `structure_ids` | input indices | Stable IDs for initial velocities and counter-based noise when inputs are reordered |
| `callback` | `None` | Function receiving an `MDFrame` at each log step, for the current batch |
| `return_stats` | `False` | Return `(results, MDStats)` |
| `exchange` | `None` | `ReplicaExchange(interval, groups)` (see [Replica exchange](#replica-exchange)) |

Batch limits are constructor options described below. `checkpoint_dir`, `checkpoint_interval` and
`trajectory_dir` are `run()` options available only with `domains`; see {doc}`large-systems`.

Units follow ASE: Å, eV and amu, with velocities as `Atoms.get_velocities()` returns them.

## Ensembles

The dynamics is an ensemble object built from a thermostat and, for NPT, a barostat:

```python
from turbomace.md import NVE, NVT, NPT, Langevin, Bussi, NoseHooverChain, CRescale, MTK

nve = NVE()
nvt = NVT(Bussi(tau=100))                                          # tau in fs
npt = NPT(Bussi(tau=100), CRescale(pressure=0.0, compressibility=0.006, tau=500))   # pressure in GPa
npt_flexible = NPT(NoseHooverChain(tau=100), MTK(pressure=1.0, tau=1000))
```

**Thermostats** (`NVT(thermostat)` or the first argument of `NPT`):

| Thermostat | Arguments (units) | Use it for |
| --- | --- | --- |
| `Langevin(friction=0.01)` | friction (1/fs) | Robust sampling; the default (BAOAB integrator) |
| `Bussi(tau=100)` | time constant (fs) | Canonical sampling with gentle, global velocity rescaling; good for dynamics |
| `NoseHooverChain(tau=100, chain_length=3)` | time constant (fs) | Deterministic, time-reversible dynamics with a conserved quantity |
| `Andersen(collision_frequency=0.01)` | collisions per atom (1/fs) | Stochastic collisions with a heat bath |
| `Berendsen(tau=100)` | time constant (fs) | Equilibration only (does not sample the canonical ensemble) |
| `GJF(friction=0.01)` | friction (1/fs) | Langevin with the Grønbech-Jensen-Farago integrator; pair it with `LangevinPiston` |
| `VECLangevin(friction=0.01)` | friction (1/fs) | The Vanden-Eijnden-Ciccotti Langevin scheme, as ASE's `Langevin` |
| `MelchionnaThermostat(tau=25)` | time constant (fs) | The thermostat of the Melchionna NPT equations |

**Barostats** (second argument of `NPT`; all pressures in **GPa**, compressibilities in 1/GPa; the
structure must be periodic in all three directions):

| Barostat | Cell | Notes |
| --- | --- | --- |
| `CRescale(pressure=0, compressibility=0.45, tau=1000, anisotropic=False)` | Volume, or the full cell with `anisotropic=True` | Stochastic cell rescaling; samples NPT correctly for any compressibility estimate. A good default |
| `MTK(pressure=0, tau=1000)`, `IsotropicMTK(...)` | Full cell / volume | Martyna-Tobias-Klein, deterministic with a conserved quantity |
| `MaskedMTK(mask=(False, False, True), ...)` | Selected cell axes | For slabs and interfaces: only the masked axes change length |
| `Melchionna(pressure=0, compressibility=0.01, tau=75, mask=None)` | Full cell (no rotation) | As ASE's `NPT` (Melchionna); use with `MelchionnaThermostat` |
| `LangevinPiston(pressure=0, compressibility=0.45, tau=1000, friction=0.005)` | Volume, or the three lengths with `anisotropic=True` | Langevin piston; use with `GJF` |
| `BerendsenBarostat(pressure=0, compressibility=0.45, tau=1000, mode="isotropic")` | Volume, axes or full cell | Equilibration only |
| `MonteCarloBarostat(pressure=0, interval=25, max_dv=0.01, adapt=True)` | Volume | Monte-Carlo volume moves every `interval` steps, accepted by the Metropolis rule; needs no virial, each move costs one energy-only evaluation (plus a force evaluation when accepted). Single device only; the run syncs once per step |

With `MonteCarloBarostat`, CUDA force evaluations compute the virial only for logged pressure and the final stress.
Position constraints, atom-pair restraints and bond constraints (rigid molecules, scaled by their centres of mass)
work with it (see {doc}`constraints`, "`MonteCarloBarostat` with constraints").

**Rigid molecules, `molecular=True`.** `CRescale`, `BerendsenBarostat`, `LangevinPiston`, `MTK`, `IsotropicMTK` and
`MaskedMTK` take `molecular=False` (#514). By default every atom scales with the cell and, when
`FixBondLengths` or `FixInternals` hold molecules rigid, the pressure includes the virial of the bond constraints'
forces. With `molecular=True` the centre of mass of each bonded cluster scales instead and its atoms move rigidly with
it (bond lengths stay exact after every cell move), only the centre-of-mass velocity is rescaled, `N_f` (MTK) and `N`
(piston) count the centres, and the pressure is the molecular one: the virial of the molecules' forces and the kinetic
energy of their centres of mass. It needs bond constraints (`ValueError` without), and it is refused with `domains=`,
with fixed atoms, lines, planes or `FixCom`, and with `FixSymmetry` (`NotImplementedError`); `Melchionna` has no
molecular mode. The default path is unchanged. Molecular scaling does not run in CUDA step graphs
(`graph_safe` is false then). See {doc}`constraints`, "Molecular scaling for the time-stepping barostats".
An allocation failure during a trial or its accepted-force evaluation uses the MD driver's normal retry handling,
restoring the state and random stream from before the step.

`compressibility` is your estimate of the material's isothermal compressibility: about 0.45/GPa for
water and 0.005 to 0.03/GPa for solids. With `CRescale` it only sets how fast the volume relaxes.

Thermostats and barostats are coupling times, not instantaneous controls: a structure that is still
releasing energy (a strained or rattled start) runs hot for about one `tau`. Equilibrate before you
collect statistics.

**Contour exploration.** `Contour(ContourExploration(energy_target=None, maxstep=0.5))` is not
dynamics: it walks each structure along a surface of constant potential energy (Waters and
Rondinelli, 2021), as ASE's `ContourExploration` does. TurboMACE starts with a quarter of
`maxstep`. Set `initialization_step_scale=0.01` to match ASE 3.29's initial step.

The contour walk always uses the Frenet expansion and angle limit. Its default
potentiostat scale is `1.1 + 0.6 * parallel_drift`, and `fix_com=True` removes
translation from the walk direction.

`VECLangevin` follows the published Vanden-Eijnden–Ciccotti step. With the same
two unit normals ξ and η, both it and ASE's Langevin use the leading position
noise σh³ᐟ²(ξ/2 + η/(2√3)). At nonzero friction ASE 3.29 scales these coefficients
by (1 − γh/4) and (1 − γh/2), respectively. The zero-temperature position
difference (ASE minus TurboMACE) is −γh³(F/m − γv)/8 on the first step.

For approximate nuclear quantum statistics with single-bead NVT dynamics, use a
{doc}`fitted GLE thermostat <piglet>` or the {doc}`QTB and adaptive QTB thermostats <quantum-thermal-bath>`.
The bath guide gives the frequency range, restart requirements and a mode-resolved check for zero-point leakage.

## Initial velocities

Structures that carry momenta (for example from ASE's `MaxwellBoltzmannDistribution`, or the result
of an earlier run) keep their velocities. Others get Maxwell-Boltzmann velocities at their
`temperature`, drawn from `seed` and the structure's position in the list, so they do not depend on
how the structures are batched.

## Continuing a run

`run(..., first_step=N)` continues a run that has completed `N` steps: pass the earlier call's
`result.atoms` and the same `temperature`, and this call's steps are numbered `N + 1` to `N + steps`.

```python
from turbomace.md import Ramp

md = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, noise="hash")
ramp = Ramp(300, 1500, steps=20000)
first = md.run(atoms, temperature=ramp, steps=10000)
second = md.run(first.atoms, temperature=ramp, steps=10000, first_step=10000)
```

- Everything keyed by the step continues: a `Ramp` target, counter-based noise (`noise="hash"`), the
  log and trajectory steps, `result.steps` and step intervals (a Monte Carlo barostat's `interval`).
  The log has no row for step `N` itself (the earlier call logged it), as after a `domains=` resume.
- The velocities are taken as they are (their centre-of-mass motion is not removed again).
  Structures without velocities get them at the target temperature of step `N`.
- A `Ramp` continued this way needs its `steps`: `steps=None` spans the steps of one call, so
  `first_step` refuses it.
- Use `noise="hash"`. The `noise="torch"` generator (the single-device default) is seeded from `seed`
  for each call, so a continued call draws the first call's noise sequence again.
- Component state starts again with each call: Nose-Hoover chain and barostat momenta and the Monte Carlo
  barostat's step size. For NVT with `noise="hash"` and a thermostat that
  has no state (Langevin, Bussi, Berendsen, Andersen, GJF, VEC Langevin), two calls of `N` and `M`
  steps at the same numerical settings and batch layout give the trajectory of one call of `N + M`
  steps up to rounding. On the CPU it is the same bit for bit when
  the velocities come back from `result.atoms` unchanged. ASE stores momenta (mass times velocity), so
  for most masses a velocity can change in the last bit on the way, and the runs then agree to
  rounding. The logged pressure can differ in the last bit too: its virial is summed over the second
  call's fresh neighbour list.
- Single device and `MultiGPU` only, and not with `exchange`. `domains=` runs continue from their
  `checkpoint_dir` instead (see {doc}`large-systems`).

## Temperature ramps

To heat or cool during a run (annealing, melt-quench, a gentle warm-up), give a `Ramp` instead of a
number:

```python
from turbomace.md import MD, NVT, Bussi, Ramp

r = MD(model, ensemble=NVT(Bussi(tau=100)), timestep=2.0, log_interval=50).run(
    atoms, temperature=Ramp(300, 1500, steps=20000, hold=1000), steps=25000)
print(r.log["target_temperature"], r.log["temperature"])
```

The target of step `n` (1 for the first step) is
`start + (end - start) * clamp((n - hold) / steps, 0, 1)`: `start` for the first `hold` steps, then
linear over `steps` steps, then `end` (exactly). `steps=None` (the default) spans the rest of the run.
The components that read the target follow it with no per-thermostat settings: the thermostats
(Langevin, Bussi, Berendsen, Nose-Hoover chains, GJF, VEC Langevin, Andersen, the Melchionna thermostat)
and the barostats' temperature terms (MTK, stochastic cell rescaling, the Langevin piston's noise,
Monte Carlo acceptance). Nose-Hoover chain and MTK masses follow the target too, as in LAMMPS, so
those need a positive `start` and `end` (a ramp to 0 K raises; use Langevin, Bussi or Berendsen to
quench to 0 K). `NVE()` has nothing to follow a ramp: only the logged target moves, and it warns.
Initial velocities are drawn at `start`.

- One `Ramp` is shared by all structures; a list gives one per structure, and may mix ramps and
  constant temperatures. A batch gives each structure the trajectory of its single run, as for
  constant temperatures.
- The target depends only on the step number, so speculative chunks and CUDA step graphs follow the
  same schedule. A single-device `run` starts the ramp at its first step; with `first_step=N` it
  continues it from step `N` (see [Continuing a run](#continuing-a-run); the `Ramp` then needs its
  `steps`). A `domains=` run resumed from a checkpoint continues the ramp from the saved step: the
  checkpoint stores the schedule (start, end, hold and the resolved `steps`), and resuming it with
  another ramp, or a ramp where a constant temperature was saved or the reverse, raises `ValueError`.
  A `Ramp(steps=None)` resolves against the total `steps`, so extending such a run needs the saved
  length given explicitly (`Ramp(start, end, steps=..., hold=...)`; the error names it). Checkpoints
  written before the schedule was stored are resumed unchecked, as before.
- `conserved` is not conserved while the target moves: the thermostat does work on the system.
- `Ramp(T, T)` is the constant temperature `T`, bit for bit. On CUDA a moving target runs the
  Langevin step on the general torch kernels instead of the fused one.

## Replica exchange

Replica exchange (parallel tempering) runs copies of a structure at a ladder of temperatures and now
and then swaps the temperatures of neighbours, so the cold replicas cross barriers they could not
cross alone, while every temperature still samples its own canonical ensemble exactly. The replicas
are an ordinary batch, so a step costs one engine call for all of them:

```python
from turbomace.md import MD, NVT, Langevin, ReplicaExchange

ladder = [300 * 1.05 ** r for r in range(8)]                  # K
replicas = [atoms.copy() for _ in ladder]
md = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, noise="hash", log_interval=100)
results = md.run(replicas, temperature=ladder, steps=100000, exchange=ReplicaExchange(interval=100))

print(results[0].exchange["acceptance"])                      # per neighbouring pair of the ladder
cold = [r.log["energy"][r.log["target_temperature"] == ladder[0]] for r in results]
```

- **Inputs.** `ReplicaExchange(interval, groups=None)`: an attempt every `interval` steps, within
  each group of structure indices (default: all structures form one group). A group's ladder is its
  members' `temperature` values, which must be constant and positive; its members must have the same
  atoms in the same order. Several groups (different structures, or independent repeats) can run in
  one call; structures outside every group run as usual.
- **The rule** (Sugita and Okamoto, 1999). Attempt `a` (at step `a * interval`) pairs the ladder's
  neighbours `(0, 1), (2, 3), ...` when `a` is odd and `(1, 2), (3, 4), ...` when it is even. Two
  replicas `i`, `j` at inverse temperatures `b_i`, `b_j` with potential energies `U_i`, `U_j`
  exchange temperatures with probability `min(1, exp((b_i - b_j)(U_i - U_j)))`. The swap moves the
  targets and the thermostat's own state (a Nose-Hoover chain's variables) between the two
  structures and scales each one's velocities by `sqrt(T_new / T_old)`.
- **NpT** (Okabe et al., 2001): with `CRescale` or `BerendsenBarostat` the exponent gets
  `+ (b_i - b_j) P (V_i - V_j)`. Barostats with their own state (`MTK`, `Melchionna`,
  `LangevinPiston`, `MonteCarloBarostat`) raise `NotImplementedError`, as do `domains=` runs.
  `NVE` and `Contour` (no thermostat) and `Ramp` targets raise `ValueError`.
- **Results.** Each structure keeps its positions and moves along the ladder: its log's
  `target_temperature` is the temperature it holds at every log step (the replica-to-temperature
  map; use a `log_interval` that divides `interval` to see every swap), so the samples of one
  temperature are the log rows (or trajectory frames) where `target_temperature` equals it.
  `result.exchange` is a dict shared by a group's members: `group`, `members`, `temperatures` (the
  ladder, ascending), and per neighbouring pair `attempts`, `accepted` and `acceptance`.
- **Batches and devices.** The decisions are made on the device at the end of the step, with no extra
  host synchronisation; the random number of each attempt comes from a hash of the seed, the step,
  the group and the pair. With `noise="hash"` a group's trajectories are the same in any batch, on
  any device of a `MultiGPU` (which keeps each group on one device), and for any `TM_MD_SYNC`. A group
  always runs in one batch, even beyond `max_atoms` or `max_systems`; one that alone does not fit in
  GPU memory finishes as failed (with a warning). A replica that fails (see [Failures](#failures)) leaves its
  group; the others go on exchanging among themselves.
- **Continuing.** Pass `[r.atoms for r in results]` and
  `temperature=[r.log["target_temperature"][-1] for r in results]` with a new `seed` (see
  [Continuing a run](#continuing-a-run)): every structure continues at the temperature it held. As for
  any single-device continuation, the thermostat noise and the exchange draws start again from step 1
  of the new call, so the two calls are not bit for bit one long run, and a chain's variables start
  from zero.
- **Cost.** R replicas in one batch take less time than R runs of one structure, most for small
  structures on a GPU. MACE-OMAT-0 medium, R = 4-8: on an A100 (fp32) 1.7-2.4 times faster at 135-216
  atoms, 1.6-1.9 at 512 and 1.35-1.46 at 1080 (fp64: 1.5-1.9, 1.4-1.55, 1.15-1.2); on 16 Ice Lake
  cores 1.2-1.35 at 135-216 atoms and 1.02-1.07 at 1080. Replica exchange keeps per-structure state,
  so on CUDA the steps do not use the captured step graphs (`TM_MD_GRAPH`), which costs 1-20% against
  a plain batch of the same replicas; speculative chunks still run.

## Logs and trajectories

`result.log` has one row per log step with the fields:

| Field | Unit | Meaning |
| --- | --- | --- |
| `step` | | Step number |
| `energy`, `kinetic` | eV | Potential and kinetic energy |
| `temperature` | K | Instantaneous temperature |
| `pressure` | GPa | Pressure including the kinetic term (NaN unless fully periodic) |
| `volume` | Å³ | Cell volume (NaN unless fully periodic) |
| `conserved` | eV | Total energy plus the thermostat's and barostat's own energy: constant up to integration error for NVE, Nose-Hoover chains and MTK, a check of the time step |
| `target_temperature` | K | The thermostat's target at this step: the `temperature` given, the [ramp](#temperature-ramps)'s value, or under [replica exchange](#replica-exchange) the temperature the structure holds |
| `stress` (with `log_stress=True`) | GPa | Kinetic-plus-virial stress, shape `(3, 3)`; `-trace(stress) / 3` equals `pressure` |

To write a fixed-cell trajectory file, keep frames and turn them into `ase.Atoms`:

```python
from ase.io import write

r = MD(model, ensemble=NVT(Bussi(tau=100)), timestep=2.0, trajectory_interval=100).run(atoms, temperature=600, steps=1000)
frames = []
for pos in r.trajectory:
    frame = atoms.copy()
    frame.positions = pos
    frames.append(frame)
write("traj.extxyz", frames)
```

The in-memory trajectory stores positions only, and domain `.tmtraj` files also omit per-frame cells.
They cannot reconstruct a changing-cell NPT trajectory: `r.atoms.cell` is only the final cell.
Use an ASE NPT integrator with an ASE trajectory writer if you need positions and cells at every frame.
The calculator on `r.atoms` stores potential stress in ASE units (eV/Å³), whereas the log's stress
includes the kinetic term and uses GPa.

To watch a run as it goes, pass `callback=f`: it receives an {class}`~turbomace.md.MDFrame` at every
log step with energies, temperatures and pressures for the current batch, indexed by `frame.indices`.
The callback does not receive positions or cells.

## Faster averages for crystals (HMA)

For a crystal, the potential energy and the pressure fluctuate mostly because of the harmonic vibrations, whose
contribution is known exactly. Harmonically mapped averaging (HMA; Moustafa, Schultz and Kofke, Phys. Rev. E 92,
043303 (2015)) removes it using the forces the run computes anyway. The trajectory is unchanged, only extra log
fields are added, and their means converge with far fewer samples:

```python
from turbomace.md import MD, NVT, Langevin, HMA

relaxed = ...                                      # the relaxed crystal (positions at the lattice sites)
sim = MD(model, ensemble=NVT(Langevin()), timestep=2.0, log_interval=5, hma=HMA())
r = sim.run([relaxed.copy() for _ in range(4)], temperature=600, steps=20000)
e = r[0].log["energy_hma"]                         # same mean as log["energy"], much smaller error bar
```

| Field | Unit | Meaning |
| --- | --- | --- |
| `energy_hma` | eV | `U + (F . dr + 3 (N - 1) kT) / 2`: the potential energy estimator |
| `pressure_hma` | GPa | `dof kT / (3V) + P_vir + g (F . dr + 3 (N - 1) kT)`: the pressure estimator (NaN where `pressure` is) |
| `hma_fdr` | eV | `F . dr`, the sum over atoms of force times displacement from the lattice site; its mean is `-3 (N - 1) kT` |

`dr` is each atom's displacement from its lattice site, less its structure's mass-weighted mean displacement, `kT`
the thermostat's target, `P_vir = -tr(W) / (3V)` the potential part of the logged pressure and `dof` the degrees of
freedom of the temperature. Both estimators are the conventional ones plus a term whose mean is exactly zero, so they
are unbiased whatever the reference and the constant `g`; for a harmonic crystal they have no variance at all.

- **Reference lattice.** `HMA()` takes each structure's starting positions as the lattice sites, so start from the
  relaxed structure; or pass it, `HMA(reference=relaxed)` (one for all structures) or a list, one per structure.
  Positions are not wrapped in the single-device driver, so the displacements need no image bookkeeping.
- **Pressure.** `g = (dP / kT - N / V) / (3 (N - 1))`, with `dP = HMA(pressure_shift=...)` in GPa, the quasi-harmonic
  minus the lattice pressure. Without it (`None`) `g = 0` and only the kinetic noise is removed. Fit it on a pilot run
  with `HMA().fit_pressure_shift(results, discard=...)` and pass it to the production run (fitting on the same data
  biases the mean by about one part in the number of samples).
- **Ideal-gas term.** The paper writes `N kT / V`; the log uses `dof kT / (3V)`, the mean of the logged kinetic term
  (`(N - 1) kT / V` with `fix_com`), so `<pressure_hma> = <pressure>` for exact sampling. With a finite time step the
  logged kinetic temperature is slightly off (Langevin at 2 fs in Si: 0.4-0.6% low), and `pressure` carries that
  error while `pressure_hma`, which uses the target `kT`, does not.

**What it gains** (Si diamond, 216 atoms, MACE-OMAT-0 medium fp64, `NVT(Langevin(0.01))`, 2 fs, 8 replicas of 50 ps
per temperature, block-averaged statistical inefficiency; the means agree within one standard error):

| T (K) | Samples saved, energy | Samples saved, pressure (fitted `pressure_shift`) |
| --- | --- | --- |
| 300 | 1250x | 1.5x |
| 600 | 250x | 1.7x |
| 1200 | 33x | 1.5x |

The energy estimator removes almost all of the harmonic noise. The pressure estimator helps little for silicon: even
the best constant `g` leaves most of the pressure's variance, which `F . dr` alone cannot describe (likely because silicon's
modes have very different Grüneisen parameters; not checked). For the Lennard-Jones crystal the paper reports at
least tenfold gains for both.

Near and past melting the estimator fails as it should: in the same model at 2400 and 3000 K the crystal melts
(mean-square displacement 240-300 Å² after 20 ps), `hma_fdr` averages only 0.6-0.7 of `-3 (N - 1) kT`,
`energy_hma` is 100-140 meV/atom off the conventional mean and its standard deviation is 35-45 times larger. At
1800 K the crystal holds (0.1 Å²) and the two agree.

**Where it must not be used.** The estimators rest on the atoms staying near their lattice sites. With diffusion, a
melting or melted crystal, a phase change or atoms hopping between sites, `dr` grows without bound: the mean is
biased and the variance is larger than the conventional one. Check that `hma_fdr` stays near `-3 (N - 1) kT` and
that the atoms' mean-square displacement levels off. HMA also needs the canonical distribution at a fixed cell and a
constant target: `MD(..., hma=)` refuses `NVE`, `NPT`, a `Ramp`, constraints and `domains=` (`ValueError` or
`NotImplementedError`) and warns with `Berendsen`. The path-integral (centroid) variant and the variants for NpT and
elastic constants are not implemented. The derivation is in the docstring of `turbomace.md.hma`.

## Reproducibility and batching

Each structure advances independently, but changing a batch can change floating-point reduction
order in the engine. Stochastic thermostats also draw noise per batch by default (`noise="torch"`),
so their trajectories depend on the batch layout. With `noise="hash"`, noise is keyed by the seed,
structure ID, atom and step, independently of batching and rank count. Keep `structure_ids` stable
when reordering inputs. Identical noise does not guarantee bit-identical trajectories across devices
or batch layouts.

Repeated runs are deterministic for fixed inputs, build, device, precision, numerical settings and
batch layout. Per-structure sums use a fixed order on CUDA too (`TM_DET_SUM=0` disables that ordering).
The automatic atom budget depends on free device memory, so set `max_atoms` and `max_systems`
explicitly when reproducing a batch layout. Changes in hardware, precision, thread count or domain
decomposition can change rounding; see {doc}`../accuracy`.

Structures are packed into batches under an atom budget (`max_atoms`; by default from free GPU
memory on CUDA and 4096 atoms on the CPU) and `max_systems`. `return_stats=True` also returns an
`MDStats` with step counts, neighbour-list rebuilds, host syncs and wall time.

On CUDA the steps run ahead of the host: the neighbour-list skin and non-finite values are checked on
the GPU and read back once every few steps (at most `TM_MD_SYNC`, default 16), the largest atom speed
(see [Failures](#failures)) with the last of them. When a check fails
inside such a run of steps, the steps from the failing one on are taken again one at a time
(`MDStats.replays` counts these), so the trajectory is exactly the one of a check after every step
(`TM_MD_SYNC=1`). A chunk is also kept short when its per-step state copies (72 bytes per atom) would not fit in a quarter of the free device memory (16M atoms: no chunks). A `callback` still sees every log step.
For `NVE`, `Langevin`, `Bussi` and `Berendsen` at a fixed cell the integrator half of those steps is replayed as CUDA
graphs (`TM_MD_GRAPH=0` turns it off): same trajectory bit for bit. The single steps
between chunks (a rebuild is one) replay them too, and a fixed-cell run keeps the host-side preparation of its neighbour
searches between rebuilds (`TM_MD_GRAPH_SINGLE`, `TM_MD_REBUILD_CACHE`; same trajectories). The two halves are fused CUDA kernels for `NVE`, `Langevin` and the pre-step half of `Bussi`/`Berendsen` (`TM_MD_FUSED=0` keeps the torch kernels; same trajectories). Chunks of batches up to 256 atoms are planned with a smaller safety factor (`TM_MD_PLAN_SAFETY`; fewer host synchronisations, same trajectories bit for bit).

### Metal (Apple GPUs)

From 1024 atoms per engine call, a Metal model keeps the state of the run (positions, velocities, forces, cells and
the thermostat and barostat state) on the GPU as float32 `mps` tensors, which the engine reads and writes in place;
smaller batches keep float64 state on the CPU, which is faster there (every small GPU operation of the update costs
about 15 µs). The steps run ahead of the host as on CUDA (`TM_MD_SYNC`, default 16; no step graphs). MACE-MP-0
medium on an M1 Max, Langevin NVT, ms per step with the CPU and the GPU state: 1728 atoms 21.9 and 20.7, 4096 atoms
47.7 and 44.8, 8000 atoms 99.3 and 93.2 (the engine call is about 90% of a step).

- Covered: `NVE`; the `Langevin`, `Bussi`, `Berendsen`, `Andersen`, `GJF` and `VECLangevin` thermostats; the
  `CRescale` and `BerendsenBarostat` barostats; temperature ramps; dispersion-corrected models. Nose-Hoover chains,
  `MTK`, `LangevinPiston`, the Melchionna components, `MonteCarloBarostat`, constraints, replica exchange, HMA and
  polar models keep the CPU state.
- Precision: float32 positions carry the rounding of each drift (compensated summation), so NVE conserves energy
  as with the CPU state; the log's energies are summed in float64 from per-atom values, and the returned
  positions and velocities are float64. Trajectory frames are float32 (about 2e-6 Å at 30 Å). Positions are not
  wrapped, and float32 forces lose accuracy with the size of the coordinates (1728 Si: 3e-5 eV/Å near the origin,
  1.5e-4 eV/Å at 100 Å, 1.3e-3 eV/Å at 1000 Å), so very long runs of diffusing atoms are better on the CPU state.
- Seeded trajectories with the default noise (`noise="torch"`) differ between the CPU and the GPU state (different
  random streams), so they also change when a batch crosses the size threshold; with `noise="hash"` they agree to
  float32 rounding. Runs on the GPU state repeat bit for bit.
- `TM_METAL_STATE=cpu` always keeps the CPU state; `TM_METAL_STATE=mps` uses the GPU state at any size and raises
  `NotImplementedError` for a run it does not cover.

## Failures

A structure that blows up is stopped and returned with `failed=True` (and its input geometry), with a
warning that names the reason; the other structures of its batch go on from the step before (see below
for barostats).
A structure fails when

- an evaluation gives a non-finite energy or force;
- its positions are non-finite or farther than 1e7 Å from the origin, so the neighbour search fails;
- its cell collapses (NpT): it becomes singular (`|det| <= 1e-12`) or so thin that the list cutoff spans more
  periodic images than the neighbour search takes (2^20 along a direction and 2^31 - 1 bin offsets in all on
  GPUs; on the CPU 2^31 along a
  direction, 2^31 in all, and 2^28 image points, images times the structure's atoms, once a direction needs
  more than one image on each side, see
  {doc}`compute`), so the search fails;
- two of its atoms coincide, also through a periodic image, or come closer than 1e-6 Å, so the neighbour
  search or the engine's geometry check rejects it;
- a thermostat or barostat raises on it: a structure whose virial or cell is not finite, or whose cell is
  singular (the SVD of the anisotropic barostats, the inverse cell of the anisotropic Langevin piston);
- an atom moves more than 10 Å in one step (`|v| dt`, the velocity read after the first half kick of
  each step and at the end of the run). This catches runs whose energies and forces stay finite while
  the atoms outrun the integrator: 216 water molecules with MACE-MP-0 at 3 fs with hydrogen mass
  repartitioning went from 300 K to 1e13 K in 80 steps with finite energies.

The 10 Å limit is fixed and holds for every ensemble (NVE and `Contour` included, where there is no
target temperature). No stable run comes near it: over 3000 steps of 8 water boxes (MACE-MP-0) the
largest displacement in one step was 0.098 Å at 1 fs and 0.154 Å at 2 fs with mass repartitioning,
and 0.161 Å for water heated to 5000 K at 0.5 fs; a 10 keV hydrogen recoil at a 0.01 fs step moves
0.14 Å, the fastest hydrogen of 10^12 Maxwell-Boltzmann draws at 10,000 K 0.7 Å in 1 fs. The unstable
3 fs boxes were stopped 27-74 steps in. An atom that
moves farther than any MACE cutoff in one step crosses its neighbours without the integrator seeing
them; the cure is a smaller time step. On CUDA the speed is read with the skin check at each host
sync; a chunk whose last step is too fast is taken again one step at a time from its start, so the
failing step is the one of `TM_MD_SYNC=1`.

The neighbour searches stop at the first structure of a batch that they cannot handle, without naming
it. When an evaluation fails with an error of the search or of the engine's geometry check, each
structure is checked on its own: its cell on the host (the image count), then a search of that
structure alone with a 1e-6 Å cutoff on the batch's device. Those that fail it are stopped, and the
warning quotes the search's message (for example `neighbour list: singular cell`, or the two coincident
atoms by their index in the structure). This runs only after an evaluation has failed; normal steps do
no extra work. An error that no structure explains is raised as before. A cell thin enough that the CPU
search would enumerate more than 2^28 image points (images times atoms) is refused before the search
allocates anything (#490), so it fails its structure too. Not covered: a cell below that limit can still
make the search run out of memory (up to about 19 GB at the limit; see {doc}`compute`).

Without a barostat the structures that go on agree with a run without the failed structure to
rounding. With `CRescale` they agree only approximately: in an argon test with a structure dropped at
step 1, the survivor differed by 2e-7 Å after 20 steps. The likely cause, read from the code but not
isolated by measurement, is that the restart re-evaluates the forces at the rescaled cell, while an
uninterrupted run uses the forces from before the rescaling.

With `domains=` the same limit applies (the same constant): the ranks combine the largest `|v| dt` with
the neighbour-list skin check they already reduce every step, so every rank stops at the same step,
before anything of that step is written (checkpoints and trajectory files stay at the last good step).
`MD(..., domains=)` returns `failed=True` with a warning naming the step and the reason;
`turbomace.domain_decomposition.run_md` raises `FloatingPointError`, as it does for non-finite
values. A non-finite energy, force or position also ends a `domains=` run as failed, and so does a cell
the domains cannot follow, with a warning that names it: a slab thinner than the halo, or a cell that is
not finite, is singular or has collapsed so far that the search would reject it. Coincident atoms are
not turned into a failed result there: the neighbour search raises its `RuntimeError`. The run is a
single structure, so there is no batch to go on with. Before this test, the
3 fs box above ran over one and two domains to 1e13-1e17 K with `failed=False`.

## Constraints

Fixed atoms, rigid bonds (RATTLE), fixed lines and planes, springs and external forces work in NVE
and NVT, either from `atoms.constraints` or as TurboMACE objects; the temperature then counts only
the free degrees of freedom. Position and bond constraints also work with supported barostats and with `domains=`, and `FixSymmetry` keeps the
space group in MD. See {doc}`constraints`.

`MD(model, log_stress=True).run(...)` adds the stress tensor (GPa, kinetic plus virial, `-trace/3` is the logged
pressure) to the log as `log["stress"]`; it is off by default.

```python
from turbomace.md import FixAtoms

r = MD(model, ensemble=NVT(Langevin()), constraints=[FixAtoms(indices=[0, 1])]).run(atoms, steps=100)
```

## More GPUs and larger systems

For many structures over several GPUs, use `turbomace.MultiGPU` ({doc}`multi-gpu`). For one
structure too large for one GPU, `MD(model, domains="auto").run(atoms)` runs it over the ranks of
an already launched distributed CUDA job. Domain runs do not support `MonteCarloBarostat`, HMA or
replica exchange; see {doc}`large-systems` for launch, checkpoint and output conventions.

## Fixed-composition swap Monte Carlo

`SwapMonteCarlo` proposes one exchange of two unlike atoms' positions per walker
per attempt. It accepts downhill moves and accepts uphill moves of energy ΔE
with probability exp(−ΔE/kBT). Uniform selection of two distinct element types
and one atom of each makes the reverse proposal equally likely. Atom identities,
masses and fixed charges follow the particles.

```python
from turbomace.md import SwapMonteCarlo

mc = SwapMonteCarlo(model, seed=7)
walkers = mc.run(structures, temperature=300, cycles=20, swaps_per_cycle=10)
hybrid = mc.run(structures, temperature=300, cycles=20, swaps_per_cycle=10,
                md_steps=5, timestep=0.5)
```

Each hybrid cycle alternates a swap sweep with fixed-cell Langevin MD. Fresh
Maxwell velocities start each MD block. Each result contains the final atoms,
potential energy, attempted moves and accepted moves. Supply stable
`structure_ids` to reproduce a walker's random stream across different batches.
The driver accepts unconstrained structures with at least two elements.
