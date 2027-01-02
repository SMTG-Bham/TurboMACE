# Molecular dynamics

Use `MD` to run molecular dynamics for one structure or a batch of structures on the same model. You choose the ensemble (NVE, NVT or NPT) by combining a thermostat and, at constant pressure, a barostat.

## Run a simulation

This example runs 1000 steps of a 108-atom copper crystal with a 1 fs timestep and a Langevin thermostat at 300 K. The model must contain copper.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import Langevin, MD, NVT

model = tm.load("model.tmace", device="cuda", precision="fp32")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)

simulation = MD(
    model, ensemble=NVT(Langevin(friction=0.01)),
    timestep=1.0, seed=7, noise="hash", trajectory_interval=50,
)
result = simulation.run(atoms, temperature=300, steps=1000)
if result.failed:
    raise RuntimeError(f"Simulation stopped at step {result.steps}")
print(result.energy, result.log["temperature"][-1])  # eV, K
```

Without a GPU, load the model with `device="cpu"`. A `.tmace` path also works in place of `model`; it is then loaded on the CPU in fp64 unless you pass `device` and `precision` to `MD`.

`timestep` is in fs and `temperature` in K. If the input structure has momenta, they supply the initial velocities. Otherwise the driver draws Maxwell–Boltzmann velocities at the target temperature from `seed`. `noise="hash"` makes the thermostat's random numbers depend only on the seed, atom and step, so a later call can continue the same run (see below). The input `atoms` is not modified.

Pass a list of structures to run them together; you get one result per structure in input order. `temperature` can be one value or one per structure. `structure_ids` in `run` gives each structure the same initial velocities in another call or batch split.

`result.failed` is set when a structure becomes unstable (non-finite energy or forces, or an atom moving more than 10 Å in one step) or does not fit in device memory. A failed structure returns its input geometry.

## Choose an ensemble

| Goal | Ensemble |
| --- | --- |
| Check energy conservation at fixed volume | `NVE()` |
| Sample at fixed volume and temperature | `NVT(Langevin(friction=0.01))` or `NVT(Bussi(tau=100))` |
| Sample a fully periodic cell at fixed pressure | `NPT(Bussi(tau=100), CRescale(pressure=0.0, compressibility=0.006, tau=500))` |

Import ensemble components from `turbomace.md`. Thermostat times are in fs, Langevin friction in fs⁻¹, barostat pressure in GPa and compressibility in GPa⁻¹. The default ensemble is `NVT(Langevin(friction=0.01))`.

Other thermostats include `Berendsen`, `Andersen`, `GJF` and `NoseHooverChain`. Other barostats include `BerendsenBarostat`, `LangevinPiston`, `MonteCarloBarostat` and the Martyna–Tobias–Klein `IsotropicMTK`, `MTK` and `MaskedMTK`. For coloured-noise thermostats that approximate nuclear quantum effects, see [Quantum thermal baths](quantum-thermal-bath.md) and [Fitted GLE and PIGLET thermostats](piglet.md).

For a temperature ramp, import `Ramp` from `turbomace.md` and pass `temperature=Ramp(300, 600, steps=1000)` to `run`. The target moves linearly from 300 K to 600 K over 1000 steps. For constrained systems, see [Constraints and restraints](constraints.md).

## Monte Carlo cell moves

`MonteCarloBarostat` attempts a change of log volume every `interval` MD steps.
Use `anisotropic=True` to sample all six strains of a solid under hydrostatic
pressure. The five additional changes are symmetric and traceless. A fluid
has no restoring force for these shape changes, so keep its cell isotropic.
The cell can rotate over successive shape moves.

```python
from turbomace.md import Langevin, MD, MonteCarloBarostat, NPT

barostat = MonteCarloBarostat(pressure=0.1, interval=10, anisotropic=True,
                             max_dv=0.005, adapt_moves=100)
run = MD(model, ensemble=NPT(Langevin(0.01), barostat), timestep=1.0)
result = run.run(atoms, temperature=300, steps=5000)
production = result.log[result.log["step"] > 1000]
```

Here `max_dv` sets the initial width of each strain component. The proposal
adapts for 100 attempts, so discard at least the first 1,000 steps. Use
`adapt=False` to keep the width fixed.

With `aimed=True`, the virial guides the trial volume and, if requested,
the five shape components. The Gaussian proposal has initial standard
deviation `max_dv`. During warmup each strain component learns its stiffness
from changes in the strain force, including on rejected trials. The acceptance
test includes the probability of proposing the reverse move. The driver
computes the virial during MD and makes one extra force call at each trial,
keeping its forces on acceptance. The random method needs an energy call
per trial and a fresh force evaluation on acceptance. Compare independent
volume samples per second when choosing between them.

Both new modes reject strains whose Frobenius norm exceeds one and default
to a warmup of 100 attempts. They require unconstrained atoms and no PLUMED
or native bias. Standard isotropic random moves retain support for rigid
molecular scaling and PLUMED.

## Logs and trajectories

`result.atoms` holds the final positions and velocities, with a calculator holding the final energy and forces. Positions are not wrapped into the cell.

`CRescale` and `BerendsenBarostat` rescale the cell after the last force evaluation
of each step. At the end of the run, MD evaluates the model once more at the
returned positions and cell, including in domain-decomposed runs. This gives
`result.energy` and the calculator's forces and potential stress. The last log
row still reports the energy used to integrate the step, so the two energies
can differ. The extra evaluation adds no step, log row, callback or bias update.

`result.log` is a NumPy structured array with one row every `log_interval` steps (default 10) and at the last step. Its fields are `step`, `energy` (potential, eV), `kinetic` (eV), `temperature` (K), `pressure` (GPa), `volume` (Å³), `conserved` (eV) and `target_temperature` (K). Pressure and volume are NaN unless the structure is periodic in all three directions. `conserved` adds the thermostat and barostat energy to the total energy, so it should stay constant for `NVE()` and Nosé–Hoover chains. Pass `log_stress=True` to `MD` to add the 3×3 `stress` tensor in GPa.

A committee also logs the largest force deviation among its members
in `force_dev`. Running a single TurboMACE model skips loading the
committee implementation for this check.

With `trajectory_interval=N`, `result.trajectory` holds the positions every N steps as an array of shape (frames, atoms, 3) in Å. `result.trajectory_steps` gives each frame's step number. Frames store positions only, not the cell.

## Track heat exchanged with the bath

Set `track_heat=True` on `Langevin`, `GJF`, `VECLangevin`, `Bussi` or `Andersen`
to add the heat the bath **removes** to `conserved`. With this option, a
free gas at fixed volume keeps a constant sum even as its kinetic energy
fluctuates. Heat is accumulated at every step, including between log rows.
For G-JF the kinetic energies bracket the noise update, excluding the two
force kicks. Bussi uses the kinetic energy times one minus the squared velocity
scale factor.

The option is off by default to preserve existing logs and avoid extra
per-step reductions. Tracked Langevin runs use the general pre-step in
CUDA graphs. A new single-device call, including `first_step`, starts the heat
sum at zero. Analyse each uninterrupted segment separately. Domain checkpoints
include the sum. A temperature ramp, changing bias or untracked barostat
can still add work to the system.

## Estimate timestep bias

For an equilibrated fixed-volume run, compare each observable with the
change in `conserved` over a memory window. This estimates how much the
timestep shifts the mean. The example uses BAOAB with heat tracking and
two velocity relaxation times (200 fs).

```python
from turbomace.md import Langevin, MD, NVT, timestep_error

bath = Langevin(friction=0.01, track_heat=True)
md = MD(model, ensemble=NVT(bath), timestep=1.0, log_interval=5)
result = md.run(atoms, temperature=300, steps=20000)
production = result.log[result.log["step"] >= 2000]
report = timestep_error(production, timestep=1.0, friction=bath.friction)
k = report["kinetic"]
print(k.mean, k.error, k.shift, k.shift_error)  # eV
```

A negative shift means the finite-step mean is too low. Both errors are
standard errors over contiguous blocks. The method correlates the current
value with the preceding increase in conserved energy divided by kT.
`window` in fs overrides `2 / friction`. Use it to check that the estimate
has settled and choose blocks several times longer than the window. A
short final log interval is dropped. For another observable, supply
`observables={"distance": distances}` with one sample per input log row.

For a harmonic oscillator, BAOAB gives a kinetic energy smaller than
the continuous-time value by a fraction `(omega * dt)**2 / 4`. At
`omega * dt = 0.5`, a 34 fs window at friction 0.12/fs estimated a 6.0%
deficit against the exact 6.25% over twelve independent runs.
This first-order estimate can miss large shifts. Check a smaller timestep
when the shift matters for the observable. The oscillator check covers
Langevin and its G-JF equivalent. Heat accounting alone does not establish
the estimator's accuracy for non-splitting VEC dynamics, constraints,
changing targets or time-dependent biases.

### Include a Langevin piston

For NpT with a G-JF thermostat and a Langevin piston, turn on heat tracking
for **both** components. Pass the same ensemble when analysing the log.
Use a window long enough for volume and particle velocities to relax.

```python
from turbomace.md import GJF, MD, NPT, LangevinPiston, timestep_error

ensemble = NPT(GJF(0.01, track_heat=True),
               LangevinPiston(pressure=0.1, tau=400, track_heat=True))
run = MD(model, ensemble=ensemble, timestep=1.0, log_interval=10)
result = run.run(atoms, steps=50000, temperature=300)
report = timestep_error(result.log[500:], timestep=1.0, ensemble=ensemble, window=1200)
print(report["volume"].shift, report["volume"].shift_error)  # Å³
```

The piston contributes its kinetic energy, its bath heat and
`P V - N kT ln V` with V in Å³. Here N is one third of the degrees of
freedom in its force. In molecular mode the piston counts the translating
centres while the particle kinetic energy still includes rotations.
The three length pistons in anisotropic mode share the same log-volume
term. Each bath cancels the kinetic energy change between deterministic
half kicks, using the velocities already in the integrator. No extra
model evaluation is needed. Other barostats, including `CRescale`, lack
this heat accounting. Avoid the estimator for those runs.

## Choose masses for equilibrium sampling in solids

For static classical averages, a solid with light, stiffly bound atoms can benefit
from moving mass onto them. Start from a relaxed, unconstrained supercell.
`stiffness_masses` estimates the average Cartesian force constant for each
element by displacing all atoms together in random directions. It assigns
one mass per element in proportion to that stiffness, keeping the total mass
fixed. Two short Lanczos runs estimate the highest vibrational frequencies.

```python
from turbomace.md import stiffness_masses

report = stiffness_masses(atoms, model, seed=42)
print(report.old_limit_fs, report.new_limit_fs, report.gain)
print(report.relative_residuals)
sampling_cell = report.atoms if report.worthwhile else atoms
```

The two limits are estimates of the harmonic stability threshold
$2/\omega_{\max}$ for velocity Verlet at this geometry. A gain below 1.2
sets `worthwhile=False`. Finite differences use fp64 most reliably. Increase
`probes` if the masses vary between seeds and `lanczos_steps` if either relative
residual is large. The limits can be optimistic in an anharmonic crystal.
Start well below the limit and compare a shorter timestep. Check the energy,
volume and pair distributions and the number of independent samples per
force evaluation for the observable of interest.

For example, in relaxed 20-atom Mg(OH)₂ with MACE-MP-0b2 small, the estimated
limit rose from 2.84 to 7.30 fs. In eight-atom NaCl it fell from 64.54 to
64.22 fs. Both estimates use 32 probes and 16 Lanczos steps in fp64.

The copy keeps any initial velocities. Rethermalize at the new masses or
remove the momenta with `sampling_cell.set_momenta(None)` on a copy to draw
fresh velocities. Use physical masses for diffusion, spectra and other
dynamics, and for quantum statistics. For hydrogen-rich molecules see
[hydrogen mass repartitioning](constraints.md).

## Neighbour-list skin

The list reaches `r_max + skin` and lasts until an atom has moved half the
skin. On SM80 or SM100, each call moves the neighbours
inside the cutoff to the front of each atom's list, and the convolutions
read only those ([`TM_SKIN_ROWS`](../reference/configuration.md)). A wide
skin then costs little per step and saves most rebuilds.

With `skin="auto"`, models whose calls can leave the skin out this way then
use up to 2 Å. This covers fully periodic structures and batches of them,
with 8 to 65,536 atoms per call. Dense systems get a narrower skin, so that
the list averages at most 200 neighbours per atom in the densest structure.
The longer lists took 7 to 23% more GPU memory in runs of 1,280 to 6,144
atoms. Where free memory is short for a run's size, it keeps the usual width.
Models with D4, a three-body dispersion term or FourierD3, long-range terms,
exact radial functions or edge MLPs keep the usual widths. Other runs start
from 1.0 Å below 1,024 atoms on CUDA and 0.5 Å otherwise, or take the 0.64 Å
of the next two sections.
[Path-integral runs](pimd.md) follow the same rule, with 1.0 Å otherwise.
[Relaxations](relax.md) choose their width in the same way, except that
structures of 4,096 or more atoms with constraints keep the usual one.
Runs of 100,000 atoms or more on CUDA that the engine computes in
[tiles](large-systems.md) use 0.1 Å, because a list costs little there and
every pass over a tile makes its edges again.

`stats.skin` reports the width used. `TM_SKIN_ROWS=0` restores the earlier
widths, and `TM_DETERMINISTIC=1` always uses them.

## Sparse-output NVE

On SM100 the driver automatically tunes runs of at least 128 steps on
a single fully periodic, unconstrained structure of 256–32,768 atoms.
It recognises the MP-0 and MPA-0 operation sequences with a 6 Å cutoff
and spline evaluation. Use plain `NVE()`, a 1 fs step, `skin="auto"`,
`fix_com=False` and a log interval of at least 32 steps. Trajectory
output, callbacks, committees, restarts, dispersion, temperature ramps,
HMA, a numeric skin or `TM_DETERMINISTIC=1` retain ordinary scheduling.
Set `TM_MD_NVE_TUNE=0` to disable tuning. Explicit
`TM_MD_PLAN_SAFETY` settings take precedence.

Eligible runs compute the virial at logging and final steps. Below
1,024 atoms they use a planning factor of 1.15. If the largest initial
speed times the step is below 0.019 Å, they use a skin of 0.64 Å, or the
[wider one](#neighbour-list-skin) where it applies.
Check the selected width in the returned statistics. The prediction
only selects the initial width. All later list validity checks still
run. More frequent logging can make changing the captured graph costly.

## Fixed-cell NVT

On SM100, `MD(model)` can use the [same scheduling policy](#sparse-output-nve)
for constant-temperature runs with the built-in `NVT(Langevin())` or
`NVT(Bussi())`. The system, model, timestep and run length requirements
above still apply. Both settings of `fix_com` are supported and the minimum
log interval is 10 steps, the default. Temperature ramps, replica exchange
and other thermostats keep the ordinary schedule.

Below 1,024 atoms, tuned runs use the 1.15 planning factor. In fp64 they also
use a skin of 0.64 Å (or the [wider one](#neighbour-list-skin) where it applies),
or the ordinary schedule if the fastest initial atom would travel at least
0.019 Å in one step. In fp32 and mixed a narrower list is no
cheaper per call, so its extra rebuilds cost time on B200 (#1025) and the
usual skin stays. Larger systems keep their usual skin and planning factor,
and a numeric `skin` is always kept. The driver skips unused virials,
while still evaluating forces and checking the neighbour list every step.
Random draws, thermostat updates and centre-of-mass projection follow the
selected NVT integrator. Set `TM_MD_NVT_TUNE=0` to disable this schedule
independently of NVE.

## Collective motion

CUDA graph MD starts with the usual skin check. In a fully periodic
batch of up to eight systems and 2,048 atoms total, two speculative
rollbacks within 16 steps can trigger a second check for a moving cell.
For a fixed cell with `fix_com=False`, two list rebuilds within 16 steps
can trigger the same change. The second check discounts common translation
separately in each system and bounds contraction of a changing cell.

This can avoid rebuilding during drift or cell rotation. It keeps the
same cutoff, skin, snapshot and rollback procedure. The driver switches
back if frequent failures persist. Set `TM_MD_STRETCH=0` to retain the
original rebuild schedule. Deterministic mode also keeps that schedule.

## Fixed-cell neighbour checks

Fixed-cell NVIDIA CUDA runs with rebuild caching use a copy of the
Cartesian positions at each rebuild. A changed trial cell invalidates
that reference. Direct displacement checks avoid an initial matrix
inverse and can round differently near the skin threshold. To compare
against uncached preparation, set `TM_MD_REBUILD_CACHE=0` before the run.

On B200, a single unconstrained, fully periodic NVE system of up to
32,768 atoms can use CUDA kernels for force and speed checks and the
standard seven log values. Larger eligible systems use several blocks
to save the state and advance a step. The driver combines their skin
bounds before it accepts the step. Stress logging, additional estimators
and other ensembles retain the ordinary checks. Set `TM_MD_FUSED=0`
for the tensor implementation. Force evaluations still use the selected
model and precision.

The single-system NVE path can call CUB directly for the total mass and
kinetic energy. It runs on the current CUDA stream. If no deterministic
segment offsets are available or the requested workspace exceeds 256 bytes,
the driver uses the tensor reduction. A fused launch resets the step
number and snapshot slot before each eligible chunk.

For short runs in fresh processes, include the first radial table in
your timing. On B200, compare the [table preparation paths](compute.md#preparing-a-cuda-model)
using independent processes for each configuration.

## Continuing a run

To continue the example above, pass the returned atoms and the number of steps already completed. `steps` is the number of **additional** steps.

```python
continued = simulation.run(
    result.atoms, temperature=300, steps=1000, first_step=result.steps,
)
```

Reuse the same `MD` object, or one with the same seed, timestep, ensemble and `structure_ids`. With `noise="hash"`, the stateless thermostats (`Langevin`, `Bussi`, `Berendsen`, `Andersen` and `GJF`) reproduce one unbroken run to rounding (bit for bit on CUDA only with `TM_DETERMINISTIC=1`; see [Accuracy](../accuracy.md)). With `noise="torch"`, the random stream restarts on each call and repeats the first call's noise. Nosé–Hoover chains, barostat momenta and Monte Carlo step sizes restart with each call. `first_step` is unavailable with replica exchange and with `domains`; a `domains` run continues from its checkpoints instead (see [Simulate very large systems](large-systems.md)).

## Call the model every few steps

`MD` can integrate an inexpensive fitted model at every step and evaluate the
full model only every `full_every` steps. The difference between the two enters
as an impulse at those steps (multiple time stepping, also known as r-RESPA).
Fit the fast model once per system and temperature, on a few hundred atoms:

```python
import turbomace as tm
from turbomace.md import MD, NVT, Langevin, fit_fast_model, sample_frames

model = tm.load("model.tmace", device="cuda")
# 3,000 ordinary steps of an equilibrated cell, then 48 more evaluations and a linear fit
frames = sample_frames(model, small_cell, temperature=300, timestep=1.0)
fast = fit_fast_model(model, frames)
print(fast.program.meta["fast_fit"])  # force_error, change_error on held-out frames
fast.program.save("fast.tmace")

md = MD(model, fast_model=fast, full_every=6, timestep=1.0, log_interval=60,
        ensemble=NVT(Langevin(friction=0.01)))
result = md.run(large_cell, temperature=300, steps=60_000)
print(result.log["fast_error"].max())
```

`fast_model` also accepts a path or any other loaded TurboMACE model on the same
device, but not a member of the model itself. The fitted form is a one-layer MACE
model with products of two and a 6 Å cutoff. `cutoff=5.0` makes its steps about
a third cheaper. In metals and water the fit stays as good, in ionic crystals it
gets worse. It holds no list of bonds, so atoms may diffuse and react as far as
the frames cover it.

Lengthen the ordinary time step first. It needs no fit, and this option gains
only against the longest ordinary step that is accurate enough for you.

The full model still decides which step is allowed. Its difference from the fast
model must change little over `full_every * timestep`, and an impulse whose period
is a half or a third of a vibration can feed energy into it. Treat
`full_every * timestep` as a new time step and test it:

1. Run `NVE()` from an equilibrated state and compare the drift and scatter of
   `conserved` with an ordinary run.
2. Increase `full_every` until they degrade, then step back.
3. Compare the observables you need with an ordinary run.

A thermostat hides such heating. Do not skip the first step for `NVT` production.

On a B200 the option was
[compared with the longest ordinary step](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/fast-model-md-2026-12-29.md)
that kept the energy, temperature and structure within fixed limits. It was 1.1
to 1.4 times faster for water with MACE-MPA-0, about as fast for copper, slower
for SrTiO₃, and unsafe for water with MACE-OFF23 small.

`result.log["fast_error"]` is the size of the difference relative to the full
forces, mass weighted. If it rises above the fitted `force_error`, the run has
left the conditions of the frames. Sample there and fit again.

Energies, forces, stress and pressure in the log and the result are those of the
full model. They exist at its steps only, so `steps`, `first_step` and
`log_interval` must be multiples of `full_every`. Trajectory frames can fall on
any step. The option runs `NVE` and `NVT` with `Langevin`, `Bussi`, `Berendsen`,
`Andersen` or `NoseHooverChain` at a fixed cell, in batches and with constraints,
on the CPU and on CUDA. Barostats, `hma`, `bias`, `exchange`, `domains` and
`MultiGPU` are refused.

To repeat the fit, the timing and the comparison with ordinary runs on your own
system, use `turbomace bench fast-model-md`.

### Evaluate D4 or the three-body term every few steps

D4, and D3 with the three-body term, can take many times as long as the model on CUDA. Their forces are small and
change slowly, so they can be the part that enters every few steps. The fast model is then the same model without the
correction, and needs no fit. Give its file again, and one copy of the model in memory serves all steps:

```python
model = tm.load("model.tmace", device="cuda", dispersion=tm.Dispersion(model="d4", method="pbe"))
md = MD(model, fast_model="model.tmace", full_every=4, timestep=0.5, log_interval=40, ensemble=NVE())
```

Milliseconds of an MD step on a B200 with MACE-MPA-0 medium in `fp32`:

| Structure | D4 every step | Every 2 | Every 4 | Without D4 |
| --- | ---: | ---: | ---: | ---: |
| water, 192 atoms | 5.3 | 2.8 | 1.6 | 0.3 |
| SrTiO₃, 625 atoms | 10.8 | 5.6 | 3.0 | 0.4 |
| SrTiO₃, 5,000 atoms | 87.1 | 45.2 | 24.4 | 1.8 |
| water, 12,288 atoms | 284 | 144 | 77.3 | 4.6 |

Energies, forces and stress in the log hold the correction. `fast_error` is its share of the forces, usually below 1%.
With O–H bonds keep `full_every * timestep` at 2 fs or less. An interval close to half the period of the fastest
vibration, about 4.5 fs for O–H, feeds energy into it even though the correction itself changes slowly. In NVE runs of
192 atoms of water over 5 ps with steps of 0.5 fs, the energy drifted by 4, 2 and 1 µeV per atom and ps with D4 every
step, every 2 and every 4 steps, and by 19 with D4 every 8 steps.

## Check a force split for liquids

The CPU benchmark `turbomace bench liquid-mts` fits a short-range pair
potential to forces and their changes on saved trajectories. It checks
the residual on independent trajectories and can test symmetric
residual kicks against full Verlet at the same masses.
[Water and aluminium measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/liquid-mts-cpu-2026-12-26.md)
show the cost of generating the fit, and where energy drift or
resonance rules out longer steps. This is an experimental benchmark.

For intact water ordered as O,H,H triples, `--water` fits coupled stretches
and bending within each molecule. On a
[24-atom CPU check](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/water-split-2026-12-29.md)
this allowed a full call every 2 fs at ordinary masses. With repartitioned
hydrogen the simpler pair fit passed at the same spacing as the coupled
fit and ran faster. Include the label and fit costs when comparing runs.

The option `--water-sites .12 .15` also fits forces between shifted sites
on different molecules. Use `--all-images` when the cutoff exceeds half
the shortest side, up to one shortest side. On [two further starts](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/water-sites-2026-12-29.md)
a 4 Å cutoff with these sites halved the force error relative to pairs.
The extra work per inner step left both methods close in CPU time at
ordinary masses. Recheck the step and the cost on your system.

For water and aluminium, evaluate the [saved NVE trials](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md#screen-a-liquid-force-split)
with `turbomace bench liquid-mts --assess`. Use independent starts and a
direct reference for each. The check compares the kinetic temperature
and spectra at common sample times, plus the inner position changes
between the outer force evaluations. A short run can reject an unstable
split. Establish long-time transport and cost separately.

For a separate estimate of how many consecutive Langevin steps a single
batch might cover, use
[`turbomace bench liquid-mts --windows`](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md#estimate-batches-of-consecutive-langevin-steps).
It compares three predictors along the same full-force trajectory.
The [water and copper measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/langevin-windows-2026-12-29.md)
give the cost each batch would have to meet. Add `--walkers` to compare
against the same number of independent trajectories. In the
[matched CPU runs](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/langevin-walkers-2026-12-30.md),
independent trajectories gave higher aggregate force throughput at every
tested width of eight or more. Production MD is unchanged.

## Opt-in quartic NVE

Use {py:class}`turbomace.md.QuarticNVE` for an equilibrated, fixed-cell diamond crystal.
Ordinary `MD` never selects it automatically. The driver fits a conservative approximation to the
full potential once. Each 8 fs interval uses eight 1 fs inner Verlet steps and symmetric kicks from
the difference between the full and fitted forces. This changes the trajectory. The energy,
forces and stress returned at the final position come from the full model.

The implementation accepts the qualified MPA-0 medium program on CUDA in fp64 with a 6 Å
cutoff, default spline settings and no dispersion. The tested file has SHA-256
`786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f`.
The driver checks operations, element order and numerical weights independently of
the file format. Other exports may be rejected. Use natural masses and an unstrained,
fully periodic 8 by 8 by 8 repeat of the ASE cubic diamond cell in its original order.
Use 5.43 Å for Si or 5.658 Å for Ge. The 4,096 atoms must have no constraints.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import MD, NVE, QuarticNVE

model = tm.load("mpa0.tmace", device="cuda", precision="fp64")
reference = bulk("Si", "diamond", a=5.43, cubic=True) * 8
# Prepare a moving state with the ordinary full-force driver.
start = MD(model, ensemble=NVE(), timestep=1.0, seed=17, fix_com=True).run(
    reference, temperature=600, steps=512,
)
if start.failed:
    raise RuntimeError("Initial MD failed")
split = QuarticNVE(model, reference)
result = split.run(start.atoms, steps=6000)  # 48 ps
print(result.energy, result.log["temperature"].mean())
```

Supply unwrapped coordinates and velocities with zero centre-of-mass motion. The example
starts on the perfect lattice, so kinetic energy transfers to lattice vibrations during
preparation. Check the resulting temperature before production. The input guard of 700 K
is an instantaneous kinetic ceiling. See [accuracy](../accuracy.md#quartic-integration)
for the tested temperatures and observables.

Reuse the prepared object sequentially with the same model. To continue, pass
`result.atoms` to another call. Each call starts its own log and energy check.
`steps` counts outer intervals, including when using
`observe(step, positions, velocities)` to record a trajectory. Observers receive copies
in ASE units at step zero and at every outer endpoint. The log contains potential,
kinetic and total energy in eV and kinetic temperature in K. Pressure and target
temperature are unavailable. Keep observations provisional until the run succeeds.

If the fixed neighbour list loses coverage or a numerical guard trips, the call raises.
Discard the failed segment and restart with ordinary `MD` from the last accepted state.
Use ordinary `MD` for other cells, models, defects, mixtures, liquids or constraints.

To investigate a different diamond cell size or potential from a source
checkout, start with `python -m bench.quartic_validation --cpu-response`.
It checks two harmonic force derivatives. The separate `--experimental`
CUDA trial keeps the public driver's energy and displacement checks.
See the [CPU measurements and CUDA procedure](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/diamond-response-2026-12-27.md)
for the models, cell sizes and pass criteria.

## Restrain a collective variable on the device

Pass `NativeBias` to `MD.run` to add one or more named restraints or walls.
For example, this simulation restrains the minimum-image distance between atoms
0 and 1 to 1.1 Å with a spring constant of 2 eV/Å².

```python
from turbomace.cv import Distance
from turbomace.md import NativeBias, Restraint

bias = NativeBias(Restraint(Distance(0, 1), at=1.1, kappa=2., name="bond"),
                  colvar="COLVAR")
result = md.run(atoms, steps=200, bias=bias)
```

`Wall(cv, at, kappa, side="upper", scale=1., exponent=2)` penalises excursions
above the threshold. Use `side="lower"` for a lower wall. With
`MovingRestraint(cv, steps=[0, 200], at=[1.1, 1.3], kappa=[2., 1.], name="bond")`
the centre and stiffness vary linearly between the listed steps, then stay
constant. The `bond_work` log column gives the accumulated work in eV from
changes in both parameters. Work starts at zero in each new run.

Any `turbomace.cv` variable can be restrained. For example, a lower `Wall` on
`Steinhardt(sites, r0, l=6)` keeps a superheated crystal ordered
([example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/steinhardt_wall_md.py)).
For a short comparison with and without a wall, run
`python examples/steinhardt_wall_md.py --model mp0b2-small.tmace --steps 500`.
The runs share the initial structure, temperature and random seed. Inspect
the mean Q6 over the second half alongside the bias energy. A short run
demonstrates the restraint and cannot establish a melting point.

Each term adds its CV as a log column. The `bias` column holds their total
energy, `energy` holds the underlying potential, and `conserved` includes both.
Results report biased forces and stress. The optional COLVAR output writes these
CVs, work and bias at the log stride, with time in fs. For a batch, supply a
distinct path per input structure. The CUDA step graphs include the restraint
with the integrator; trial-volume evaluations include it in their energy.

### Batch independent umbrella windows

Give each structure its own static `at` and `kappa` in input order. A scalar
shares that parameter across all structures. Both forms work with `Restraint`
and `Wall`. Lists passed to `MovingRestraint` still describe a time schedule.

This example uses a model and a periodic structure with a bond near 1.1 Å
between atoms 0 and 1. It fits a bond-distance profile at 300 K from five
independent windows. Adjust centres, spring constants, equilibration and run
length to suit the system.

```python
import numpy as np
from turbomace.cv import Distance
from turbomace.md import MD, NVT, Langevin, NativeBias, Restraint
from turbomace.pimd.analysis import free_energy_profile, harmonic_bias, read_colvar

centres = np.linspace(1.0, 1.2, 5)
springs = np.array([10., 9., 8., 9., 10.])
paths = [f"COLVAR-{i}" for i in range(len(centres))]
bias = NativeBias(Restraint(Distance(0, 1), centres, springs, name="bond"),
                  colvar=paths)
md = MD(model, ensemble=NVT(Langevin(0.02)), timestep=0.5, log_interval=10,
        noise="hash", seed=23)
runs = md.run([atoms.copy() for _ in centres], steps=20000,
              temperature=300., bias=bias)
if any(run.failed for run in runs):
    raise RuntimeError("Check the failed windows before fitting")
samples = [read_colvar(path)["bond"][401:] for path in paths]
for method in ("mbar", "wham"):
    pmf = free_energy_profile(samples, harmonic_bias(centres, springs),
                              300., bins=30, method=method)
    print(method, pmf.grid, pmf.free_energy, pmf.error)
```

Check neighbouring window overlap and convergence before interpreting the
profile. The harmonic analysis above uses a nonperiodic distance. A torsion
needs an analysis bias with the angular displacement wrapped as in the run.

For an end-to-end check, run `turbomace bench umbrella-md --model MODEL.tmace
--molecule H2O --steps 20000` or select `CO2`. It checks a short prefix
against independent trajectories, then measures overlap in both directions
between neighbouring windows and compares independently seeded profiles.
The effective sample rate is observable dependent. A bond length can decorrelate
long before its squared deviation from the mean. Check both rates and the
spread of repeated profiles before choosing a trajectory length. The
[one-thread measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/umbrella-md-cpu-2026-12-26.md)
include both rates for 10 ps trajectories.

## Bias a run on the device

See [native sampling](native-sampling.md) for bias setup, deposition schedules and restarts. [Grid metadynamics](hill-grid.md) keeps evaluation cost independent of the hill count.
For temperature and pressure ladders, see [expanded ensembles](expanded.md).

## Bias a run with PLUMED

Pass a [`PlumedBias`](pimd.md) with one PLUMED input per structure. The inputs are those of PIMD: the tested subset (`DISTANCE`, `RESTRAINT`, `METAD`, `PRINT`, ...) or `policy="passthrough"`. `ENERGY` inputs (passthrough) get the model's energy, forces and virial, as in one-bead PIMD, so a bias on the potential energy scales the model's forces and virial by `1 + dB/dE`. OPES (`OPES_METAD`, ...) runs through passthrough inputs with a kernel built with PLUMED's OPES module (`PLUMED_OPES=1 bash build_tools/install_plumed.sh`). `PlumedBias(..., backend="native")` makes each step's PLUMED calls from C++ (see `build_tools/README.md`).

```python
from turbomace.md import MD, NVT, Langevin
from turbomace.pimd import PlumedBias

result = MD(model, ensemble=NVT(Langevin(0.01)), timestep=1.0).run(
    atoms, temperature=300, steps=10000, bias=PlumedBias("plumed.dat"),
)
print(result.log["energy"], result.log["bias"])
```

- **Evaluation and updates.** PLUMED is called on the host at every step, so the run takes one step per sync (no speculative chunks or step graphs). Its force is added before constraints project the forces, and its virial `dB/dstrain` to the stress. PLUMED is updated, which writes its `PRINT` rows and deposits `METAD` hills, once per accepted step from step 0. A step taken again after a structure blew up and was dropped is evaluated again without a second update.
- **Logs and results.** The log's `energy` is the potential without the bias, the new `bias` column is the bias energy, and `conserved` includes both. `result.energy`, its forces and stress are those of the biased run; `result.bias` is the bias's part of `result.energy`.
- **Example.** [`examples/water_metad_md.py`](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/water_metad_md.py) runs well-tempered METAD on eight water molecules in one batch.
- **Cost.** On a B200 a bias adds about 0.7 ms per step at one structure (0.4 ms of it the lost speculation) and 0.8 ms at 32 structures. PLUMED runs on the host while the device computes the model's forces. On a CPU it is within a few percent ([benchmark](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/plumed-md-2026-12-16.md)).
- **What is supported.** (See the [support table](../reference/configuration.md#what-each-driver-supports) for MD and PIMD side by side.) Independent structures under `NVE`, a thermostat, a continuous barostat (which reads the bias's virial; PLUMED gets the moving box at every step) or isotropic random `MonteCarloBarostat` (its trial volumes include the bias, and PLUMED is calculated again at the accepted geometry before its update), fully periodic or isolated, at constant temperatures, on one device. Each structure keeps its own PLUMED context, so the run may split into several batches. A `Ramp` target temperature works with managed inputs without `METAD` (a static bias does not depend on the temperature).
- **What is refused, and why.** Each of these raises before PLUMED opens a file (#991):
  - **`METAD` or a passthrough input with a `Ramp` target temperature.** PLUMED takes kBT once, at setup (`setKbT`), and has no command to change it after `init`. Well-tempered `METAD` and OPES read it, so their bias would stay at the starting temperature while the thermostat follows the ramp.
  - **`domains=` and `MultiGPU`.** A structure split over ranks would need its positions gathered on one rank for PLUMED, and the bias forces and virial scattered back, at every step. Each structure's PLUMED context would also have to follow it across a `MultiGPU` split. Neither exists yet.
  - **HMA.** The harmonically mapped estimators assume configurations drawn from the canonical distribution of the potential whose forces they use. Under a bias they could apply to the biased potential (model plus bias), giving the biased system's averages, or to the unbiased one, which would need reweighting by the bias, and that is not implemented. Which of the two a run wants is not settled.
  - **Monte Carlo moves other than `MonteCarloBarostat`.** Their trial geometries would each need a PLUMED calculation without an update, as `MonteCarloBarostat`'s trial volumes get. No other move does this yet.
  - **Continuing a managed run** (`first_step` with `policy="managed"`). TurboMACE writes managed inputs' files. A restart would have to truncate them to the step, restore the hills deposited by then and check the bias energy, as the PIMD driver does, and MD's continuation carries no PLUMED state. Use `policy="passthrough", continuation=True`, where PLUMED restarts from its own files.
- **Replica exchange.** Managed inputs only. Without `METAD`, temperatures swap between structures that keep their own bias, and the acceptance reads each structure's biased energy. With `METAD` the run is parallel-tempering metadynamics (Bussi et al. 2006): input `k` belongs to the temperature structure `k` starts at, with its `HILLS`, `COLVAR` and well-tempering kBT. PLUMED is updated before each exchange; the acceptance adds each bias at the other replica's geometry; an accepted swap moves the biases with the temperatures. `METAD` with `exchange` is refused under `MonteCarloBarostat`.
- **Stop requests.** A `COMMITTOR` that reaches a basin (without `NOSTOP`) ends that structure at that step: its result has `stopped=True` (not `failed`), with its state, log and bias at that step. The other structures of its batch continue in a new batch from the same step, as after a dropped structure: the new batch evaluates their forces again, which can differ in the last bit, so with `noise="hash"` they follow the same trajectory to rounding. PLUMED decides at its calculation and keeps the request, so a calculation at a `MonteCarloBarostat` trial volume inside the basin also counts.
- **Continuing a run.** `first_step` (see [Continuing a run](#continuing-a-run)) needs `PlumedBias(..., policy="passthrough", continuation=True)`. PLUMED then restarts from its own files with its `RESTART` behaviour, so they must match step `first_step`. The continued step is evaluated without a second update, so no `PRINT` row or hill is written twice.

## Exchange temperatures between replicas

Replica exchange runs copies of a structure at a ladder of temperatures in one batch. Every `interval` steps it tries to swap the temperatures of neighbouring replicas, which helps them cross energy barriers. This example reuses `model` and `atoms` from the first example.

```python
from turbomace.md import MD, NVT, Bussi, ReplicaExchange

replicas = [atoms.copy() for _ in range(4)]
rex = MD(model, ensemble=NVT(Bussi(tau=100)), seed=7)
results = rex.run(
    replicas, temperature=[300, 350, 410, 480], steps=10000,
    exchange=ReplicaExchange(interval=100),
)
print(results[0].exchange["acceptance"])  # one rate per neighbouring pair
```

Each structure's `target_temperature` log records the temperature it holds. Replicas need the same atoms in the same order, constant positive temperatures and a thermostat. GLE and QTB thermostats are unsupported. Under NPT only `CRescale` and `BerendsenBarostat` are supported. Use `groups` in `ReplicaExchange` to run several independent ladders in one call.

### Check the exchange balance

An attempt between neighbouring temperatures is accepted with probability `min(1, exp(D))`. When both replicas are at equilibrium at their own temperatures, the acceptances of the uphill attempts (`D < 0`) sum to the number of downhill attempts (`D > 0`), within statistical error. A wrong exchange rule, or replicas that are not yet equilibrated, break this. `result.exchange` reports both sides per neighbouring pair, with a z-score from block averages:

```python
info = results[0].exchange
print(info["downhill"], info["uphill_acceptance"], info["balance_z"])
```

At the end of a run, a `TurboMACEWarning` names any pair with `|z| > 6` after at least 100 attempts. Start the replicas from equilibrated structures, because the sums include every attempt from the first. The check uses the run's own `D`. To check a run independently, recompute `D` from the logged `energy`, `volume` and `target_temperature`.

## Fixed-composition swap Monte Carlo

For an unconstrained structure with at least two elements, `SwapMonteCarlo` proposes swaps of unlike atoms at fixed composition and accepts them by the Metropolis rule. Set `md_steps` to alternate each cycle of swaps with fixed-cell Langevin dynamics.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import SwapMonteCarlo

model = tm.load("cuau.tmace", device="cuda", precision="fp32")
alloy = bulk("Cu", a=3.85, cubic=True) * (3, 3, 3)
alloy.symbols[::2] = "Au"

sampler = SwapMonteCarlo(model, seed=7)
sample = sampler.run(alloy, temperature=600, cycles=20, swaps_per_cycle=10, md_steps=5)
print(sample.accepted, sample.attempts, sample.energy)
```

The model must contain copper and gold. `sample.atoms` holds the final configuration. Each block of dynamics draws fresh velocities, so this samples configurations rather than a continuous trajectory.

### Prefetching rejected swaps

Each swap attempt costs one model call. When most swaps are rejected, set `prefetch` to evaluate several of a walker's next proposals in one call. A rejected swap leaves the structure unchanged, so the next `k` proposals can be drawn at once; the sampler uses them in order up to the first acceptance and discards the rest.

```python
sample = sampler.run(alloy, temperature=300, cycles=20, swaps_per_cycle=200, prefetch="auto")
```

- **Same chain.** Each walker's random stream is rewound to where one-at-a-time sampling would be, so the proposals, decisions and final configuration are those of `prefetch=1` given the same energies. The energies come from batches of another shape, so a decision within rounding of the Metropolis threshold can differ, most likely in fp32. This is why the default stays `prefetch=1`.
- **`prefetch="auto"`** picks `k` (at most 16) from the run's acceptance and its measured time per round. It uses `k = 1` when prefetching loses, for example at high acceptance or when many walkers already fill the device. An integer fixes `k`.
- **When it pays.** On one B200 with MACE-OMAT-0 medium, a single walker that accepts almost nothing runs about 4× faster per attempt with `k = 16`. At 91% acceptance, `k = 8` is twice as slow as `k = 1`. Several independent walkers in one call (pass a list of structures) give a similar gain without speculation, so prefetch matters most when there are few walkers. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/swap-prefetch-2026-12-15.md).
- If a prefetched call fails (for example out of memory), the sampler rewinds, halves `k` with a `RuntimeWarning` and retries. A non-finite energy is an error only for a candidate the chain uses.

### Local energy changes in large cells

A swap changes the energies of atoms near the two swapped sites only. With `local=True` the sampler evaluates just what changes, from a cache of the walker, so the cost of a swap does not grow with the cell.

```python
sample = sampler.run(big_alloy, temperature=1000, cycles=10, swaps_per_cycle=2000, local=True)
```

There are two methods. `local=True` uses stored sums on the CPU and patches on CUDA. Pass a name to choose one.

| `local=` | What a swap evaluates | Cache per walker |
| --- | --- | --- |
| `"sums"` (CPU only) | The messages that change, added to the stored message sums of each layer | Graph, features and message sums: about 43 kB per atom in fp64 and 24 kB in fp32 with 128 channels |
| `"patch"` | The atoms within two message-passing hops of either site, from the part of the graph within four hops | Graph and per-atom energies: about 2.5 kB per atom |

On MACE-MP-0 medium, the CPU swap stages follow the model's decision at load time to omit unused angular channels.
The last message sum then has 128 values per atom instead of 2,048. This saves 15 KiB per atom in fp64 and
7.5 KiB in fp32 before scratch space. On one CPU thread, [24-attempt CuNi runs](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/swap-cache-2026-12-30.md)
ran 2.20 to 3.05 times as fast. Set `TM_ZERO_PROJECTION=0` before loading to keep all channels in both engines.
The two layouts can round differently. For example, on macOS one fp32 proposal in the synthetic
swap test changed by 4.3 × 10⁻⁷ eV between layouts. Use the same layout for bitwise replay.

- **Same decisions.** The energy changes equal full evaluations to about 1e-11 eV in fp64, and to fp32's own rounding in fp32. A decision within `recheck` of its Metropolis threshold is made again from two full evaluations. So in fp64 the chain is that of full evaluations. In fp32 a decision within rounding of the threshold can still differ, as with `prefetch`, although none did in runs of 3,000 swaps at 19,652 and 42,592 atoms. The returned energies are full evaluations of the final structures.
- **When it pays on the CPU.** On four cores with MACE-MPA-0 medium in fp64, a swap in fcc CuNi takes about 35 ms with stored sums. Patches take about 340 ms, and full evaluations 0.4 s at 5,324 atoms and 3 s at 42,592. Stored sums break even at about 250 atoms and are about twice as fast at 500. A walker whose swaps change more than 70% of its features keeps the full path. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/swap-sums-2026-12-24.md).
- **When it pays on CUDA.** The neighbourhood of a swap in an fcc metal is about 6,000 atoms with a 6 Å cutoff. A B200 evaluates whole cells so quickly that patches help only from about 20,000 atoms (2.1× at 42,592). A walker whose patch is more than a third of its cell keeps the full path. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/swap-local-2026-12-15.md).
- **Costs.** The cache is built again after every MD block, which costs one or two full evaluations plus some host work. Rounding errors collect in stored sums, so they also start again after about 1,000 updates per atom.
- **Models.** It needs a TurboMACE model whose energy is a sum of local per-atom energies. Dispersion, charges, fields, multi-head selection, attention and gated readouts keep the full path with a warning, as do wrappers and other calculators.
- **With `prefetch`.** Prefetched candidates' patches go to the model in one call. Stored sums take one swap at a time, so `prefetch` does nothing there.

### Blocks of cheap swaps with one corrected energy

`SurrogateSwapMonteCarlo` samples the same fixed-site distribution with fewer model calls. A block makes `steps` ordinary Metropolis swaps on a cheap occupation energy H, then accepts the block's endpoint with the model energy and a correction for H. If the block returns to where it started, it costs no model call. The result is exact for any H, because the cheap chain is reversible for H; a poor H only lowers the acceptance. Fit H once, on a pilot set that is then discarded, and never change it during sampling.

```python
from turbomace.md import SurrogateSwapMonteCarlo

sampler = SurrogateSwapMonteCarlo("model.tmace", seed=0)
fit = sampler.fit(alloy, samples=64)          # first- and second-shell pair counts, least squares on model energies
sample = sampler.run(alloy, temperature=300, blocks=5000, steps=4, surrogate=fit)
```

- **Fixed sites.** A swap exchanges the atomic numbers of two sites. The structure must carry no other per-atom data and no constraints, and temperatures must be positive. There are no MD blocks. Any callable of the occupation can serve as H.
- **One observation per block.** `sample.energies` holds the model energy after each block, and `observe=` records your own observables.
- **Measured, not recommended yet.** On 256-atom CuNi at 300 K on a B200 with MACE-OMAT-0 medium, `steps` = 1–4 gave about 1.3–3× serial's effective samples per second for the energy and the chemical order. The spread is the uncertainty of the autocorrelation times. Longer blocks lose acceptance as the shell surrogate's error adds up. See the [baseline](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/surrogate-swap-2026-12-15.md) (`turbomace bench surrogate-swap`).

#### Independent chains in a batch

```python
samples = sampler.run_many(starts, temperature=300, blocks=5000, steps=4,
                           surrogate=fit, seeds=[1000 + i for i in range(len(starts))])
```

Give one initial structure per chain. For independent starts, shuffle occupations
separately and allow each chain to equilibrate. Pass a list of temperatures or
surrogate fits if they differ between chains. Share a shell fit only among
structures with the same ordered sites. The sampler evaluates only changed
endpoints together. Returning to the original occupation still contributes one
observation. Each result counts the model evaluations including that walker.
The recorded seconds cover the batch, so use them once for the total throughput.
Keep the same seeds when reordering walkers. A different batch shape can change
a decision near its threshold through model rounding. Check several
observables and compare independently started chains. In the
[small CuNi experiment](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/surrogate-swap-cpu-2026-12-26.md),
the longest concentration wave exposed poor mixing even where the two halves
of the pooled trace gave nearly identical means.

#### Separate decisions in large cells

With a local TurboMACE model and a fitted `ShellSurrogate`, you can try several short
blocks in the same model call. Set the region radius in Å.

```python
sample = sampler.run(alloy, temperature=600, blocks=5000, steps=4, surrogate=fit,
                     region_radius=5.4, global_interval=10, local=True)
```

The sampler shuffles the candidate sphere centres independently of the elements.
By default, for a model with $L$ message-passing layers, sites from different spheres must be
more than $2L$ graph edges apart, including across periodic boundaries.
The sampler also excludes any pair edge of the surrogate between spheres.
Each site energy can then change in response to at most one sphere. The correction
uses each sphere's own sum of site energy changes, so one rejection leaves the
other decisions intact. By default the model evaluates all site energies together.
On the CPU, `local=True` instead updates the stored message sums of the affected sites.

To pack more spheres into a cell, set `region_gap` to a nonnegative minimum gap
between sphere surfaces in Å. The centre spacing is then at least twice the
radius plus the gap. Spheres still share no sites or surrogate edges. After the
cheap proposals, trace $L$ graph edges from each **changed** site. If two
regions can affect the same site energy, join them. Each connected group gets
one correction using its total model change minus its total surrogate change.
This keeps every acceptance exact even at zero gap. Reversing any accepted
groups preserves the changed sites and hence the groups. The
[finite-state proof](https://github.com/osoulas/mace-lean/blob/2a99516080dbbac65526465bf2edda9fbde7517b/MaceLean/OverlapMoves.lean)
gives the conditions on the proposal and the site energies.

Small gaps can turn most proposals into a single decision and reduce acceptance.
Compare `sample.correction_groups` with `sample.region_proposals` and check
`sample.max_group_size`. The benchmark option `--region-gaps 0 14 17` adds these
gaps alongside the separated baseline for each radius.
In [small CPU comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/swap-overlap-2026-12-29.md),
packing in more proposals at zero gap changed fewer sites per block.
The [host timings](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/region-selection-2027-01-02.md)
separate region selection and proposal costs from complete chains with
full evaluations or stored sums.

Each sphere gets exactly `steps` random site pairs. Like pairs, repeated sites and
rejections count. Every tenth block by default uses the whole cell as one region
so distant sites can exchange elements. Setting `global_interval=None` can leave
parts of the cell at fixed composition. On a small cell only one sphere may fit.
Monitor `sample.region_attempts`, `sample.region_proposals` (changed endpoints)
and `sample.region_accepted`, and compare independent samples per second of
chemical order and long-wavelength concentration as well as energy.
Use `turbomace bench surrogate-swap MODEL.tmace --device cpu --region-radii 3 4
--region-eval both --max-rhat 1.05` to compare a single pair per sphere with
fitted proposals and to check both evaluation paths. The optional split R-hat
screen withholds rates if any observable fails or the starts are shared.
[Small CPU checks](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/surrogate-swap-cpu-2026-12-26.md)
compare the occupations block by block in a long periodic cell.

## Adsorption in a fixed host

`GrandCanonicalMonteCarlo` inserts, removes, translates and turns rigid molecules
in a fully periodic cell at fixed temperature. Supply an isolated guest with
unwrapped bonds. The run starts with an empty host.

```python
from ase.build import molecule
from turbomace.md import GrandCanonicalMonteCarlo

gas = GrandCanonicalMonteCarlo(model, molecule("CO2"), seed=17)
direct = gas.run(host, temperature=300, pressure=1.0, blocks=5000)
print(direct.counts[1000:, 0].mean())  # molecules per cell after an illustrative burn-in
```

To run an isotherm, use `pressure=[0.5, 1., 2.]` and optionally
`exchange_interval=10`. All changed endpoints share one model batch per block.
At each exchange the driver tries alternating pairs of neighbours in input
order. For two pressures it tries the pair at every exchange. The columns of
`counts` and `energies` stay with their pressures after exchanges.

Pressure is in bar. For a nonideal reservoir, pass its fugacity in bar. The ideal
activity times the cell volume is $pV/(k_B T)$. The driver subtracts the energy
of an isolated guest per molecule in the acceptance test, using the same model
unless you pass `gas_energy` in eV. Returned energies are absolute model energies.
Check adsorption energies against a reference, including dispersion where needed.

Fit a proposal on an independent set of random positions and orientations.
Each element pair has a radial function for guest–host contacts and another
for different guest molecules. The fit includes periodic images and downweights
high-energy overlaps. The stored `fit.rmse` includes those overlaps without
downweighting. Look at endpoint acceptance and loading decorrelation too.

```python
fit = gas.fit(host, samples=256, max_guests=2)
sample = gas.run(host, temperature=300, pressure=[0.5, 1., 2.], blocks=5000,
                 steps=8, surrogate=fit, exchange_interval=10)
print(sample.counts[1000:].mean(axis=0), sample.accepted, sample.model_calls)
```

You can also pass a frozen `surrogate(xyz)` returning an interaction energy
in eV. The argument has shape `(molecules, atoms_per_guest, 3)` in Å, including
the empty array. With `steps=8`, for example, the driver makes eight cheap trials
including null moves and rejections. It evaluates a changed endpoint once. The
correction uses the change of model interaction energy minus the change of
surrogate energy. The activity and insertion and deletion factors already enter
the cheap trials. Hold the surrogate and the number of trials fixed during
sampling. Check equilibration and correlation times of the loading. Insertion
into dense phases can be extremely slow even with a good surrogate.

See the [MD API](../reference/modules/md.rst) for every ensemble and option, and [Split independent structures across GPUs](multi-gpu.md) to spread structures over several GPUs.
