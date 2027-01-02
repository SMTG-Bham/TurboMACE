# Path-integral molecular dynamics

Nuclear quantum effects are the changes in energies, structures and isotope behaviour that come from nuclei behaving as quantum particles, through zero-point motion and tunnelling; they matter most for light atoms such as hydrogen. Use `pimd` to include them in equilibrium averages. Each atom becomes a ring of `beads` copies joined by springs, and the mean position of a ring is its *centroid*. One bead gives classical dynamics. Increase the bead count until the observable you need converges at your temperature. For a first walkthrough, see [Compare classical and quantum water](../tutorials/quantum-water.md).

## Sample an isolated molecule

Use a water-compatible potential. For this example, convert [MACE-OFF23 small](https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off23/MACE-OFF23_small.model) with `turbomace-export MACE-OFF23_small.model -o water.tmace`.

```python
from ase.build import molecule
import turbomace as tm
from turbomace.pimd import PILE, pimd

model = tm.load("water.tmace", device="cpu", precision="fp64")
water = molecule("H2O")
result = pimd(
    water, model, beads=16, temperature=300, timestep=0.25,
    steps=4000, init="free", thermostat=PILE(tau=100), seed=7,
    log_interval=10, trajectory_interval=20,
)
if result.failed:
    raise RuntimeError(f"Walker stopped at step {result.steps}")
mean, error, inefficiency = result.mean("kinetic_cv", discard=250)
corrected, corrected_error, _ = result.mean("kinetic_cv", discard=250, reweight="ti")
print(mean, error)  # ordinary estimate and standard error, eV
print(corrected, corrected_error, corrected - mean)  # reweighted estimate, error and shift, eV
```

`PILE` is the path-integral Langevin thermostat, and `tau` is the centroid relaxation time in fs. `init="free"` spreads each ring around its atom as free springs would at the target temperature; the default, `"classical"`, starts every bead on the input position. The run logs every 10 steps and keeps the centroids every 20 steps. `mean` returns the average, its standard error and the statistical inefficiency. Times, including `discard`, are in fs.

Choose equilibration and production lengths from the time series and its uncertainty. Compare independent walkers, then repeat at a higher bead count and a smaller timestep.

Input structures must be isolated or fully periodic. For a slab, pad a fully periodic cell with vacuum and use a compatible model, as in the [slab example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/slab_hydrogen.py). Input momenta are ignored: the bead momenta are drawn from `seed`. Supply isotope masses through ASE or the `masses` argument. ASE `FixAtoms`, `FixCartesian` and `FixCom` constraints are honoured; other constraints raise an error.

## Read the results

| What you need | Where to find it |
| --- | --- |
| Final centroid geometry and final bead positions | `result.atoms` and `result.beads`, shape `(beads, atoms, 3)` for the latter |
| Potential or quantum kinetic energy | `result.log["potential"]` and `result.log["kinetic_cv"]` in eV. `kinetic_cv` is the centroid-virial estimator. |
| Centroid or all-bead position time series | Set `trajectory_interval` and read `result.trajectory`. Use `beads_in_trajectory=True` to save all beads for position observables. |
| Periodic pressure and stress | Set `log_stress=True` on fully periodic walkers. Read `pressure_cv` and `stress_cv_xx` through `stress_cv_xy` in GPa from the log. |
| Mean across independent walkers | Pass their results to `turbomace.pimd.replica_mean(results, "kinetic_cv", discard=250)`. |

A list of structures launches independent walkers and returns a result per input. `temperature` can be one value or one per walker. `max_atoms` limits the number of bead-atoms per force call. CPU, CUDA and Metal models support PIMD. Metal evaluates forces on the Apple GPU and advances the ring polymers on the CPU. See [Split independent structures across GPUs](multi-gpu.md) for distributing whole walkers or sharing the forces of one ring with `split_beads=True` on CUDA.

For a custom `compute_torch` model, each force call covers `S` bead and walker
pairs with `N` atoms in total. Both counts can change between calls when a
ring is split. Return `energy` with shape `(S,)`, `forces` with shape `(N, 3)`
and, when requested, `dE_dstrain` with shape `(S, 3, 3)`. A field model
supplies `dipole` with shape `(S, 3)`. A polar model supplies `charges` with
shape `(N,)` and `dipoles` with shape `(N, 3)`. Keep the leading dimension
even for a single system. An incomplete response raises `RuntimeError`
before the sampler copies that batch.

`replica_mean` returns the mean of the walkers and its standard error. That error is the larger of two: the walkers' own errors combined, and the scatter between their means. A walker that ran for only a few correlation times gives too small an error of its own, but the scatter stays right. When the scatter is much larger, a warning says that the runs are too short. The free-energy and rate drivers combine their `replicas` in the same way, and `pooled_mean` does it for any other series.

A vibrating molecule can retain energy correlations long after their first dip to zero.
`statistical_inefficiency` uses the larger of the sum up to the first non-positive correlation
after the minimum lag and a sum over [Sokal’s window](https://doi.org/10.1007/978-1-4899-0319-8_6)
of five integrated correlation times. For small systems with weak friction, run many independent
walkers. Even this longer window can underestimate the error when a run spans only a few damping times.

For a bound reactant or a distance CV, `kinetic_isotope_effect` estimates the ratio error by resampling
whole walkers at each point. The standard error includes a factor of `sqrt(R / (R - 1))` for `R` replicas.
A single replica cannot give a bootstrap error, so those errors are `NaN`. Use several independent replicas
even when a single long run gives a stable mean.

Walkers started from the same box are not independent at first. Until they have forgotten it, even the scatter is too small. For a liquid, start each walker from its own equilibrated box, or discard more of each run.

For constant pressure, pass `barostat=CentroidBarostat(pressure=0.0)` (GPa), imported from `turbomace.pimd`. It needs fully periodic walkers and a CPU or CUDA model.

## Choose a bead count

Start with the highest relevant vibrational wavenumber $\nu$ in cm⁻¹ and the temperature $T$ in K.
For $P$ beads, set $s=1.4388\,\nu/(P T)$. The table gives a first estimate for a harmonic
mode, using the leading small-$s$ error at low temperature. Round the bead count up, to an even
number for Suzuki–Chin. Force evaluations count individual bead configurations, which the engine
can batch together.

| Method | Relative energy error scale | $P$ for about 1% | O–H stretch at 3,700 cm⁻¹ and 300 K | Force evaluations per step |
| --- | ---: | ---: | ---: | ---: |
| Default Trotter | $s^2/8$ | $5.09\,\nu/T$ | 63 | $P$ |
| Trotter with Takahashi–Imada reweighting | $s^4/144$ | $1.31\,\nu/T$ | 17 | $P$ |
| [Suzuki–Chin](suzuki-chin.md) | $s^4/54$ | $1.68\,\nu/T$ | 22 | $2P$ |

These estimates concern the energy of one mode. For an anharmonic material, a different observable
or Eco springs, check the result by increasing $P$. Keep the timestep small enough at both bead counts.
The standard error of a run measures sampling uncertainty and excludes the error from using too few beads.

For a small system, compare the plain mean with `reweight="ti"` as in the example above.
The [Takahashi–Imada correction](https://doi.org/10.1021/ct400911m) uses the forces already in
the log through `ti_correction`. The difference gives a quick indication of the bead error.
Use `kinetic_cv` for the kinetic energy. The corrected `energy` mean equals the corrected `potential`
plus `kinetic_cv` means, with their covariance included in its error.

Use an unbiased, unconstrained Trotter run at fixed volume and temperature with full-bead forces
and canonical sampling. For a large system a few frames can dominate the reweighted mean.
For example, at 16 beads the [MACE-MP-0b2 small water measurements in #1093](https://github.com/SMTG-Bham/TurboMACE/issues/1093)
gave effective sample fractions of 0.94 for one molecule and 0.06 for 64. Below 0.1 the code warns.
Check the fraction even above that threshold. Increase $P$ or sample a fourth-order action directly
when the weights are uneven.

```python
from turbomace.pimd.statistics import effective_sample_fraction
from turbomace.pimd.estimators import takahashi_imada

rows = result.log[result.log["time"] >= 250]
_, log_weights = takahashi_imada(rows, "potential", 300)
print(effective_sample_fraction(log_weights))
```

### Compare Eco and Trotter water sweeps

The [liquid water study](https://github.com/SMTG-Bham/TurboMACE/issues/373#issuecomment-7633986065)
compared 32 Eco beads with 128 Trotter beads at 250 K. The 256-bead
Trotter run checked the bias. The 32-bead Trotter run helped test
convergence. The reported Eco times varied by 6.6%, above the 5% limit,
so the study left the efficiency gain unresolved.

With existing reports, run only the last command. To collect new data,
use a clean build, one exclusive GPU, a trusted water model and a fresh
directory for the reports. Run all four sweeps serially. This is a
multi-hour calculation. Check the molecule count, step size, model and
cutoff against the intended protocol before starting.

```bash
for seed in 18 19 20 21; do
    python examples/pimd/eco_water.py --model "$WATER_TMACE" --device cuda \
        --precision fp64 --temperature 250 --walkers 8 --independent-boxes \
        --ps 15 --discard-ps 8 --reference 128 256 --beads 32 \
        --seed-base "$seed" --out "sweep-$seed.json" || exit 1
done
python examples/pimd/eco_efficiency.py sweep-{18,19,20,21}.json > efficiency.json
```

The [analysis](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/eco_efficiency.py)
uses NumPy and SciPy on the host. The sweeps store walker means, the
difference between equal-length halves of each walker, a device and build
record per case and the effective sample count through the timing metrics.
All observables use the regular trajectory frames after the discard.
A final diagnostic log row between frames is excluded. Use a fresh file
if resuming an older run whose last step fell between frames.

Read `not_assessed` first. An empty list means that the checks below
permit a timing comparison. `useful_gain` is null when an input or check
is missing, including for older files without drift or device metadata.
The remaining estimates are then diagnostic only.

- Pair runs by starting box. Use at least four sweeps with an even split
  for the RDF noise estimate and at least 32 independent boxes in total.
  Keep at least 8 ps for equilibration and 7 ps for production per box.
  Flag drift above two standard errors across boxes.
- Check the difference from 256 beads plus two standard errors against
  5 meV per molecule for both potential and centroid-virial kinetic
  energies. Compare 32 and 128 Trotter beads with 256 using a fit linear
  in $1/P^2$. Require consistent kinetic slopes and a residual bound of
  0.5 meV per molecule at 256. Between Eco and the timing control, require
  the kinetic means within 1 meV per molecule and the potentials within
  two paired standard errors.
- Compare the hydrogen radius of gyration within 0.5%. For both O–H and
  H–H divide the largest RDF difference by the reference peak. Allow the
  larger of 0.02 and 1.5 times the difference between the two halves of
  the reference sweeps in seed order.
- Divide the range of wall times by their mean for each timing arm.
  A spread above 5% or a resumed timing arm precludes a gain claim.
  Setup through the first frame is included in wall time and listed
  separately. The PyTorch peak excludes native engine allocations.
  Process peak RSS includes earlier cases.
- For each energy divide the control's variance of walker means times
  mean wall time by the corresponding Eco product. Equal walker counts
  and durations are required. The F interval assumes independent normal
  samples. As an additional check the script resamples the same paired
  boxes 4,096 times. Require a gain of at least two with both lower 95%
  limits above one for each energy. These limits condition on the measured
  times. They exclude between-device variability.

These criteria apply to the liquid comparison above. Use separate
convergence and timing studies for ice and other bead counts.

## Choose a timestep

For static averages, such as energies, structures and free energies, change the order of the step and the way it moves the springs:

```python
result = pimd(
    water, model, beads=32, temperature=300, timestep=1.0, steps=10000,
    splitting="bcocb", free_ring="cayley",
)
```

With the default step, stiff vibrations such as the O–H stretch make the energies too high. The table gives the errors for separate water molecules with 32 beads at 300 K, against `bcocb` with `cayley` at 0.25 fs. The bonds and angles are those of q-TIP4P/F. Statistical errors are about 0.05% for `kinetic_cv` and 0.1% for `potential`.

| Timestep (fs) | Default, `kinetic_cv` | Default, `potential` | `bcocb` and `cayley`, `kinetic_cv` | `bcocb` and `cayley`, `potential` |
| ---: | ---: | ---: | ---: | ---: |
| 0.25 | +0.5% | +0.9% | reference | reference |
| 0.5 | +2.5% | +3.7% | −0.1% | −0.1% |
| 1.0 | +14% | +21% | 0.0% | −0.1% |
| 1.5 | +62% | +104% | +0.8% | +0.7% |

A model of the whole liquid has more motions than this, so compare your observable with a run at half the timestep.

- **Many beads.** The default ring step, `free_ring="exact"`, becomes unstable when the fastest ring mode turns half a circle per step. That happens at `beads × temperature × timestep` of about 12,000 K fs, for example with 80 beads at 300 K and 0.5 fs. `pimd` warns from 95% of this limit. `"cayley"` has no such limit.
- **Logged temperature.** At long timesteps `bcocb` gives the right positions, but the momenta are too cold. The runs above logged 298 K at 0.5 fs and 291 K at 1 fs instead of 300 K. Judge such a run by `kinetic_cv` and `potential`, not by `temperature` or `kinetic_md`.
- **Dynamics.** `rpmd` takes `free_ring="cayley"` too. `splitting` makes no difference without a thermostat.
- **Restarts.** Checkpoints record both options, so continue a run with the ones it started with.

### Heavier hydrogens

Hydrogens set the longest timestep. For static averages they can move with a larger mass, because only the springs between the beads carry the quantum effects:

```python
result = pimd(
    water, model, beads=32, temperature=300, timestep=2.0, steps=5000,
    splitting="bcocb", free_ring="cayley", sampling_masses={"H": 4.032},
)
```

`sampling_masses` are the masses of the momenta, in amu. The springs and the energies keep the physical masses, so averages of positions, `potential` and `kinetic_cv` do not change. These are the errors for the same water molecules, against the same reference:

| Timestep (fs) | `kinetic_cv` | `potential` |
| ---: | ---: | ---: |
| 1.0 | −0.1% | 0.0% |
| 2.0 | +0.1% | 0.0% |
| 3.0 | +1.1% | +1.4% |
| 4.0 | stops | stops |

With the physical masses the run stops at 2 fs.

- **Gain.** Hydrogens with four times the mass move half as fast, so at twice the timestep they move as far per force call as before. Whole molecules slow down by only 13%, so they move 1.7 times as far.
- **Motion.** The path in time has no physical meaning. `rpmd` and `rpmd_rate` therefore refuse `sampling_masses`. `masses` is different: it changes the isotope, and with it the averages.
- **Momenta.** `temperature`, `kinetic_md`, `bead_momenta` and `centroid_momenta` belong to the sampling masses. The momenta of `result.atoms` are scaled to the physical ones.
- **Constraints.** A centroid held by `constrain_centroid` samples the weight `Z^(1/2)` with the sampling masses. `kinetic_isotope_effect` corrects for it.

### Compare static water averages

The source checkout includes a water-box test for timesteps and sampling
masses. Use a trusted water model and run on an idle device.

```bash
python -m bench.pimd water --model water.tmace --device cuda \
    --beads 32 --walkers 4 --output water-timesteps.json
```

The reference uses OBABO with the exact ring step at 0.25 fs. The other
cases use BCOCB with the Cayley step at 0.25, 0.5, 0.75 and 1 fs, and at
2 fs with four times the hydrogen sampling mass. All have the same duration
and sample times. Compare the paired differences in `kinetic_cv`, potential
energy per molecule and the O–O, O–H and H–H radial distributions.
Check equilibration and uncertainty before using a larger timestep.

For PILE, a separate short run starts from each final bead configuration
with fresh thermal momenta. It records the root-mean-square displacement
of the physical centre of mass of each molecule between successive
centroid frames, one integration step apart. Each step needs one new
evaluation of the bead forces. Batching, retries and initial forces can
change the number of calls to the model. This is a sampling diagnostic.
It cannot estimate a physical diffusion coefficient. Set
`--motion-steps 0` to omit it.

### Estimate timestep bias from one ring

An existing PIMD log already includes the heat removed by the thermostat
in `conserved`. Analyse each equilibrated, fixed-volume walker separately.
Supply the sampled temperature and the number of beads. The estimator
uses the change in conserved energy divided by P kT and infers the log
spacing from `time`.

```python
from turbomace.pimd import timestep_error

production = result.log[result.log["time"] >= 1000]  # fs
report = timestep_error(production, temperature=300, beads=32, window=40)
u = report["potential"]
print(u.shift, u.shift_error)  # eV, estimated bias and block standard error
```

Increase `window` until the estimate stabilises. Two relaxation times of
the slowest relevant mode are a starting point. A ring has several
relaxation rates, so the centroid rate alone may miss long correlations.
Compare with a shorter step if the shift is significant. This tests time
integration. Check bead convergence separately. See the [MD
example](md.md#estimate-timestep-bias) for the sign, units and limitations.

## Keep the ring in normal modes

For an unbiased, unconstrained fixed-cell run, try
`pimd(atoms, model, beads=32, mode_state=True)`. This option keeps
positions and momenta in normal modes between force calls. One
transform supplies the bead positions and another returns the forces
to modes. Observations and exchanges also transform momenta. This can
save time for a batch of many small walkers. It uses three extra
bead-sized arrays and changes rounding, so keep the same setting on
restart. Checkpoints include the mode coordinates and momenta.

With OBABO, local PILE and no replica exchange, also try
`combine_thermostat=True`. This joins the two Langevin half-steps
across each step boundary. It uses one noise draw per step between
outputs. A log row, trajectory frame or checkpoint reconstructs the
intermediate momentum and heat using a second independent normal
and the next step's noise. Sparse output saves work. Writing every
step can be slower. The same seed now gives a different trajectory,
but changing the output interval or restarting preserves that path.

The ring polymers move in one native loop on the CPU and one CUDA
kernel per half-step. Global and coloured-noise thermostats, a constrained
collective variable and more than 256 beads on CUDA take tensor operations
instead, which CUDA graphs replay.

Use `return_stats=True` for a separate diagnostic run. On CUDA,
`step_graph_captures` counts recorded half-steps and `step_graph_replays`
counts launches of those recordings, including speculative work.
`step_graph_setup_s` measures host time spent recording the graphs and
is already part of the propagation time. The `replays` counter refers
to speculative chunks undone by the driver. Stage profiling synchronises
the device, so measure complete trajectories with diagnostics off.

## Checkpoints and restarts

Pass `checkpoint_dir="water-run"` and `checkpoint_interval=500` to save bead positions, momenta, force and thermostat state, logs and frames. Repeat the call with the same settings to resume. Increase `steps` to extend the run to a new **total** length. A checkpoint written with a different model, ensemble or seed raises `ValueError`. Each independent calculation needs its own checkpoint directory. `read_log(checkpoint_dir, structure_id)` and `read_trajectory(checkpoint_dir, structure_id)` read a walker's files from disk.

For `radial="spline"`, keep the same table memory budget on restart. A table
that exceeds `spline_mem_budget` can switch to exact evaluation and change
the saved forces. Version 3 of the PIMD configuration records the resolved
byte limit for both the base model and any contracted correction. On Metal,
it also distinguishes automatic limits from an explicit budget. With
`radial="exact"` the budget is unused.

Version 3 also records a digest when a custom model without a program
implements `checkpoint_fingerprint()`. Return a stable value describing
every force setting, including any fitted coefficients. Without this method,
PIMD can only check the class name and cutoff of a custom model.

Older records lack the spline budget and any custom fingerprint. When the
current model supplies a missing setting, TurboMACE checks the saved
endpoint before continuing an active run. It compares the energy, forces,
any saved strain derivative and multiple-time-step kicks. This checks one
configuration within numerical tolerance. Keep the original settings even
if the check passes. For an older checkpoint between two contracted
corrections, the full potential cannot be checked. Resume from a checkpoint
at a correction step or use a new directory.

## Select a method

| Goal | Entry point |
| --- | --- |
| Reduce finite-bead error in equilibrium sampling | Compare the default Trotter path integral with [Suzuki–Chin path integrals](suzuki-chin.md), economised (Eco) springs (`path_integral="eco"` with `omega_max`, the highest vibrational wavenumber in cm⁻¹), or fitted [PIGLET thermostats](piglet.md). Check the observable at the intended temperature. |
| Approximate quantum effects in ordinary MD at the cost of one bead | Use a [quantum thermal bath](quantum-thermal-bath.md), then check it against a converged PIMD reference. |
| Compute a vibrational spectrum | Call `rpmd(atoms, model, beads=..., method="rpmd")` or `method="trpmd"`. It prepares the starting paths with a thermostatted run and returns centroid correlation functions; pass their `times` and `velocity` to `spectrum`. PIMD sampling time alone has no real-time interpretation. |
| Change isotope or estimate free energies | Use `masses` for a substitution, `isotope_free_energy` (mass integration) or `isotope_fep` (perturbation from one run) for its free energy, or [Crystal free energies](crystal-free-energy.md) for a localised solid. |
| Reduce the cost of dispersion | Import `Contraction` from `turbomace.pimd.forces`. Use `contraction=Contraction(tm.Dispersion(...), beads=...)` to evaluate dispersion on fewer beads for a fixed cell, or pass a full potential in its place for its difference from the base potential. [`interval=`](#evaluate-a-correction-every-few-steps) also skips steps. Compare with all-bead results. |
| Use a larger timestep | Pass `free_ring="cayley", splitting="bcocb"` and compare with the defaults (`"exact"`, `"obabo"`) at a short timestep, as in [`cayley_bcocb_water.py`](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/cayley_bcocb_water.py). |
| Fit a classical model to centroid forces | Follow [Centroid force matching for water](pimd-coarse-graining.md). |
| Bias a centroid or sample rare events | Use `UmbrellaWindows`, `umbrella` and `umbrella_pmf` for umbrella sampling, or `rpmd_rate` for RPMD rate constants. Use `instanton_rate` for semiclassical rates, `instanton_splitting` for a semiclassical splitting or `pimd_splitting` to sample the full two-well path integral. For an isolated structure, `constrain_centroid=(cv, at)` holds a `CartesianCV` or `DistanceCV` of the centroid at a value. |

Drivers with several stages (`rpmd`, `rpmd_rate`, `isotope_free_energy`, `isotope_fep`, `quantum_excess_free_energy`, `kinetic_isotope_effect` and `crystal_free_energy`) take `run_dir` instead of `checkpoint_dir`. Call them again with the same arguments to resume.

The [PIMD API](../reference/modules/pimd.rst) describes constraints, constant-pressure sampling, estimators, biases and restart compatibility. The [worked PIMD examples](https://github.com/SMTG-Bham/TurboMACE/tree/main/examples/pimd) cover classical versus quantum water, isotope substitution and kinetic isotope effects, spectra, and umbrella sampling with restarts; run each script with `--help`.

## Tunnelling between equivalent wells

For two equivalent wells in a fixed frame, `pimd_splitting` samples the ratio
of two partition functions. The ordinary ring closes onto its first bead.
The other closes onto the symmetry image of that bead. If the two lowest
states dominate the partition function, the ratio is
$\tanh(\Delta/(2 k_B T))$, where $\Delta$ is the splitting.

The example assumes that reflecting the mobile coordinates about $x=0$
exchanges the wells and preserves the host. Use ASE `FixAtoms` to hold a
host fixed. Supply `permutation` if identical atoms exchange labels under
the reflection. The complete operation must also preserve masses, the
periodic lattice, external fields and any model inputs. The driver checks
the rotation against the field and verifies that permuted atoms have the
same per-atom features. For PolarMACE, any lattice shifts in `images` must
also leave the electric potential at each site unchanged.

```python
import numpy as np
from turbomace.pimd import pimd_splitting

result = pimd_splitting(left, model, beads=64, temperature=100, steps=40000,
                        rotation=np.diag([-1., 1., 1.]), points=10, replicas=4,
                        timestep=0.5, discard=2000., seed=3)
print(result.splitting, result.error)  # eV
```

For row coordinates, the operation permutes atoms, applies the matrix about
`origin` and adds `images @ left.cell.array` if integer image shifts are needed.
Applying it twice must return the original Cartesian positions. Verify that
the two wells have equal energies and symmetry-related forces.

Each Gauss–Legendre point mixes the ordinary and transformed closing springs.
The driver diagonalises the spring matrix once per point for the coordinates
that change sign. It propagates the closing link with all the other springs
in the free ring step. All points and replicas share one batched force call
per step, subject to `max_atoms`. For background see
[Trenins et al.](https://arxiv.org/abs/2305.11002).

Check convergence with the number of beads, quadrature points, timestep,
equilibration and temperature. The error uses correlations within each
replica and scatter between replicas. Near a ratio of one, converting the
ratio to a splitting amplifies small errors. Inspect `result.log_ratio` and
`result.log_ratio_error`. A nonnegative estimate of the log ratio gives a
warning and an undefined splitting, with the quadrature results preserved.

### Freely rotating molecules

Set `project_rotation=True` to project both partition functions onto the
rotational ground state ($J=0$). Use an isolated, unconstrained molecule,
a potential invariant to translations and proper rotations, and a symmetry
relating two distinct internal configurations. External fields and
open-boundary polar models are unsupported. A proper rotation alone leaves
the internal configuration unchanged. An improper rotation is equivalent
to inversion after projection. A permutation can also change the internal
configuration and must preserve per-atom inputs.

For an inversion doublet, start from one pyramidal minimum. Here `molecule`
is an ASE structure, and the simulation lengths are illustrative.

```python
result = pimd_splitting(molecule, model, beads=64, temperature=100, steps=40000,
                        rotation=-np.eye(3), project_rotation=True, points=10,
                        replicas=4, timestep=0.25, discard=1000., seed=3)
print(result.acceptance.min(), result.log_ratio, result.log_ratio_error)
```

Each closing spring averages its Boltzmann factor over proper rotations.
The centre of mass of each bead is fixed because translational factors
cancel in the ratio. For centred mass-weighted ends $x,y$ the effective
spring energy is

$$
-Pk_B T \log \int_{SO(3)}
\exp\left(-\frac{\omega_P^2 |xR-y|^2}{2Pk_B T}\right)\,dR .
$$

The measure has total mass one. The driver integrates two Euler angles
analytically and the third by one-dimensional quadrature. This retains
the angular width around the best alignment, including for nearly linear
structures. The coupling interpolates the two **effective energies**.

The nonlinear link and the open-chain modes advance together in symmetric
inner steps with $\omega_P\,\delta t\leq 0.25$. Each outer step refreshes
momenta with mode-dependent friction and makes one reversible proposal per
walker. A Metropolis test includes the molecular, spring and kinetic energies.
Rejections reverse the refreshed momentum and contribute the previous
configuration again. Only one new batched molecular evaluation is needed
per outer step. The trajectory samples equilibrium and has no physical
time interpretation. Inspect `result.acceptance` for each point and replica
and reduce the timestep at low acceptance. Also check mixing between wells.
A nearly constant path can have high acceptance and poor sampling.

The relation between the ratio and the splitting still assumes two
thermally accessible levels. For a semiclassical comparison use
`instanton_splitting(..., rigid_rotor=True)`. The
[ammonia example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/ammonia_inversion.py)
relaxes a minimum, reflects it and runs both methods with the same model.

### Resume a splitting calculation

For either sampler, add `run_dir` to keep the last completed step and
`checkpoint_interval` to save during a run. The interval counts steps,
including equilibration. For example, to stop at 10,000 steps and later
continue to 40,000 with the fixed-frame example above, use the same
options in both jobs.

```python
options = dict(beads=64, temperature=100, rotation=np.diag([-1., 1., 1.]),
               points=10, replicas=4, timestep=0.5, discard=2000., seed=3,
               run_dir="splitting-3", checkpoint_interval=500)
first = pimd_splitting(left, model, steps=10000, **options)
result = pimd_splitting(left, model, steps=40000, **options)
```

`steps` is the target total per walker. Reopening a completed run at the
same step returns the estimates without another model evaluation.
Increasing the target extends the same time series. Use only the later
estimate for that series. To obtain an independent estimate, start with
a new seed and directory.

Keep the whole directory together. The checkpoint includes the mode
coordinates, momenta, forces, random generator and neighbour-list
reference. With rotational projection it also keeps the accepted states
and post-discard acceptance counts. `integrand.bin`
stores the post-discard observations for the error estimate. Allow
eight bytes per observation per walker on disk and on the sampling
device. A restart ignores any observations written after the last
complete checkpoint.

Use one writer and keep the same model, geometry, numerical libraries,
device, microbatch size and sampling settings. The driver checks the
TurboMACE program, model inputs and normal-mode basis on restart. For
a custom potential it identifies the class and cutoff only. Use a new
directory whenever that potential changes.

## Stop fitting a noisy spectrum

For a classical Langevin velocity spectrum or a PILE-L centroid, the
harmonic Langevin kernel can approximately undo thermostat broadening.
The misfit keeps falling even when the iteration starts fitting noise.
To estimate the noise, split the independent trajectories into two equal
groups. Compute their mean spectra `a` and `b` on the same wavenumber grid
with the same window and normalization.

```python
import numpy as np
from turbomace.pimd.rpmd import deconvolve

observed = (a + b) / 2
noise = np.linalg.norm(a - b) / 2
corrected, residuals = deconvolve(nu, observed, friction=1 / tau_fs, noise=noise)
```

The half-difference has the same variance as the mean for independent,
equally precise halves. Pass its **absolute** norm in the units of the
spectrum. The returned residuals are relative to the norm of the clipped
observations. Their count gives the number of updates, possibly zero.
If the misfit never reaches the estimated noise, `iterations` caps the work
(default 2000). Leaving out `noise` runs exactly that many updates.

This approximation assumes direct Langevin friction on the observed
velocity. It does not apply to TRPMD, where the thermostat acts on the
internal modes, or to global rescaling thermostats.

## Evaluate a correction every few steps

A smooth and costly correction, such as D3 dispersion, does not need every step. This run of a periodic `box` with a PBE model evaluates it on 4 of 32 beads at every fourth step:

```python
from turbomace.pimd.forces import Contraction

model = tm.load("model.tmace", device="cuda")
d3 = tm.Dispersion(model="d3", method="pbe")
result = pimd(
    box, model, beads=32, temperature=300, timestep=0.5, steps=20000, log_interval=20,
    contraction=Contraction(d3, beads=4, interval=4),
)
```

`Contraction` also takes a second loaded model in place of `d3`. The four beads then evaluate both models, and the correction is their difference. If the second model is the first one with `dispersion=`, they evaluate only the dispersion.

Every fourth step adds four times the force of the difference, and the steps between use the base potential alone. Energies are complete at those steps only, so `steps` and the intervals of the log, the trajectory and replica exchange must be multiples of `interval`.

`interval × timestep` must stay well below half a period of the fastest motion that the difference acts on. That is 4.5 fs for an O–H stretch. The ring modes of the contracted beads set a second limit, `25 fs / beads` at 300 K, or 6 fs for 4 beads. This table gives the mean potential energy of separate water molecules in meV per molecule, for three different corrections with a timestep of 1 fs. The errors are 0.2–0.5.

| Correction, on 4 of 32 beads | Every step | Every 4 steps | Every 8 steps |
| --- | ---: | ---: | ---: |
| A smooth well of 100 cm⁻¹ for every atom | 350.4 | 350.7 | 358.0 |
| 20% of the bending force | 276.8 | 278.5 | – |
| 4% of the O–H stretching force | 275.8 | 285.3 | – |

The smooth correction is still right at 4 fs, but not at 8 fs. A difference in the bonded forces is already wrong at 4 fs, so correct only what is smooth, and compare a short run with one that uses `interval=1`.

## Use a native centroid bias

Pass a molecular dynamics bias to `NativeCentroidBias`. The example deposits a hill every
20 steps on the distance between the first two atoms' centroids, in angstroms.

```python
from turbomace.cv import Distance
from turbomace.md import Metadynamics
from turbomace.pimd import NativeCentroidBias, pimd

metad = Metadynamics(Distance(0, 1, mic=False), sigma=0.05, height=0.02,
                     temperature=300, biasfactor=8, pace=20, capacity=500)
results = pimd([atoms], model, beads=8, temperature=300, timestep=0.5,
               steps=10000, bias=NativeCentroidBias(metad),
               checkpoint_dir="centroid-run", checkpoint_interval=1000)
```

The same wrapper accepts `OPES` and `NativeBias` sums of restraints, walls and moving
restraints. Atom indices start at zero within each walker. The Hamiltonian includes
`P B`, so every bead gets the full centroid force. The barostat uses the derivative of
`B` with respect to strain. The PIMD log records `bias` and `bias_ext` (respectively
`B` and `P B`). Omit the MD `colvar` argument. Optional `hills` or `kernels` files are
written at close. The kernels use the PLUMED stretched Gaussian convention.
Pass `walkers=[0, 0]` to the sampling bias for two walkers sharing a history and
allow capacity for both walkers.

Allow enough capacity for every deposition through the final step, including steps
before a restart. History updates run on the device after the second kick. If the
driver retries a chunk, it restores the previous counters and forces before replay.
To resume, use the same bias parameters and checkpoint directory. The checkpoint
contains the full history and moving-restraint state, so no text files are needed.
For native metadynamics and OPES, new checkpoints also record the energy of the
committed history at the saved centroids. On restart the driver checks deposition
times and recomputes this energy before continuing. The kick for the next step
still uses the forces calculated before the last deposit.

On CUDA, direct metadynamics and OPES replay evaluation and history updates as
separate CUDA graphs. The step counter advances outside capture so that a retry
uses the original deposition schedule. For a reference run, set `TM_PIMD_GRAPH=0`
and `TM_PIMD_SYNC=1` to disable graph replay and check each step individually.

To run the optional comparisons in `tests/pimd/test_native_centroid.py`, set
`TM_PIMD_OFF23_SMALL` to a converted MACE-OFF23 small model and export
`TM_DETERMINISTIC=1` before starting Python for bitwise CUDA comparisons.
The graph tests use the default neighbour skin. Restarting rebuilds the
neighbour list, which can change the last bits of the model sums even in
unbiased runs. The exact restart checks use `skin=0` for both trajectories so
their lists rebuild at every step. This adds cost.

The CPU OPES comparison uses the OPES module in the PLUMED kernel or a trusted
plugin specified by `PLUMED_OPES_PLUGIN`. It checks the centroid trajectory,
bias energies and deposited kernels for fixed input sigma and no compression.

## Read an umbrella profile and its uncertainty

`umbrella_pmf` and `free_energy_profile` estimate the standard error of
each bin relative to the bin of minimum free energy. By default the
estimate comes from the MBAR covariance of the fitted weights. It uses
one fit. The minimum bin has zero error by definition. Empty bins have
`NaN` for both the free energy and its error.

```python
from turbomace.pimd import umbrella_pmf

pmf = umbrella_pmf(windows, bins=40, discard=500)
print(pmf.grid, pmf.free_energy, pmf.error)  # CV, eV, eV
print(pmf.samples, pmf.overlap)
check = umbrella_pmf(windows, bins=40, discard=500, n_bootstrap=200, seed=7)
```

A positive `n_bootstrap` resamples each window separately and refits the
profile, using the original minimum as the reference. Use `n_bootstrap=0`
to skip errors. Both methods assume independent observations. Discard the
initial transient and leave `decorrelate=True` to subsample each window
by its estimated statistical inefficiency. Check the overlap and repeat
with independent runs when windows barely overlap or bins are sparse.

`method="mbar"` uses the individual CV samples, including those outside
the plotted range in the window fit. `method="wham"` uses the histogram
within the chosen edges. It solves the same equations at the bin centres
with the bin counts as multiplicities. Its overlap is evaluated on this
grid. In either method, the last bin includes its right edge and the free
energy accounts for the bin widths.

## Use a PLUMED centroid bias

Install the PLUMED Python bindings and a matching kernel library. If the kernel is not found, pass its path as `kernel=` or set `PLUMED_KERNEL`. Supply one PLUMED input file per walker. A single path is valid for a single walker.

```python
from turbomace.pimd import PlumedBias

result = pimd(
    water, model, beads=16, timestep=0.25, steps=4000,
    bias=PlumedBias("plumed.dat"),
)
```

The bias acts on the centroid. Inputs may use `UNITS`, `DISTANCE`, `COMBINE`, `RESTRAINT`, `PRINT`, well-tempered `METAD` and `ENDPLUMED`; every `FILE` inside must be an absolute path. With a centroid barostat, its pressure includes the bias virial as well as the model virial. `umbrella_pmf` and the umbrella isotope analysis rebuild each window's bias as `KAPPA/2 (cv - AT)^2`. A custom `UmbrellaWindows` template must therefore apply exactly one `RESTRAINT ARG=<cv> AT={AT} KAPPA={KAPPA}` on the printed CV, without `SLOPE` or other biases, under `UNITS LENGTH=A ENERGY=eV` (and `TIME=fs` for the isotope analysis); otherwise they raise. For other biases, pass the windows' bias to `umbrella_pmf(..., bias=...)`. See the [umbrella and restart example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/umbrella_restart.py) and the [PLUMED installer](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/install_plumed.sh).

**Inputs outside that subset.** Pass `PlumedBias(inputs, policy="passthrough")` to give the files to PLUMED unchanged, for example with `INCLUDE`, `TORSION`, walls, grids or modules your kernel provides.
- **Trust:** these inputs may load code and write any file, so use only inputs you trust.
- **Checks:** TurboMACE checks only that the inputs and logs are distinct and that no two walkers name the same top-level `FILE=` (or a relative one). Files named in included inputs or by other keywords are not checked.
- **Fresh run:** start from clean output files, or let PLUMED back them up.
- **Continuation:** PLUMED owns its files and its restart, so a checkpointed run resumes only with `PlumedBias(..., policy="passthrough", continuation=True)`. Before resuming:
  - remove any rows and hills that PLUMED wrote after the checkpoint step, since TurboMACE does not cut them back;
  - keep the same inputs.
- **The potential energy:** an `ENERGY` action works in one-bead runs (classical sampling with `beads=1`). TurboMACE passes the model's energy, forces and, under a barostat, its strain derivative, so a bias `B(U)` adds `dB/dU` times the model force. With several beads it raises: a bias on the bead-averaged potential is not defined here.
- **Atomic charges:** for actions that read charges, such as `DIPOLE`, pass fixed partial charges in elementary charges with `PlumedBias(..., charges=[q_walker0, q_walker1, ...])`: one array per input, one value per atom in the walker's atom order. TurboMACE refuses a net charge, non-finite values, the wrong length and charges that depend on the model (a tensor that requires gradients). A restart refuses different charges. Without them, such an input fails at its first step and the error points to `charges=`.
- **Stop requests:** a `COMMITTOR` that reaches a basin (without `NOSTOP`) ends that walker at that step. Its result has `stopped=True` (not `failed`): its `steps`, `beads`, `energy` and log are its state at the stop. The other walkers go on, and the run ends when none is left. A checkpoint keeps the stopped walkers, so a resumed run returns them as they were. PLUMED latches the request at its calculation, so a calculation that is later discarded or retaken still counts. Replica exchange and shared histories cannot lose a walker, so a stop request there raises. Classical MD follows stop requests the same way ([MD guide](md.md#bias-a-run-with-plumed)).
- **Not supported:** TurboMACE makes no exact-recovery claim, such as `umbrella_pmf`, for these inputs.

The [support table](../reference/configuration.md#what-each-driver-supports) compares `pimd` with classical MD and `PlumedReplicas`.

**Several walkers.** PLUMED biases can be coordinated in four ways:

| Walkers | How | PLUMED kernel | To continue |
| --- | --- | --- | --- |
| Independent | `pimd` with one `PlumedBias` input per walker | Any | Checkpoints. Passthrough inputs also need `continuation=True` |
| `METAD` walkers that read each other's files | Passthrough inputs with `WALKERS_N`, `WALKERS_ID` and `WALKERS_DIR` | Any | As for other passthrough inputs |
| [One shared `OPES_METAD` or `METAD` history](#share-a-plumed-history-across-mpi-walkers) | `PlumedReplicas(comm).run`, one walker per MPI rank | Built with MPI | Checkpoints on every rank and the shared files |
| [Windows that exchange their paths](#exchange-windows-between-mpi-ranks) | `PlumedReplicas(comm).run` with `exchange=` | Any | Checkpoints on every rank |

## Share a PLUMED history across MPI walkers

`PlumedReplicas(comm).run` runs one walker per rank. Each walker contributes to the same
PLUMED `OPES_METAD` or `METAD` history and feels its bias at its own collective variable.
Each rank holds one model and a complete ring polymer. Use `beads=1` for classical sampling
or more beads for a centroid bias. The walkers keep their own coordinates.

Use the same MPI implementation for the launcher, `mpi4py` and PLUMED. With the MPI
compilers on your path, run the [water angle example](https://github.com/SMTG-Bham/TurboMACE/blob/main/examples/pimd/opes_walkers.py)
from the checkout with a model for H and O and a new directory on a shared filesystem.
Its `--bias metad` option shares metadynamics hills, which need no OPES module.

```bash
python -m pip install mpi4py
PLUMED_MPI=1 PLUMED_OPES=1 bash build_tools/install_plumed.sh
export PLUMED_KERNEL="$PWD/.conda/plumed/lib/libplumedKernel.so"
mpiexec -n 2 python -m mpi4py examples/pimd/opes_walkers.py \
    --model model.tmace --device cpu --beads 8 --run-dir water-opes
```

For your own system, call the following on the MPI main thread of every rank.

```python
from mpi4py import MPI
from turbomace.pimd import PlumedBias, PlumedReplicas

group = PlumedReplicas(MPI.COMM_WORLD)
bias = PlumedBias("plumed.dat", policy="passthrough")
result = group.run(atoms, model, beads=8, bias=bias, temperature=300,
                   timestep=0.25, steps=1000, seed=23)
```

- Supply a single trusted input containing one `OPES_METAD` or `METAD` with `WALKERS_MPI`
  and an absolute `FILE` path. Keep the file contents, model, atom order, masses, cell,
  temperature, timestep, bead count, steps and seed the same across ranks.
  Starting positions and GPU indices can differ. The group rank separates the random streams.
  Before the first force call, ranks compare the checkpoint identities of the model,
  model inputs, dispersion and any contraction correction. For TurboMACE this includes
  the program, weights and any spline table budget. For a stand-in without a program,
  ranks compare its class name, cutoff and any `checkpoint_fingerprint()`
  [supplied by the model](#checkpoints-and-restarts).
- In the example PLUMED writes one `KERNELS` or `HILLS` file and separate `COLVAR.0` and
  `COLVAR.1` files. TurboMACE appends `.rank0`, `.rank1`, etc. to the logs.
  For independent groups use `MPI.COMM_WORLD.Split` and a separate directory
  and seed for each group. The caller owns the communicator.
- Use fixed-cell runs with the Python PLUMED backend. Dropping a walker, splitting
  a walker across GPUs and replica exchange within the group are unsupported.
  Do not use `INCLUDE`, `LOAD` or restart directives. A failed walker stops the group
  at a coordination point with `ReplicaError`. A lost rank or failure inside a native
  collective may still require the MPI launcher to terminate the job.

The four-rank CPU test in
[`test_plumed_replicas.py`](https://github.com/SMTG-Bham/TurboMACE/blob/main/tests/pimd/test_plumed_replicas.py)
runs two groups of two walkers, with one and eight beads. It compares shared
`METAD` and `OPES_METAD` histories with direct PLUMED calls and checks that
a missing capability on one rank reaches its peers. The same job compares
four exchanging restraint windows with PLUMED GREX, including restarts just
before and at an exchange. Run it with
`TM_PLUMED_MPI_KERNEL="$PLUMED_KERNEL" python -m pytest tests/pimd/test_plumed_replicas.py`.
The worker launches four local ranks. It passed with PLUMED 2.10.2, Open MPI
5.0.7 and mpi4py 4.1.2 on Linux.

To compare restart and checkpoint costs, use the
[shared OPES benchmark](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md#shared-opes-histories-on-mpi-ranks).
The [two- and four-rank CPU results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/shared-opes-cpu-2026-12-27.md)
check each walker and the shared kernels against an uninterrupted run.

### Resume a shared history

Give each rank its own checkpoint directory and all ranks the same absolute paths
for the shared files. Start with unused paths. PLUMED skips deposition on the first
update after a restart, and the settings below place that update between depositions.

For OPES, name the kernel list and the state. For example, after defining the
collective variable `angle` in radians with energies in eV, use

```text
opes: OPES_METAD ARG=angle SIGMA=0.05 PACE=5 BARRIER=0.1 WALKERS_MPI FILE=/shared/run/KERNELS STATE_WFILE=/shared/run/STATE STATE_RFILE=/shared/run/STATE STATE_WSTRIDE=100
```

Use an explicit `SIGMA`, `PACE` of at least two and a positive `STATE_WSTRIDE`
divisible by `PACE`. Make the final step and checkpoint interval multiples of
`STATE_WSTRIDE`.

`METAD` restarts from its hills alone:

```text
metad: METAD ARG=angle SIGMA=0.05 PACE=5 HEIGHT=0.005 BIASFACTOR=4 WALKERS_MPI FILE=/shared/run/HILLS
```

Use `PACE` of at least two, and make the final step and checkpoint interval multiples
of `PACE`. The keywords of the managed `METAD` are supported apart from `FMT`, with
`GRID_MIN`, `GRID_MAX`, `GRID_BIN`, `GRID_SPACING`, `CALC_RCT` and `RCT_USTRIDE`.
Other options, such as adaptive widths, keep state that the hills lack and are refused.

```python
options = dict(beads=8, temperature=300, timestep=0.25, seed=23,
               checkpoint_interval=100, checkpoint_dir=f"ck-{group.rank}")
group.run(atoms, model, steps=500, bias=bias, **options)
resume = PlumedBias("plumed.dat", policy="passthrough", continuation=True)
result = group.run(atoms, model, steps=1000, bias=resume, **options)
```

The second call advances another 500 steps. Keep the original rank ordering,
input files and model. The driver checks the common checkpoint step, the group size and
the shared files: the SHA-256 of `STATE` with the byte count of `KERNELS`, or the
SHA-256 of `HILLS`. A kernel list alone cannot restore OPES. PLUMED owns these files
and any printed records. If a job stopped after its last checkpoint, its list holds
later records, and the error names the size to cut it back to, for example with
`truncate -s`. TurboMACE neither repairs those files nor guarantees an atomic checkpoint
across ranks after a crash. Save matching copies if you need to roll back.

## Replica exchange

Pass `exchange=ReplicaExchange(interval=100)` to `pimd` for a temperature ladder, with one temperature per walker. For window exchange, pass it to `pimd` with a `DistanceRestraint` that has one centre per walker, or to `umbrella` with `UmbrellaWindows.proton_transfer` windows. Import both classes from `turbomace.pimd`. Each exchange group needs the same atoms, masses and cell. Each walker keeps its temperature or window and logs the configurations it receives. `result.exchanges` gives the attempted and accepted swaps between each walker and the next one up its group. `result.exchange_balance` gives the exchange balance of the same pair, as for molecular dynamics (see [Check the exchange balance](md.md#check-the-exchange-balance)): `downhill`, `uphill_acceptance` and `balance_z`. At equilibrium the first two agree within error, and a `TurboMACEWarning` names a pair with `|z| > 6`. Check acceptance and the uncertainty of the target observable.

### Exchange windows between MPI ranks

`PlumedReplicas` also exchanges windows that run on separate MPI ranks, for example with one GPU each. Start this script with `mpiexec -n 4 python -m mpi4py run.py`:

```python
from mpi4py import MPI
from turbomace.pimd import PlumedBias, PlumedReplicas, ReplicaExchange

group = PlumedReplicas(MPI.COMM_WORLD)
result = group.run(atoms, model, beads=8, temperature=300, timestep=0.25, steps=1000,
                   bias=PlumedBias(f"window{group.rank}.dat"),
                   exchange=ReplicaExchange(interval=100), seed=23,
                   checkpoint_dir=f"ck-{group.rank}", checkpoint_interval=100)
```

- **Inputs.** Give each rank its own input with at least one `RESTRAINT`, in the managed subset without `METAD`. The logs and output files need different paths on each rank.
- **Order.** Neighbouring ranks form the pairs, so give the ranks their windows in order along the collective variable.
- **Agreement.** The ranks compare their atoms, masses, cell, model, temperature and run settings before the first force call. Only the restraints and starting positions may differ.
- **Results.** The same windows in one `pimd` call follow the same trajectories to rounding. A swap moves the forces with the path, so it needs no extra model evaluation.
- **Kernel.** Any PLUMED kernel works, but `mpi4py` is required.
- **Continue.** Call `run` again with the same directories and a larger `steps`. If a crash left the ranks with checkpoints of different steps, the run raises and lists them.
- **Not supported.** Fixed atoms, centroid constraints, contraction and a barostat.

## Driving i-PI with TurboMACE forces

To use an i-PI integrator, start the server with a Unix socket named `driver`, then start a TurboMACE client in another terminal. The structure supplies the species in i-PI atom order.

```bash
turbomace-ipi --model model.tmace --structure init.xyz --unix driver --device cpu
```

For a TCP socket, pass `--port` and `--host` instead of `--unix`. The client handles one bead per request. Native PIMD can batch all beads of a walker, so compare the two workflows with their actual socket and batching overheads. The [i-PI API](../reference/modules/ipi.rst) covers the socket client.

For a comparison with batched socket requests, point `TM_IPI` at the
i-PI executable. This benchmark groups requests arriving within a short
window. Each socket still uses the standard one-configuration protocol.

```bash
turbomace bench pimd-ipi --model model.tmace --system box --molecules 8 \
    --clients cpu:4 --batch-wait-ms 5 --beads 4 --steps 20 --pimd-steps 20 \
    --walkers 1 --output ipi-batch.json
```

Use `--clients cuda:8 --cuda-devices cuda:0 cuda:1` with at least eight beads
to share the same devices across both methods. Inspect the batch-size
histogram and exchange of work between devices before comparing rates.
The [benchmark guide](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md)
describes the setup costs and the projection to a target standard error.

### Device collective variables

`turbomace.cv` evaluates one variable per structure in a packed batch on CPU
or CUDA. Atom indices start at zero within each structure. Bind a variable at
setup, before CUDA graph capture. Each evaluation returns the value, its
gradient over the packed positions, and its derivative with respect to a
homogeneous strain applied to both positions and cell.

```python
from turbomace.cv import Distance

distance = Distance(0, 1, mic=True)
evaluate = distance.bind_centroids(state)
value, gradient, strain = evaluate(state.centroid(), state.cells)
```

For ordinary MD positions use `distance.bind(offsets, cells, pbc)`, with the
final atom count included in the offsets and one three-axis periodicity mask
per structure. Distances, angles, torsions (radians), weighted group distances,
gyration radii, optimally aligned RMSDs, rational coordination sums,
Steinhardt bond-orientational order, Cartesian components, cell lengths and
volumes can also be combined with `LinearCombination`. Supply contiguous molecular order within a periodic group
so consecutive atoms identify the intended images. `mic=False` uses continuous
coordinates. `cv.from_dict(variable.to_dict())` restores a variable.

`Steinhardt(sites, r0, l=6)` measures crystalline order, for example to drive
nucleation. Each ordered pair of a site and a neighbour (by default the other
sites) is weighted by the same rational switch as `Coordination` (`r0`, `d0`,
`n`, `m` and a finite `cutoff`) and contributes the orthonormal spherical
harmonics of its minimum-image direction. The two modes differ for disordered
or polycrystalline structures:

- `mode="local"` (the default) averages the per-site magnitudes
  q_l(i) = (4π/(2l+1) Σ_m |q_lm(i)|²)^½ with q_lm(i) = Σ_j s_ij Y_lm(r̂_ij) / Σ_j s_ij.
  PLUMED's `Q6 ... MEAN` (symfunc module) is the same mean without the
  4π/(2l+1) factor: it equals this value times ((2l+1)/(4π))^½ when its
  `SWITCH={RATIONAL ... D_MAX=}` uses the same cutoff.
- `mode="global"` is the magnitude of the bond average Σ_ij s_ij Y_lm / Σ_ij s_ij
  (Steinhardt, Nelson and Ronchetti, 1983).

A perfect crystal gives the same value in both modes: for first-shell weights,
Q4 and Q6 are 0.191 and 0.575 for fcc, 0.097 and 0.485 for hcp, 0.509 and 0.629
for bcc (8 neighbours) and 0.764 and 0.354 for simple cubic. A site with no
bond inside the cutoff contributes zero with a zero gradient, as does a site
whose q_lm all vanish (an icosahedron for l = 4), where the magnitude has no
derivative. One bond gives q_l = 1 whatever its weight, so choose a cutoff
that keeps several neighbours. Each pair takes one periodic image, so `bind`
refuses periodic cells narrower than twice the cutoff.

On CUDA the cost and memory grow as the number of sites times the number of
neighbours, because a captured graph needs fixed shapes. The CPU evaluates only
the pairs inside the cutoff. On four cores, Q6 over every atom of a 500-atom
copper cell takes about 15 ms in fp32, next to 45 ms for energy, forces and
stress with MACE-MP-0b2 small. Compare a local mean and a global Q6 with
a resident force and virial call from a checkout. Use a model covering Cu.

```bash
turbomace bench collective-variables --model mp0b2-small.tmace --device cpu \
    --steinhardt 32 108 256 500 --warmup 5 --samples 30 --output q6-cpu.json
```

For CUDA, use `--device cuda --output q6-cuda.json`. Start with 32 atoms
and increase the cell size after checking the memory requirement. Each size,
precision and mode runs in a fresh process. The model uses fp32. The benchmark
warms up the model, keeps it resident and then measures the CV, its gradient
and its strain derivative in fp32 or fp64. The possible directed pair count
is an upper bound before filtering. On CUDA, the force and virial stay on
the device. The separate replay measurement excludes capture time and checks
all three replay outputs against eager evaluation.

Process peak RSS covers startup through the indicated phase, including
the resident model. CUDA reports separate PyTorch allocation peaks for
model setup and evaluation, eager CV binding and evaluation, and capture
and replay. `torch_extra_peak_bytes` is the increase over the allocation at
the start of each phase. `engine_device_bytes` counts the engine buffers
separately and excludes the CUDA context and spline tables.

For a vector of `d` CVs, call `cv.bind_many(variables, offsets, cells, pbc)`
once. The resulting callable takes the current positions and cells and returns
values of shape `(systems, d)`, gradients of shape `(atoms, d, 3)` and strain
derivatives of shape `(systems, d, 3, 3)`. Columns follow the input order.

## Centroid sampling timings

On an A100 with MACE-OFF23 small and 64 water molecules, the CUDA test above
measured the following times over 100 steps in ms per step (job 65132651).
The 32-bead run used classical initialization.

| Beads | Unbiased | PLUMED | Native graphs | Native direct |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.97 | 3.52 | 3.24 | 5.76 |
| 32 | 6.34 | 6.89 | 6.60 | 9.11 |

Native graphs and unbiased dynamics each recorded 59 host synchronizations
at 8 beads and 82 at 32 beads. PLUMED recorded 117 and 128 respectively.
These are short timings. In a separate run (job 65132587) native graphs
took 3.76 ms versus 3.65 ms with PLUMED at 8 beads.
