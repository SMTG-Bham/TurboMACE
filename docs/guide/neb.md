# Nudged elastic bands

Use a nudged elastic band (NEB) to find a path between two local minima.
TurboMACE batches energy and force calls for the moving images. ASE supplies
the optimiser, interpolation, constraints and trajectory format. You can also
[keep ASE's band implementation](#use-an-existing-ase-band).

## A copper vacancy hop

Choose a model that supports copper. Make a vacancy and move a nearest neighbour
into it. Relax the two endpoints independently in the same fixed cell.
Keep the same atom ordering in every image.

```python
import numpy as np
from ase.build import bulk
from ase.optimize import BFGS, FIRE
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.neb import NEB

model = load("model.tmace", device="cpu", num_threads=4)
start = bulk("Cu", "fcc", a=3.62, cubic=True) * (2, 2, 2)
vacancy = start.positions[0].copy()
del start[0]
end = start.copy()
end.positions[0] = vacancy
for atoms in (start, end):
    atoms.calc = TurboMACECalculator(model)
    if not BFGS(atoms, logfile=None).run(fmax=0.002, steps=250):
        raise RuntimeError("The endpoint needs more relaxation")


def path():
    # Two endpoints and seven internal images. Each image is a distinct Atoms.
    return [start.copy() for _ in range(8)] + [end.copy()]


images = path()
band = NEB(images, model, climb=True, k=0.1)
band.interpolate(mic=True, apply_constraint=True)
with FIRE(band, trajectory="hop.traj", logfile=None) as opt:
    if not opt.run(fmax=0.025, steps=250):
        raise RuntimeError("Inspect the unconverged band before using its barrier")

force = band.get_forces()
energies = band.energies
print("Peak image", band.imax)
print("Forward barrier (eV)", energies[band.imax] - energies[0])
print("Reverse barrier (eV)", energies[band.imax] - energies[-1])
print("Largest band force (eV/Å)", np.linalg.norm(force, axis=1).max())
```

The two barriers are relative to the endpoints. This small cell is an example.
Check convergence with respect to the supercell, number of images, starting path
and force tolerance before using a migration barrier. A saddle can connect a
different pair of minima. Relax downhill from both sides to check connectivity.

### Run FIRE without observers

For a run that needs only the final path, use the same interpolated band
and replace the optimiser block above with

```python
result = band.run_fire(fmax=0.025, steps=250)
print(result.steps, result.fmax)
if not result.converged:
    raise RuntimeError("Inspect the unconverged band before using its barrier")
```

ASE FIRE can ask for forces several times before moving an atom. This
driver reuses the coupled forces for these reads. Each position write
invalidates the entire projection, including the forces on stationary
neighbours. Reuse ends when the call returns or raises. The inference
batch size, number of model calls and FIRE step rule stay the same.

On CUDA `run_fire`, `run_anderson` and the unobserved stages of `AutoNEB` keep
the images on the GPU. The forces of the band and the step of the optimiser run
there, and the neighbour list is kept while the atoms move little. The steps are
the same up to rounding. This needs `NEB` with improved tangents, at most 8,192
atoms per image, a `batch_size` that holds all moving images and
`spring_step=0`. Other bands run on the host. A path also runs on the host
if an atom has two equally near images in the next structure or two interior
images tie for the highest energy with climbing enabled. This preserves ASE's
choice of climbing image. Set `TM_NEB_FUSED=0` to use the host for every band.

Keep the model and images private during the call. Reuse applies to
improved tangents on standard ASE images with TurboMACE calculators and
either no constraints or `FixAtoms`. Other bands use ordinary force
requests. For logging, trajectories, observers or other FIRE controls,
use ASE's optimiser directly. `AutoNEB(optimizer=FIRE)` also uses this
optimisation for unobserved solves with the default settings or just
`dt` and `maxstep` overrides.

## Grow a path with AutoNEB

When several initial images would be guesses, supply just the endpoints or
a few intermediate images in path order. `AutoNEB` grows the path in memory.
With the relaxed `start` and `end` above, try

```python
from turbomace.neb import AutoNEB

driver = AutoNEB(model, n_max=9, n_simul=3, climb=True)
result = driver.run([start, end], fmax=0.005, steps=250)
if not result.converged:
    raise RuntimeError("The final band did not reach the force target")
print(result.barrier, result.reverse_barrier, result.peak)
print(result.stages[-1].fmax, result.calls, result.evaluations)
```

The atom order, cell, periodicity, constraints and model inputs must agree.
The input calculators are ignored. The driver starts with up to three
moving images by default, then inserts one image at a time. Linear
interpolation uses minimum images by default and preserves the supplied
direction on half-cell ties. Use `mic=False` for a deliberately longer
initial displacement. For a slab or wire only the periodic lattice
vectors enter the minimum-image search. Length and insertion checks
share a short-distance bound, so nearby atoms need no search. Inspect the path for the
intended periodic hop and for coincident atoms. Try `interpolate="idpp"` for
difficult initial paths.

The driver compares the longest gap as a fraction of the path length with
an energy score. Scale the sampled energies to [0, 1] from minimum to
maximum. The score is half the absolute change of the squared scaled energy
across a segment. When the highest score times `space_energy_ratio`
(default 0.5) exceeds the length fraction, the corresponding steep segment
is chosen. Otherwise the longest segment is split. With zero energy range
or `space_energy_ratio=0`, only length matters. On a straight segment,
doubling the stiffness of the two half springs preserves their tension.

Each local solve has its own optimiser and step limit. The initial tolerance
is twice the final target unless you set `insertion_fmax`. The default
optimiser is Anderson. You can supply `optimizer=FIRE` or tune the default
with `optimizer_kwargs={"spring_step": 0.5}`. Only raw physical forces and
energies of unchanged structures carry over between windows. After the last
insertion, every internal image moves in a single solve with uniform springs
and the requested climbing rule. The final residual is the maximum per-atom
force norm across this whole band. Use `batch_size` to bound inference
memory even for this last solve. Review the intermediate stage records
and check that a displaced saddle relaxes to the intended endpoints.

### Continue after a completed window

The optional callback receives a `BandStage` and independent ASE snapshots
with unprojected forces. For example, keep the most recent window in memory.

```python
latest = {}


def checkpoint(stage, images):
    latest.update(stage=stage, images=images)


driver.run([start, end], fmax=0.005, steps=250, callback=checkpoint)
continued = driver.run(latest["images"], resume=latest["stage"],
                       fmax=0.005, steps=250)
```

To continue in another process, write the matching stage and snapshots
together. Checkpointing is optional. This example keeps the last completed
window before climbing.

```python
def save_window(stage, images):
    if not stage.final:
        driver.save_checkpoint("window.json.gz", stage, images)

driver.run([start, end], fmax=0.005, steps=250, callback=save_window)
# Recreate the model and driver with the same settings before loading.
continued = driver.run(resume="window.json.gz", fmax=0.005, steps=250)
```

The driver checks the model, search settings and image count. It saves
the spring constants and requires each structure, including its model
inputs, to survive a round trip through ASE JSON. A completed write
atomically replaces the old file. Only load trusted files. Keep the
same run-time tolerances on restart. Passing the path directly restores
raw energies and forces. A new insertion needs only the new image and
any that move. `stage, images = driver.load_checkpoint(path)`
lets you inspect the band before calling `driver.run(images, resume=stage)`.
Supplying images explicitly recomputes their physical results together.
Regrouping images can change the last few digits of energies and forces.
A final-stage checkpoint starts a fresh full-band solve. Counts in the
returned result cover the current run.

The insertion rule follows the geometric and energy criteria of
[Kolsbjerg, Groves and Hammer (2016)](https://doi.org/10.1063/1.4961868).
The window schedule and final uniform solve can give a different path
from ASE AutoNEB. To keep ASE's file-based schedule, pass a callback
that calls `attach_calculators(images, model)`, select `parallel=False`
and use `optimizer=Anderson`.

## Choose an optimiser

Batching saves model calls without changing the requested optimiser. To cut
the number of steps as well, try `Anderson` on a fresh copy of the path. It
fits the **coupled forces** of the whole band towards zero. The force on a
climbing image points uphill along the path, so a line search that requires
the highest energy to decrease can reject a useful move.

```python
from turbomace.neb import Anderson

trial = NEB(path(), model, climb=True, k=0.1)
trial.interpolate(mic=True, apply_constraint=True)
with Anderson(trial, logfile=None) as opt:
    if not opt.run(fmax=0.005, steps=250):
        raise RuntimeError("The band needs more work")
    print("Steps", opt.nsteps)
trial.get_forces()
print("Peak image", trial.imax)
print("Forward barrier (eV)", trial.emax - trial.energies[0])
print("Reverse barrier (eV)", trial.emax - trial.energies[-1])
```

For the final path alone, replace the `with Anderson(...)` block and
the following `trial.get_forces()` with

```python
result = trial.run_anderson(fmax=0.005, steps=250)
if not result.converged:
    raise RuntimeError("The band needs more work")
print("Steps", result.steps, "Final maximum force (eV/Å)", result.fmax)
```

This shares the projection across reads under the
[same conditions as FIRE](#run-fire-without-observers). It accepts
`scale`, `maxstep`, `memory` and `spring_step`. Use the optimiser
directly to record a trajectory or attach observers.

Changing the optimiser changes the trajectory. Compare the same starting
images **at the same force tolerance**. The second example uses a tighter
target than the first. Repeat both at the tighter target before comparing
their barriers. Check the peak geometry as well as the energy.

- `Anderson` uses up to `memory=8` recent steps and force differences. The
  initial `scale=0.05` Å²/eV sets the displacement per unit force. The
  last step gives an estimate of the inverse stiffness. The largest proposed
  displacement per atom is capped at `maxstep=0.15` Å. For a stiff system
  or a poor initial path try a smaller scale and cap.
- The fit is regularised to handle dependent steps. The optimiser discards
  it if the climbing role changes, the force norm more than doubles, or
  the prediction points against the force. Convergence always uses evaluated
  forces. Start a fresh optimiser if you change the spring constants,
  constraints or climbing option.
- ASE's `MDMin` is a low-memory option. Its time step can need adjustment for
  stiff molecules. FIRE and L-BFGS without a line search also work. Compare
  complete runs and report any that reach the step limit.

See the [comparison of four optimisers](../performance.md#choosing-an-neb-optimiser)
for step counts, timings and barrier differences on copper and aluminium.

### When image spacing is slow to relax

A long band can have several images crowded together even when the spring
forces between neighbours are small. For a tight force target or an uneven
start, try `Anderson(trial, spring_step=0.5)` on a fresh band. The default
`spring_step=0` keeps the ordinary coupled forces for mixing. The option
requires TurboMACE NEB or DyNEB, improved tangents and positive springs.

On a straight path with fixed ends, equal tension means lengths proportional
to the reciprocal spring constants. A cumulative sum of the desired length
changes gives the displacement of each image along the path. At the initial
scale, before mixing and clipping, `spring_step=0.5` corrects half the
spacing error. A value of 1 would balance the whole straight path in one
step under those assumptions.

The correction uses the lengths and tangents from the last projection. It
needs no extra model evaluation. The climber, frozen images in DyNEB and
images with a zero tangent split the path into separate intervals. The
climber still takes its full climbing force. The optimiser tests the
original band force against `fmax`. On a curved path the tangent changes
and mixing can change the step. Check that the images remain in order.
Short paths and stiff molecules can take more steps with this option.
See the [comparison at two tolerances](../performance.md#balancing-the-springs).

If a band stalls, plot the path and inspect neighbouring displacements.
Two successive segments pointing almost exactly against each other can
indicate that images have passed one another. Start again from an ordered
path. A stable peak energy alone does not establish convergence.

## Choose a path and read its forces

- The default method is `"improvedtangent"`. Each displacement and spring length
  is shared by the images on either side. The spring constant `k` in eV/Å² can
  be a scalar or one value per segment. Other ASE methods use ASE's projection.
- `mic=True` selects minimum-image interpolation. Check that the chosen periodic
  crossing is the intended hop. The force calculation tests direct and wrapped
  displacements against a strict bound from the periodic cell vectors. Ties
  and uncertain displacements go to ASE's minimum-image search.
- For a difficult path, try `band.interpolate(method="idpp", mic=True,
  apply_constraint=True)`. Inspect the initial images for collisions. You can
  start with `climb=False`, relax the path, set `band.climb = True` and start a
  fresh FIRE optimiser. A vanishing tangent leaves the physical force unchanged.
- The highest internal image climbs by reversing the parallel component of
  the physical force and dropping the spring. `band.get_forces()` returns the
  coupled forces for internal images as a flattened array of three-vectors.
  `band.get_residual()` follows the installed ASE convention and can exclude
  the climber. Use the optimiser's convergence result.
- `atoms.get_forces(apply_constraint=False)` on an individual image gives its
  physical force. The trajectory contains these unprojected forces and energies,
  including the endpoints. Read the final band with
  `ase.io.read("hop.traj", index="-9:")` for this nine-image example.

## Dynamic relaxation

`DyNEB` holds converged images still while their neighbours continue to move.
The spring or climbing role of a stationary image can change. Every ordered
decision includes all earlier accepted moves. Use the same `fmax` for the
band and its optimiser, including when using `Anderson`.

```python
from turbomace.neb import DyNEB

target = 0.025
dynamic = DyNEB(path(), model, climb=True, fmax=target, scale_fmax=0.0)
dynamic.interpolate(mic=True, apply_constraint=True)
result = dynamic.run_fire(steps=250)
if not result.converged:
    raise RuntimeError("Inspect the unconverged dynamic band")
```

Both `dynamic.run_fire()` and `dynamic.run_anderson()` default to the
band's own force target. On a private band with improved tangents and
standard images, the ordered sweep starts from the last **unmasked**
forces. A move can reactivate a neighbour or change the climbing image.
The sweep updates those decisions as it goes. When evaluating moves
one at a time, only the moved image needs a new check before the next
decision. An ordinary call to `get_forces()` after the run checks the
whole band again.

With `scale_fmax=0`, all images have the same tolerance. A positive value
allows a larger force away from the peak. The threshold is `fmax * (1 +
scale_fmax * distance)`, where distance is the Euclidean separation from
the current peak in configuration space. The peak retains its full band force.

For unconstrained images and `FixAtoms`, TurboMACE can evaluate likely moves
together. It prepares the two possible incoming segments and checks each actual
decision in order. Discarded proposals never overwrite the image's physical
results. A newly active image can require another model call. Use `prefetch=False`
to evaluate accepted trials on demand. General position constraints always use
the per-image decision path.

## Use an existing ASE band

To retain ASE's own force projection, give each image its own calculator with
a shared model. Leave image parallelism off so that a single engine sees
the batch. This also works for ASE's own `DyNEB`.

```python
from ase.mep import NEB as ASEBand
from turbomace.neb import attach_calculators

images = path()
attach_calculators(images, model, batch_size=4)
ase_band = ASEBand(images, method="improvedtangent", climb=True)
ase_band.interpolate(mic=True, apply_constraint=True)
```

Both interfaces replace existing calculators. Pass a loaded model, a program or
a file path. A path is loaded once. The initial evaluation includes the endpoints.
After that, only changes to physical inputs such as coordinates, species, cell,
periodicity, head, charge or spin require new model results. The band still
recomputes its coupled forces. If you change the number of images, construct a
new band or attach calculators again.

## Tune the batch and neighbour list

- Set `batch_size` to cap the number of images submitted together. Packing
  amortises call overhead but increases peak workspace. By default all changed
  images go together, except on a single CPU thread with at least 24 atoms
  per image, where the default is one. An explicit size overrides this choice.
- On CPU, try `skin=0.12` (Å) for small moves in a fixed cell. The list includes
  a shell beyond the model cutoff. Motion is measured from the last build.
  The list can be reused if the two largest displacement lengths in each
  image sum to less than the skin. If this fails, the code checks the
  [diagonal of the box containing the displacement vectors](https://github.com/osoulas/mace-lean/blob/61cb9518/MaceLean/BandList.lean).
  A diagonal shorter than the skin bounds the change of every bond vector,
  even when different images drift in different directions. Both tests
  reserve space for roundoff. No atom is recentered. Changing species, cell
  or periodicity invalidates the list. Extra neighbours cost time, so the
  default is zero.
- Compare complete paths to the same convergence criterion. Record wall time,
  memory, accepted steps, peak image, forces and barriers. Near a tie, small
  differences in floating-point sums can change the trajectory. The best
  batch size and skin depend on the model, device and path. See the
  [CPU time and memory comparison](../performance.md#choosing-an-neb-batch-size)
  for the copper example in a larger cell.
- Use the same prepared elements for both runs. When one CPU model sees
  different compositions in sequence, its radial spline tables can change.
  For example, pass `elements=[13, 29]` to `load` before comparing aluminium
  and copper paths. To diagnose spline sensitivity at fixed coordinates,
  repeat with `radial="exact"`.

The force rules follow Henkelman and Jónsson's
[improved tangent](https://doi.org/10.1063/1.1323224), Henkelman, Uberuaga
and Jónsson's [climbing image](https://doi.org/10.1063/1.1329672) and the
dynamic relaxation of Lindgren, Kastlunger and Peterson, JCTC 15, 5787 (2019).
See the [Python API](../reference/modules/neb.rst) for the call signatures.
