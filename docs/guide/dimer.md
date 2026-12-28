# Find a saddle from one minimum

A [nudged elastic band](neb.md) uses endpoints in two basins. A dimer
search needs a starting geometry and an initial direction. It estimates
the local curvature from forces at nearby positions and tries to reach a
stationary point with a negative mode.

## A trial hop

Here the atom adjacent to a copper vacancy moves partway towards the
empty site. Only the initial minimum is relaxed before the search.

```python
import numpy as np
from ase.build import bulk
import turbomace as tm
from turbomace.dimer import Dimer
from turbomace.relax import NoCell, Relaxation

model = tm.load("model.tmace", precision="fp64")
atoms = bulk("Cu", "fcc", a=3.62, cubic=True) * (2, 2, 2)
vacancy = atoms.positions[0].copy()
del atoms[0]
mode = np.zeros_like(atoms.positions)
mode[0] = vacancy - atoms.positions[0]
relax = Relaxation(model, cell=NoCell())
start = relax.run(atoms, fmax=0.0002, steps=300)
if not start.converged:
    raise RuntimeError("Initial minimum did not converge")

driver = Dimer(model, rotation_interval=3)
peak = driver.run(start.atoms, mode, displacement=0.33 * np.linalg.norm(mode),
                  fmax=0.005, steps=130)
if not peak.converged:
    raise RuntimeError("Inspect the force and curvature before continuing")
print(peak.energy - start.energy, peak.fmax, peak.curvature, peak.mode_residual)
```

The trial direction is a Cartesian array with the same shape as the
positions. The search projects out fixed Cartesian components and, for
unconstrained multi-atom systems, translation of the whole structure. It
normalises the remaining direction before applying `displacement` in Å.
`FixAtoms` and `FixCartesian` are supported. For a potential that depends
on the absolute origin, set `remove_translation=False`.

### Verify a saddle

```python
from turbomace.relax import FIRE

downhill = Relaxation(model, cell=NoCell(), optimizer=FIRE())
left, right = downhill.run(peak.sides(displacement=0.15), fmax=0.0002, steps=500)
if not (left.converged and right.converged):
    raise RuntimeError("Downhill relaxation did not converge")
print(peak.energy - left.energy, peak.energy - right.energy)
```

Check the identity of the two minima, including periodic images, against
the intended reaction. A negative mode alone cannot identify which sites
are connected. To verify a first-order saddle, inspect the spectrum with
[vibrations](vibrations.md) on the free degrees of freedom. Look for one
unstable mode after accounting for translations, rotations and numerical
noise. Repeat with a smaller force target or a different separation if
the barrier or curvature is sensitive.

## Rotate and translate

Each rotation minimises a quadratic form in the plane of the current
direction and its residual. The search reuses two directional products
to estimate the rotated product. It uses the physical centre force and
one displaced end by default. Try `two_sided=True` for a centred difference
at every step. The final curvature and residual always use both ends at
the actual final orientation. Use fp64 for small separations.

At positive curvature, a soft spectator vibration can take the search
away from the intended path. The default advances along the supplied
direction until a negative mode appears. Try `escape="mode"` to follow
the instantaneous soft mode instead. At negative curvature the driver
reverses the component of force along the mode and uses a bounded
Anderson step. A new direction or a large force increase can discard the
fit. This method uses the ideas of [Henkelman and Jónsson
(1999)](https://doi.org/10.1063/1.480097).

For a unit vector u, the measured product is the difference between the
minus and plus forces divided by twice the separation. The curvature is
the component along u. The mode residual is the norm of the remaining
component. Convergence requires a negative curvature, a mode residual no
greater than `rotation_tol` and the maximum physical force norm on free
components below `fmax`. A poor starting direction can miss an unstable
mode or reach a different saddle. Try several starts.

## Independent searches in one batch

```python
starts = []
for fraction in (0.25, 0.33, 0.40):
    a = start.atoms.copy()
    a.positions += fraction * mode
    starts.append(a)

results, stats = driver.run(starts, [mode] * len(starts), fmax=0.005, return_stats=True)
print(stats.calls, stats.evaluations, [r.converged for r in results])
```

Independent searches submit their next probes together, without a worker
thread per search. A completed search leaves the batch. Each keeps its
own direction, history and force test. A positive CPU `skin` enables
neighbour reuse. Check elapsed time with and without reuse, as the active
probes can change between batches.

Use `stats.evaluations` to count individual structures and `stats.calls`
to count model submissions. For a TurboMACE model on one CPU thread,
the automatic limit is one structure per call if any start has at least
24 atoms. To measure the cost of grouping on your system, compare
`batch_size=1` with an explicit larger value. Check the call counts
and final forces in both runs.

The default `rotation_interval=1` rotates every step. A larger value
allows a resolved negative mode to carry over to nearby steps if the
magnitude of the estimated negative curvature exceeds four times the mode
residual. This is a heuristic. It can change the selected saddle. Every
candidate for convergence still receives a fresh curvature test.

## Resume an interrupted batch

On a time-limited allocation, save a batch between translations.
Both solvers support the same options.

```python
results = driver.run(starts, [mode] * len(starts), fmax=0.005,
                     checkpoint="saddles.json.gz", checkpoint_interval=5)

# After an interruption, recreate the same model and driver first.
results, work = driver.resume("saddles.json.gz", checkpoint="saddles.json.gz",
                              checkpoint_interval=5, return_stats=True)
print(work.evaluations, [r.evaluations for r in results])
```

Each save replaces the previous file atomically. Active searches reach
the block boundary after translating the centre, before requesting any
forces there. A refinement at a fixed centre finishes first. The file
retains the initial and current direction, translation history, rotation
schedule, target force and original step limit. It includes completed
results in input order. Resuming a completed file takes no model calls.
`work` counts only new evaluations. Each result counts its entire search.

Only open trusted checkpoints. Keep the model and solver settings fixed
and use a separate path for each running job. A custom potential needs
a stable `checkpoint_fingerprint()` covering all force-model inputs.
Choose an interval that balances lost work against the cost of writing
the file and waiting for the slowest active search in each block. Grouping
and numerical roundoff can change when saving is enabled.

## Search a larger subspace

A dimer can stall when the trial direction is an exact positive mode.
For instance, a displacement perpendicular to the reaction at a saddle
can have positive curvature and zero rotational force. Try a second
direction and a short Krylov basis in the same search.

```python
from turbomace.dimer import MinimumModeFollowing

solver = MinimumModeFollowing(model, subspace=5, seed=0)
result = solver.run(start.atoms, mode, displacement=0.5, fmax=0.005)
print(result.converged, result.curvature, result.mode_residual)
```

Each update starts from the previous mode, projects the measured Hessian
products onto the basis and solves the small symmetric eigenproblem.
The residual of the lowest pair supplies the next direction. If a stable
mode has a small residual, one seeded independent direction starts a second
chain in the remaining space. Set `seed=None` to disable this exploration.
The storage cost grows linearly with atom count at fixed `subspace`.

The default uses centred differences throughout. Use `two_sided=False`
to reduce the cost of intermediate products. As with `Dimer`, the final
test measures both ends. A short basis can miss instabilities. Inspect
the spectrum and relax both sides to verify the saddle and endpoints.

On the six Cu vacancy and Al surface starts in the
[CPU measurements](../performance.md#repeated-calls-through-ase),
`rotation_interval=3` with one-sided intermediate products needed
223 structure evaluations, compared with 357 for centred products.
Both schedules took 40 model calls on four threads. Compare the final
barriers, mode residuals and downhill minima when testing this shortcut
on a different system.

Use the minimum and saddle modes to [estimate hopping rates](thermochemistry.md#from-a-saddle-to-a-hopping-rate).
See the [saddle search API](../reference/modules/dimer.rst).
