# Search for low-energy structures

A local [relaxation](relax.md) finds one nearby minimum. Global searches
repeat the relaxation after moving the atoms. Start several independent
walkers at once to share the force evaluations. Each walker owns its
random draws, acceptance state and lowest energy. The cell stays fixed.

## Basin hopping

[Basin hopping](https://doi.org/10.1021/jp970984n) compares energies
after relaxation. It accepts downhill moves. For a higher minimum at
energy difference ΔE it accepts with probability exp(−ΔE / kBT).
The driver compares ΔE with −kBT log(u) for a uniform draw u.

```python
import numpy as np
from ase import Atoms
import turbomace as tm
from turbomace.hopping import BasinHopping

model = tm.load("model.tmace")
rng = np.random.default_rng(321)
octahedron = 1.92 * np.vstack([np.eye(3), -np.eye(3)])
starts = [Atoms("Al6", positions=octahedron + rng.normal(0, 0.2, (6, 3)))
          for i in range(8)]

search = BasinHopping(model, seed=17, temperature=640, displacement=0.63)
results = search.run(starts, steps=10, fmax=0.012)
best = min(results, key=lambda r: r.energy)
print(best.energy, best.accepted, best.current_energy)
print(best.atoms.get_forces())
```

The initial quench must converge. A later failed or unconverged quench
records `quench_failed` and leaves the current state untouched. Inspect
`result.history` to see every proposal. A walker can finish above the
lowest energy it found. `result.atoms` holds that lowest minimum and
`result.current` holds the last accepted state. Compare total energies
only across systems with a common physical reference.

The default proposal adds an independent uniform displacement to each
Cartesian coordinate and then applies the constraints. Use `FixAtoms`
or `FixCartesian` to keep a substrate or selected axes fixed. Set
`proposal=` to return your own array of moves in Å. For example, a
single-atom proposal reduces the chance of collisions in a dense cell.

```python
def one_atom(atoms, rng, displacement):
    moves = np.zeros_like(atoms.positions)
    moves[rng.integers(len(atoms))] = rng.uniform(-displacement, displacement, 3)
    return moves

search = BasinHopping(model, proposal=one_atom, adapt_interval=10)
```

At a positive `adapt_interval` the distance increases by a factor of
1.1 if a majority of those proposals were accepted. It decreases by the
same factor for a minority. A tie leaves the distance unchanged. The
adapted value stays between 0.001 and 10 Å. These walks search for low
energies. They do not sample a physical equilibrium distribution.

## Minima hopping

[Minima hopping](https://doi.org/10.1063/1.1724816) starts each escape
at the last accepted minimum with fresh Maxwell-Boltzmann velocities.
The fixed-cell NVE trajectory stops after a chosen number of local minima
in the potential energy. The next sample must be strictly higher to
confirm the dip. The quench starts at the dip itself.

```python
from turbomace.hopping import MinimaHopping

search = MinimaHopping(model, temperature=1250, timestep=2, mdmin=1,
                       max_md_steps=128, window=0.5, seed=17)
results = search.run(starts, steps=5, fmax=0.012)
for r in results:
    print(r.minima_count, r.energy, r.temperature, r.window)
    print([(h.turn_step, h.md_steps, h.outcome) for h in r.history])
```

Choose a timestep for your lightest atoms and shortest vibrational period.
For unconstrained systems with multiple atoms the initial centre-of-mass
motion is removed. Input momenta are discarded. Each walker tracks its
own accepted minima and adapts two parameters.

| Outcome | Effect on the next launch |
| --- | --- |
| `same`, `revisit` | Keep the current minimum and multiply the temperature by 1.1. |
| `accepted` | Move to the new minimum. Divide temperature by 1.1 and the window by 1.02. |
| `rejected` | The new minimum costs at least the window above the current energy. Divide temperature by 1.1 and multiply the window by 1.02. |
| `md_limit` | No confirmed turn within the step budget. Skip this quench and raise the temperature. |
| `md_failed`, `quench_failed` | Keep the current minimum and reduce the temperature. |

The launch temperature has an upper limit. The acceptance window is in
eV per structure. The lowest-energy record includes all converged
quenches, even a slightly lower return to the same basin.

Minima match when both the energy difference and the largest mismatch
of sorted pair distances are within tolerance. The distances use minimum
images and are sorted separately for each species pair. They ignore
translations, permutations of identical atoms and cluster rotations.
Distinct structures can share this fingerprint, including mirror images.
Consider tighter tolerances or a separate structural analysis if these
cases matter. Most same-basin returns need only a displacement check.
Otherwise the driver sorts the distances within each species pair in
place. It computes periodic distances in tiles and excludes any vacuum
vector from the image search. Comparing two complete distance lists
still needs about `8 * N * (N - 1)` bytes for N atoms, plus temporary
space for a tile. `distance_tolerance=None` uses only the energy and can
merge degenerate minima.

On a CPU TurboMACE model the default `escape_backend="auto"` reuses the
force from the last quench. It advances the velocities at half steps and
retains one preceding geometry. Each walker leaves the batch immediately
after the confirming sample. The memory for its trajectory is independent
of the escape length. Set `skin=0` to rebuild the neighbour list each step.

Other models use the [MD driver](md.md). Choose `escape_backend="md"` for
the same path on CPU. It evaluates up to `chunk_size` steps per batch and carries
the two latest energies between batches. `turn_step` records the selected
geometry. `md_steps` includes any extra work through the end of the batch.
Smaller chunks reduce spare steps while increasing driver launches.

## Stop and resume walkers

```python
def stop_at_ten(result):
    if len(result.history) >= 10:
        return False

first = search.run(starts, structure_ids=range(10, 18), steps=20,
                   callback=stop_at_ten)
more = search.resume(first, steps=5)
```

The callback receives an independent snapshot after each proposal.
Returning `False` stops that walker. Omit the callback to avoid copying
its growing history. `target_energy` stops each walker separately as
soon as its best energy reaches the specified total in eV.

To split or reorder the starts, supply the same unique `structure_ids`.
A proposal's random stream depends on the seed, structure ID and attempt
number. Resume with the same model, criteria and settings and unmodified
results. No initial relaxation is repeated. Hardware rounding or changing
the batch size can still affect decisions near a threshold. Neither
search guarantees that the lowest sampled minimum is the global one.

### Continue in a new process

Save a single walker or the whole batch between hops. This includes
accepted minima, physical forces, temperature, proposal count and history.
The saved force starts the next CPU escape without a new quench.

```python
search.save_checkpoint("walks.json.gz", first)
# Recreate the model and search with the same settings in the next process.
walks = search.load_checkpoint("walks.json.gz")
continued = search.resume(walks, steps=5)
```

The driver checks the model, execution settings and search configuration.
Keep the same run-time `fmax` and `relax_steps`. Metadata must survive an
ASE JSON round trip. A custom potential or proposal must implement
`checkpoint_fingerprint()` returning a stable identity for all its settings.
Proposal randomness must come from the supplied generator.
Save trusted files in an existing directory. A completed write replaces
the old file atomically. To limit I/O, checkpoint after several hops.

See the [global optimisation API](../reference/modules/hopping.rst).
