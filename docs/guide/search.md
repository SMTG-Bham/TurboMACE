# Global search

`turbomace.search` looks for the lowest-energy structure with basin hopping or minima hopping. It
runs many independent walkers at once, one per input structure: every trial relaxes the trial
structures of all walkers in one batched {doc}`relaxation <relax>` (and minima hopping runs their
escape MD in batched {doc}`MD <md>` calls), so on a GPU a few dozen walkers cost little more than one.

```python
import numpy as np
import turbomace as tm
from ase import Atoms
from turbomace.search import search, BasinHopping

model = tm.load("model.tmace", device="cpu")          # "cuda" for a GPU

def random_cluster(n, rng, box=6.0, dmin=2.2):
    """n Cu atoms at random in a box, no two closer than dmin (Å)."""
    pos = []
    while len(pos) < n:
        p = rng.uniform(0, box, 3)
        if all(np.linalg.norm(p - q) > dmin for q in pos):
            pos.append(p)
    return Atoms(f"Cu{n}", positions=pos)

rng = np.random.default_rng(0)
walkers = [random_cluster(13, rng) for _ in range(8)]           # eight random starts

results = search(walkers, model, BasinHopping(temperature=300, step=0.5), steps=50, seed=0)
best = min(results, key=lambda r: r.energy)
print(best.energy, len(best.minima), best.acceptance)
best.best.write("best.xyz")
```

Each walker draws from its own random stream (`seed` and the walker's index), so a run is
reproducible and a walker's result does not depend on the other walkers. You get one
{class}`~turbomace.search.SearchResult` per walker:

| Attribute | Meaning |
| --- | --- |
| `best`, `energy` | The lowest minimum the walker visited and its energy (eV) |
| `atoms` | The walker's current minimum at the end |
| `minima`, `minima_energies` | The distinct minima visited, in the order found |
| `log` | One row per trial: `step`, the trial minimum's `energy`, the `current` and `best` energies, `accepted`, `outcome` (0 new, 1 revisited, 2 the current minimum, -1 failed) and the method's step size, temperature or `ediff` |
| `trials`, `accepted`, `acceptance` | Counters |

## Options of `search`

| Argument | Default | Meaning |
| --- | --- | --- |
| `method` | | `BasinHopping(...)` or `MinimaHopping(...)` |
| `steps` | `100` | Trials per walker |
| `seed` | `0` | Seed of all walkers' random streams |
| `stop_energy` | `None` | Stop a walker once its best energy is at or below this (eV); one value or one per walker |
| `callback` | `None` | Called as `callback(step, results)` after every trial |
| `skin`, `max_atoms`, `max_systems` | | Passed to `relax` and `md` |

## Basin hopping

Basin hopping (Wales and Doye, *J. Phys. Chem. A* 101, 5111 (1997)) displaces every atom at random,
relaxes, and accepts the new minimum with the Metropolis rule at `temperature`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `temperature` | `100` | Metropolis temperature (K) |
| `step` | `0.5` | Initial displacement (Å): each coordinate moves by up to ± `step` |
| `target_acceptance` | `0.5` | Adapt the step towards this acceptance ratio (`None`: fixed step) |
| `adjust_interval`, `adjust_factor` | `10`, `0.9` | How often and by how much the step is adapted |
| `from_minimum` | `False` | Displace the current minimum itself rather than the configuration it relaxed from |
| `container` | `None` | Radius (Å) of a sphere about the centre that keeps clusters from evaporating |

## Minima hopping

Minima hopping (Goedecker, *J. Chem. Phys.* 120, 9911 (2004)) escapes from the current minimum with
a short MD run, relaxes, and adapts both the escape energy and the acceptance threshold so that the
search keeps moving to new minima.

```python
from turbomace.search import MinimaHopping

results = search(walkers, model, MinimaHopping(temperature=1000, ediff=0.5, timestep=1.0), steps=30)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `temperature` | `1000` | Initial escape kinetic energy, as a temperature (K) |
| `ediff` | `0.5` | Initial acceptance threshold (eV) above the current minimum |
| `mdmin` | `2` | Stop the escape MD at the `mdmin`-th minimum of the potential energy |
| `timestep` | `1.0` | MD time step (fs) |
| `md_max_steps` | `2000` | Longest escape |
| `alpha1`, `alpha2`, `beta1`, `beta2`, `beta3` | Goedecker's values | Feedback factors for `ediff` and the escape energy |

## Local relaxation and duplicates

Both methods take the settings of their local relaxations and of the test for "the same minimum":

| Argument | Default | Meaning |
| --- | --- | --- |
| `optimizer` | `LBFGS()` | Any {doc}`relax <relax>` optimiser |
| `cell` | `NoCell()` | `ExpCell(...)` to relax the cell of periodic structures too |
| `fmax` | `0.01` | Force threshold of the relaxations (eV/Å) |
| `relax_steps` | `1000` | Step limit of each relaxation |
| `energy_tol` | `1e-3` | Two minima are the same if their energies differ by less than this (eV) ... |
| `distance_tol` | `0.05` | ... and their sorted interatomic distances by less than this (Å); `None` compares energies only |

The distance comparison stores all pair distances of each minimum; for structures of more than a
few thousand atoms, pass `distance_tol=None`.

A search runs on one device. To use several GPUs, split the walkers between processes or GPUs
yourself; a single walker over several GPUs is not supported.
