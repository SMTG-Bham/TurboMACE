# Sharing model corrections in alloy Monte Carlo (29 December 2026)

## Nearest-site attribution

With MACE-MP-0 medium, a 14 Å separation still allowed errors of several
meV. Simply giving each row to its nearest move shifted far more energy
between moves than the actual interaction. The sampler uses one correction
for each connected group of overlapping reaches. It never uses this
attribution to decide an acceptance.

| Closest sites, Å | Single RMS, meV | Single max, meV | 12 sites RMS, meV | 12 sites max, meV | 12 sites max interaction, meV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 0 | 0 | <1e-10 | <1e-10 | <1e-10 |
| 20 | 0.00051 | 0.0015 | 0.00090 | 0.0029 | 8.5e-9 |
| 17 | 0.105 | 0.259 | 0.225 | 0.477 | 0.00034 |
| 14 | 2.70 | 5.16 | 4.99 | 8.37 | 0.0090 |
| 12 | 7.20 | 21.7 | 20.9 | 43.5 | 0.0967 |
| 10 | 34.5 | 85.4 | 27.9 | 56.1 | 0.288 |

Each bin starts at the listed distance and extends 0.6 Å upwards. Each
entry uses 16 pairs, hence 32 changes. Each change either flips one site
or interchanges six Cu and six Ni in a 5.4 Å radius. The cells and
occupations are held fixed between trials. A single hot configuration and
a short transverse cell limit generalisation.

Each pair has three stored-sum evaluations. For the first move compare its
share of the combined change with both $E_A-E_0$ and $E_{AB}-E_B$.
Do the same for the second. Because both shares sum to the combined
change, accepting the other move just swaps and negates the two errors.
RMS and maximum absolute error are identical on either background.
The interaction is $E_{AB}-E_A-E_B+E_0$. These samples establish no upper
bound for future pairs or for larger batches.

Prepare a disordered 1,344-site CuNi configuration with MACE-MP-0b2 small.
The last snapshot here had 938 K kinetic temperature. The two short NVT
runs prepare a hot test input without claiming equilibrium.

```python
import numpy as np
from ase.build import bulk
from ase.io import write
from turbomace import load
from turbomace.md import Langevin, MD, NVT

small = load("mp0b2-small.tmace", device="cpu", precision="fp64", radial="exact", num_threads=3)
at = bulk("Cu", "fcc", a=3.60, cubic=True).repeat((4, 4, 21))
at.numbers[np.random.default_rng(77).permutation(len(at))[:len(at) // 2]] = 28
at.rattle(.02, seed=77)
md = MD(small, ensemble=NVT(Langevin(friction=.025)), timestep=2., seed=77, noise="hash", log_interval=10)
for steps in (10, 90):
    run = md.run(at, temperature=900., steps=steps)
    assert not run.failed
    at = run.atoms
write("hot.extxyz", at, write_results=False)
```

```sh
turbomace bench swap-overlap mp0-medium.tmace hot.extxyz --threads 3 --pairs 16 --output errors.json
```

CPU fp64 with exact radial functions, three threads on a shared AMD EPYC
9V74, ASE 3.30.0. SHA-256 prefixes of the small export, medium source
checkpoint and medium export were `923523bc977d`, `01bfe2210013` and
`0d86f552fc69`. The snapshot's digest began `3daca25a22e2`.

## Joint corrections in a smaller cell

In a 256-site column with MACE-MP-0b2 small, a 16-sample pilot, four
cheap proposals per sphere, radius 3 Å and one global block in five,
the CPU stored-sum and full paths gave identical occupations after each
of 60 blocks at 750 K for each spacing below (seed 0). At blocks 1, 16,
35 and 60, energies agreed with independent evaluations to within
$2\times10^{-12}$ eV. The largest joint decision covered six proposals.

At 1200 K, four starts of 320 blocks each with the first 80 discarded
gave the following values. The fraction counts unlike first-neighbour
pairs. Proposals, decisions and changed sites per block include warmup
and the 256 global blocks. Each gap is between **sphere surfaces** here.

| Gap, Å | Proposals | Decisions | Most in one group | Sites per block | eV/atom | Unlike fraction | Worst split R-hat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separated | 1731 | 1731 | 1 | 1.880 | −4.90320 | 0.5034 | 1.95 |
| 17 | 1784 | 1784 | 1 | 1.870 | −4.90287 | 0.4890 | 1.87 |
| 14 | 1763 | 1763 | 1 | 1.884 | −4.90236 | 0.4932 | 1.52 |
| 0 | 4647 | 1374 | 7 | 1.664 | −4.90377 | 0.4943 | 2.24 |

No schedule passed 1.05 for energy, unlike count and the long wave
together. These short runs do not establish equilibrated order or a gain
in independent samples per second. Zero gap led to fewer changed sites
despite many more proposals. The default retains separated spheres.

```python
from turbomace import load
from turbomace.md import SurrogateSwapMonteCarlo
from bench.surrogate_swap import structure, observer, chains_of

model = load("mp0b2-small.tmace", device="cpu", precision="fp64", radial="exact", num_threads=3)
at = structure((2, 2, 16))
fit = SurrogateSwapMonteCarlo(model, seed=0).fit(at, samples=16, batch=4)
mc = SurrogateSwapMonteCarlo(model)
for gap in [None, 17., 14., 0.]:
    opts = dict(region_radius=3., global_interval=5, region_gap=gap, local=True)
    stats = chains_of(mc, at, 4, fit, 1200., 320, 4, observer(at), region=opts)
    print(gap, stats)
```

## Time spent choosing regions

On 10,976 atoms (14 conventional cells per axis), shuffling once and
filtering out blocked centres in bulk reduced the median selection time
from 2.98 to 1.48 ms at a gap of 14 Å, and from 3.16 to 1.78 ms at 17 Å.
The respective mean region counts were 7.5 and 4.0. With 5,324 atoms the
same times fell from 1.39 to 0.56 ms and from 1.12 to 0.41 ms. These
are just the geometry and surrogate-edge checks per block. They exclude
construction of the sphere and shell tables, cheap moves and model calls.

Compared with `b3f04870` using `bench.surrogate_swap.structure` and
`ShellSurrogate(at, shells=2, cutoff=4.5)`, radius 5.4 Å and an alternating
order. All chosen site lists agreed exactly for seeds 0 through 24,
including seed 0 for warmup. The same check passed at 2,048 atoms.
