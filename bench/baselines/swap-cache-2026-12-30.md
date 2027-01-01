# Stored swap sums on MACE-MP-0 medium, 30 December 2026

[Issue #1059](https://github.com/SMTG-Bham/TurboMACE/issues/1059) and the
[earlier comparison with full evaluations](swap-sums-2026-12-24.md).

A CPU model can omit the angular channels of its last convolution when their
projection rounds to zero. The swap engines used to start again from the export,
which keeps all the weights. They now follow the model's decision at load time,
including its fp64 checks for large factors. Only the weights of the layer being
built need a temporary copy. Neither the export nor the decision rule changed.

## Time for a walker

MACE-MP-0 medium on a shared AMD EPYC 9V74, one pinned logical CPU, one OpenMP
thread, one BLAS thread, GCC 14 Release native, default B-splines. The two
versions used the same loaded model and extension (CPU changes at
`9425e82e`, including #1337 and #1341). Only the swap stages and walker
changed, from `c3e33e2f` to `b2aa9ace`. Both versions used the compact engine
for the whole structure. Turning off `TM_ZERO_PROJECTION` on the entire model
would also slow down the initial and final evaluations.

Each time covers a new driver and a run of 24 attempts, from the neighbour list,
layer construction and initial cache through the final full energy. The model was
already loaded. Eight pairs in alternating order after one warm-up pair. The
times are medians, the speedup is the median of the eight paired ratios, and the
rates are 24 divided by the median time. Each candidate finished first in all eight
pairs. These rates count attempts, including rejections.

| Precision | Sites | Old (s) | New (s) | Attempts/s, old → new | Speedup | Accepted of 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp64 | 500 | 2.258 | 0.717 | 10.6 → 33.5 | 3.05× | 145 |
| fp64 | 2,048 | 4.036 | 1.651 | 5.9 → 14.5 | 2.43× | 151 |
| fp32 | 500 | 1.196 | 0.414 | 20.1 → 57.9 | 2.95× | 145 |
| fp32 | 2,048 | 2.133 | 0.949 | 11.3 → 25.3 | 2.20× | 151 |

The atom indices and energy changes of all 768 proposals matched exactly. So did
the acceptance counts, final positions and returned energies for all 32 pairs.
Times varied on the shared machine. These results concern this checkpoint on one
CPU thread. A model with live angular channels cannot expect this reduction.

## Memory and individual changes

In each walker, `msg1` shrank from 2,048 to 128 numbers per atom. This saves
15,360 bytes per atom in fp64 and 7,680 in fp32, before scratch space. The table
sums `v.nbytes` over `StoredSums.values.values()`, first just after construction
and then after the sequence below. It excludes the graph, site energies, indices,
models and engine workspaces. Peak process RSS reached 886 MiB with both
implementations in the same process during the walker comparison. It cannot
separate their peaks.

| Precision | Sites | Initial MiB, old → new | With scratch MiB, old → new | Change alone, ms, old → new |
| --- | ---: | ---: | ---: | ---: |
| fp64 | 500 | 18.07 → 10.75 | 20.57 → 13.24 | 84.68 → 17.76 |
| fp64 | 2,048 | 74.02 → 44.02 | 76.80 → 46.80 | 98.87 → 21.36 |
| fp32 | 500 | 9.04 → 5.37 | 10.28 → 6.62 | 35.75 → 11.01 |
| fp32 | 2,048 | 37.01 → 22.01 | 38.40 → 23.40 | 46.71 → 11.07 |

For this separate test, set `TM_ZERO_PROJECTION=0` and then `1` before loading
the two models. The parent model does no full evaluations in the timed region.
Build a walker from each, make four warm-up proposals, then eight alternating
pairs of ten proposals, accepting every other one starting with the first.
Time only `change(i, j)` and report the median of the eight block medians.
Draw ten Cu and then ten Ni atom indices with replacement from the generator
below for each block (four of each for warm-up). All 320 changes and final site
energies agreed exactly. In both paths the sum of stored energies differed from
a fresh full evaluation by at most 5.46e-12 eV in fp64 and 7.58e-6 eV in fp32.

## Inputs and run

Export the double-precision CPU model with `export_model`. Checkpoint SHA-256
`01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`.
For each version, size and precision the driver loop was equivalent to the
following. Recreate the same input for each version, and alternate which
goes first at each seed.

```python
import time
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.md import SwapMonteCarlo

def time_walker(program, r, precision):
    at = bulk("Cu", "fcc", a=3.60, cubic=True).repeat((r, r, r))  # r = 5 or 8
    rng = np.random.default_rng(16)
    at.numbers[rng.permutation(len(at))[:len(at) // 2]] = 28
    at.rattle(0.03, seed=3)
    model = load(program, device="cpu", precision=precision, num_threads=1)
    for seed in [100, *range(200, 208)]:
        start = time.perf_counter()
        out = SwapMonteCarlo(model, seed=seed).run(
            at, temperature=900, swaps_per_cycle=2 if seed == 100 else 24, local="sums")
        yield seed, time.perf_counter() - start, out
```

The timing harness logged every pair of indices and its change in a wrapper
around `StoredSums.change` in both versions. It checked the count against
the requested attempts so that a fallback to full evaluations could not pass
as a timing of stored sums.
