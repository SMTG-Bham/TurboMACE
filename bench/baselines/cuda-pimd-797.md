# CUDA PIMD centroid candidates, #797

Keep the independent bead lists as the default. A second, reusable shell around the
centroids speeds up narrow-skin water trajectories. Tuning the independent skin
recovers nearly all that gain. The optional Triton experiment lives in `bench/` only.

## Method

A centroid search at the model cutoff plus the Verlet skin and twice the largest
bead displacement covers every bead pair by the triangle inequality. In the
**compact** trial each warp screens 32 of those candidates at the bead's own position
in fp64, using the integer cell image. The threshold includes the full Verlet skin
and a small outward guard. A prefix sum of mask populations assigns each surviving
edge a stable output slot. The mask, count and prefix buffers can be reused. The
output belongs to that graph alone. If the conservative int32 bound or the 64 MiB
scratch limit fails, that part uses an independent search.

The **buffered** trial adds up to 0.75 Å of allowed movement per atom to this
outer search. At each ordinary graph rebuild it checks every wrapped bead's
distance from its original centroid. Any bead outside the budget forces a new
search. The screen always uses current bead coordinates. There is no extrapolation
of forces. Variable cells, wide rings, coincident centroids and counts-only
regeneration retain their existing fallback.

## Setup

Baskerville B200, CUDA 13.3, Triton 3.9.0, shared nodes. The CUDA engine was
built at `b6dea549` (SHA-256 `9adb581046e0dffebe9bd41db8c29343c056cc367268091aa567d8d9f36a06cd`).
The OMAT-0 export had SHA-256 `3a099c99b58620e533abd237e7bac46faba9dcdc68103fde34478ea832582776`.
Each run uses only the elements present. Use `python -m bench.pimd_compact omat0.tmace`
with `--material water` (27 H₂O molecules) or `--material oxide` (3×3×3 SrTiO₃),
`--precision fp32` or `fp64`, and the options below.

| Job | Revision | Method | Beads | Skins (Å) | Warmup / steps | Scope |
| --- | --- | --- | --- | --- | --- | --- |
| 1020336 | a578c8de | compact | 8,16,32,64 | 0.25,0.5,1 | 200 / 100 | both, fp32 |
| 1020348 | 4725a682 | compact | 8,16,32,64 | 0.25,0.5,1 | 200 / 100 | both, fp64 |
| 1020363 | dc881372 | buffered | 8,16,32,64 | 0.25,0.5,1 | 200 / 100 | both, both precisions |
| 1020374 | dc881372 | buffered | 8,16,32,64 | 0.5,1,1.5,2 | 1000 / 400 | water, fp32 |
| 1020399 | f969d053 | buffered | 32,64 | 1,1.5 | 4000 / 1000 | both, fp32 |
| 1020427 | f969d053 | buffered | 64 | 1 | 4000 / 1000 | both, fp32, repeat |

Prepare the bead coordinates from a classical start with seed 8 using independent
lists. Start the measured runs with those same coordinates, fresh momenta and
matched seeds 90–95. Use PILE at 300 K, τ = 100 fs, 0.25 fs steps and logging
every ten steps. All six path orders contribute to the median. Each run includes
setup, rebuilds, integration and final synchronisation. The separate scalar-read
diagnostic counts PyTorch `aten::_local_scalar_dense` events during a warm rebuild.
This excludes other transfers, e.g. neighbour-search status buffers.

[Per-case CSV](cuda-pimd-797.csv) includes times, throughput, peak PyTorch bytes,
initial edge counts, errors and rebuild diagnostics. The paired saving is the
median of 100 × (1 − candidate time / independent time) over the six seeds.
Each case compares three methods, with separate controls for the two experiments.

## Wall time

Across the 48 initial compact cases, median paired savings against independent
lists were 0.18% in fp32 and 0.14% in fp64. The buffered trial saved a median
6.99%, 3.41% and 1.37% on water at 0.25, 0.5 and 1 Å respectively. Oxide
savings at the same skins were 0.25%, 0.04% and 0.07%.

The 400-step water runs saved a median 4.65% with buffering at 0.5 Å. The
fastest measured skins for both approaches were wider. Best median ms/step
over the four skins in job 1020374 follow.

| Beads | Independent | Replicated | Buffered compact | Saving vs independent |
| --- | ---: | ---: | ---: | ---: |
| 8 | 1.245 | 1.268 | 1.243 | 0.17% |
| 16 | 1.742 | 1.800 | 1.728 | 0.80% |
| 32 | 2.481 | 2.633 | 2.477 | 0.19% |
| 64 | 3.629 | 3.754 | 3.619 | 0.29% |

The longer check used rings after 1 ps of thermal preparation and 1,000 measured steps,
with a 1 Å skin. Times are median ms/step. These short simulations probe typical bead
spread and do not establish statistical equilibration.

| Material | Beads | Job | Independent | Replicated | Buffered | Paired saving | Wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Water | 32 | 1020399 | 2.424 | 2.560 | 2.393 | 1.15% | 6/6 |
| Water | 64 | 1020399 | 4.201 | 4.755 | 4.766 | -6.45% | 2/6 |
| SrTiO₃ | 32 | 1020399 | 2.617 | 2.873 | 2.617 | 0.32% | 4/6 |
| SrTiO₃ | 64 | 1020399 | 4.630 | 5.196 | 4.689 | -0.63% | 2/6 |
| Water | 64 | 1020427 | 3.546 | 3.652 | 3.495 | 1.43% | 6/6 |
| SrTiO₃ | 64 | 1020427 | 4.424 | 4.486 | 4.406 | 0.07% | 4/6 |

On the first node, the independent 64-bead water runs ranged from 3.66 to 5.43 ms/step.
The repeat on a different node reversed the apparent loss. The original results, including
the unusually large gain for oxide at 1.5 Å, remain in the CSV. These fluctuations are
large relative to the gains after tuning.

## Rebuild cost and memory

At 64 beads and 1 Å, water had 1,123,200 replicated candidates after the
200-step preparation. Screening retained 742,618, exactly the independent count.
For oxide it retained 983,892 of 1,153,024. In job 1020336, 32 warm water
rebuilds averaged 1.408 ms independent, 1.091 ms replicated and 1.142 ms compact.
In job 1020363, the same case took 1.415 ms independent and 0.596 ms on a
buffer hit. These fixed-coordinate timings exclude misses. At this skin the
1,000-step thermal runs made 73 rebuilds on water and just four on oxide, so
rebuild savings translate into a much smaller step-time change. Scalar
readbacks per warm rebuild were one independent, two replicated, three compact
and three buffered. In particular the final count must reach the host to size
the compact output.

Separate processes, job 1020409 at `f969d053`, fp32, 1 Å skin, 1,000 steps
from the classical start, seed 8. Each entry gives the maximum per-PID memory
sample from `nvidia-smi` polled every 20 ms and the PyTorch allocator peak,
both in MiB. Samples can miss brief allocations. These runs include model load
and exclude profiler overhead.

| Material | Beads | Independent | Replicated | Compact | Buffered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Water | 32 | 1638 / 40 | 1712 / 46 | 1638 / 42 | 1640 / 42 |
| Water | 64 | 1900 / 48 | 1994 / 61 | 1900 / 51 | 1906 / 52 |
| SrTiO₃ | 32 | 1918 / 43 | 1918 / 44 | 1918 / 45 | 1918 / 45 |
| SrTiO₃ | 64 | 2284 / 53 | 2284 / 56 | 2284 / 57 | 2284 / 57 |

Both compact paths remove most of the water memory penalty of replication.
The scratch buffers still add PyTorch allocations relative to independent lists.

## Correctness

Job 1020398 at `f969d053` passed all 14 checks in
`tests/pimd/test_compact_candidates.py` and `tests/pimd/test_pimd_neighbors.py`.
They check endpoint and image multiplicities, skew cells, mixed walkers,
unsplit and split parts, engine workspace release, retry, empty tiles, scratch
limits, counts-only fallback, skin crossings, coincident centroids, cache
refresh, energy, forces, strain and checkpoint restart. The driver and engine
remained unchanged. All 122 candidate snapshots matched the independent edge
count. The CSV's maximum component differences compare to the independent
model on the same initial ring. Its final-coordinate and final energy-per-atom
differences are taken over all six paired runs.

| Precision | Cases | Bead energy (eV) | Force (eV/Å) | Strain derivative (eV) | Final bead (Å) | Final energy (eV/atom) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp32 | 74 | 1.144e-5 | 2.242e-6 | 1.667e-5 | 3.774e-7 | 2.118e-8 |
| fp64 | 48 | 4.547e-13 | 8.882e-15 | 4.974e-14 | 1.315e-13 | 4.211e-15 |
