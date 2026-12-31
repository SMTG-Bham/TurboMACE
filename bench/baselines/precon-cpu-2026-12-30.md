# CPU cost of the Exp preconditioner

The change in [#1250](https://github.com/SMTG-Bham/TurboMACE/issues/1250)
keeps the existing solver choice, CG stopping tests and tolerance. Completed
scale probes no longer run on every step. The CPU applies the graph Laplacian
in edge order in one native loop. The repeated conjugate-gradient (CG) solves
reuse the reduction plans, stabilised diagonal and its inverse. Changing
`c_stab` invalidates the inverse, including the sparse LU factors.

## Complete relaxations

Median wall time for `Relaxation(...).run(...)`, from the same starting
coordinates each time. Atom-steps/s counts atoms times `RelaxResult.steps`,
including line-search steps. All pairs converged with the same step count
and identical bytes for energy, forces, positions and cell.

| System | Solver | Steps | Before (ms) | After (ms) | Atom-steps/s before → after |
|---|---|---:|---:|---:|---:|
| Ar vacancy, 255 atoms | auto (LU) | 5 | 63.46 | 60.05 | 20,092 → 21,231 |
| Ar vacancy, 255 atoms | CG | 5 | 100.90 | 73.00 | 12,636 → 17,466 |
| Ar long cell, 256 atoms | CG | 5 | 239.05 | 136.46 | 5,355 → 9,380 |
| Ar vacancy, 31 atoms, variable cell | CG | 6 | 65.48 | 54.77 | 2,841 → 3,396 |
| Ar vacancy, 31 atoms, PreconFIRE | CG | 41 | 324.32 | 242.34 | 3,919 → 5,245 |
| Cu vacancy, 31 atoms, MP-0b2 small | auto (LU) | 7 | 116.31 | 109.99 | 1,866 → 1,973 |
| Cu vacancy, 31 atoms, MP-0b2 small | CG | 7 | 145.85 | 126.77 | 1,488 → 1,712 |

The CG improvements held in 10 to 12 of 12 pairs per case. The small
automatic-solver differences are within the host's variation. For example,
the middle half of the automatic Cu times spans 111–128 ms before and
106–121 ms after. Process peak RSS for both versions together reached
280 MiB on Ar and 522 MiB with the trained model loaded.

## Repeated solves

These times exclude the model. The same geometry, graph, right-hand
side and scale are used throughout. All nonzero solutions, Laplacian
products and applications of the metric matched byte for byte.

| Systems | Atoms | Directed edges | One Laplacian (ms) | CG solve (ms) | Begin and solve (ms) |
|---|---:|---:|---:|---:|---:|
| Ar vacancy | 2,047 | 94,856 | 1.890 → 0.320 | 126.36 → 32.72 | 127.37 → 32.44 |
| Ar long cell | 1,024 | 45,156 | 0.937 → 0.193 | 185.70 → 55.34 | 211.84 → 63.88 |
| Both, with a smaller vacancy | 2,395 | 108,364 | 2.201 → 0.334 | 448.03 → 109.85 | 406.18 → 103.34 |

Each column has its own timings. A mixed 755-atom LU control after
factorisation took 1.897 → 0.640 ms to begin and solve. Building the
metric and applying it once cost 20.54 → 21.62, 10.29 → 9.37 and
25.63 → 26.19 ms respectively for the three CG rows. The gain comes
from reusing a graph over many products.

The old CPU expression materialised a negated scalar per edge, gathered
three components per edge and wrote three more for their product. The
new native loop allocates just the result. Those seven doubles per edge
amount to 5.79 MiB of temporaries on the mixed CG example, calculated
from tensor sizes. CG keeps two additional doubles per atom. The joint
process peak was 307 MiB. The tensor path still gathers three components
per edge, usually scaling them in place.

## Reproduction

- AMD EPYC 9V74, shared Linux host, GCC 14 Release, PyTorch 2.8 CPU,
  float64, one pinned logical CPU. Set OpenMP, MKL, OpenBLAS and
  PyTorch thread counts to one. Compare `c6b74d93` and `0c662ad2`.
  Load the old `python/turbomace/relax/precon.py` as a separate module
  under `turbomace.relax` alongside the new build. Warm each version
  once, time six rounds of A B B A with `perf_counter_ns`, and take
  medians over the 12 samples per version.
- Use the fixtures in `tests/relax/test_relax_precon.py`. For Ar use
  `LJModel()`, `vacancy((4,4,4))`, `long_cell(64)`, `strained_vacancy()`
  with `ExpCell()`, and `vacancy()` with `PreconFIRE`. Set `fmax=1e-3`.
  For Cu repeat cubic fcc Cu (3.62 Å) twice on all axes, delete atom 0,
  rattle by 0.03 Å with seed 1 and use `mp0b2-small.tmace` in fp64
  with `fmax=0.01`. Use a new `PreconLBFGS(precon=Exp(solver=...))`
  and `NoCell()` unless specified, a 400-step limit, fresh input copies
  and a warm model.
- For the isolated timings call `ctx_of` on a list containing
  `vacancy((8,8,8))`, `long_cell(256)`, or both `vacancy((7,7,7))`
  and `long_cell(256)`. For LU use `vacancy((5,5,5))` and `long_cell(64)`.
  Use `Exp(mu=1.0, solver=...)`, a standard-normal right-hand side from a
  PyTorch generator seeded with 7, and all systems active. Create the
  state, begin and solve before timing. Average five applications per
  Laplacian sample, three calls per LU sample, one call per CG sample.

The accelerator allocation still needs to check device peak memory,
the two automatic cutoffs and mixed refills on the target hardware.
