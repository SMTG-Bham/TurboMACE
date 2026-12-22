# Swap Monte Carlo with local energy changes (15 December 2026, #774)

`python -m bench.swap_local ~/models/omat-0-medium.tmace` on Baskerville `ncr-gpu06`: one NVIDIA B200
(`--device cuda:0 --precision fp64 fp32 --repeats 8 11 14 17 22 --prefetch 1 auto --attempts 96`) and 12 threads of
a Xeon Platinum 8568Y+ (`--device cpu --repeats 6 8 11 14 17 --attempts 24 --rounds 4`). MACE-OMAT-0 medium, fp64
unless stated, default splines. The CuNi cells of #774: cubic fcc Cu at 3.60 Å repeated r times per axis, half the
sites Ni, rattled 0.03 Å, one walker at 1000 K, no dynamics. Raw rows:
[`swap-local-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/swap-local-2026-12-15.json).

Each run is a complete `SwapMonteCarlo.run` (initial energy, cache, proposals, accepted moves, final energy). The
marginal cost per attempt and the fixed part come from runs of the full and a quarter of the attempts. "Patch" is the
median fraction of the cell in a proposal's patch, sampled apart. "Same decisions" means every final position and
acceptance count equalled the full path with the same seed; the final energies were identical too, as both are full
evaluations of the same structures.

## B200

| precision | atoms | prefetch | full ms/attempt | local ms/attempt | marginal full / local (ms) | speed-up | fixed full / local (ms) | patch | acceptance | same decisions | peak MiB full / local |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| fp64 | 2,048 | 1 | 1.61 | 1.69 | 1.59 / 1.59 | 1.00× | 2 / 9 | 100% | 0.85 | yes | 3 / 5 |
| fp64 | 2,048 | auto | 1.70 | 1.78 | 1.60 / 1.61 | 1.00× | 9 / 17 | 100% | 0.85 | yes | 13 / 13 |
| fp64 | 5,324 | 1 | 2.74 | 2.98 | 2.71 / 2.72 | 1.00× | 3 / 25 | 100% | 0.85 | yes | 9 / 13 |
| fp64 | 5,324 | auto | 2.91 | 3.10 | 2.72 / 2.68 | 1.02× | 18 / 41 | 100% | 0.85 | yes | 35 / 35 |
| fp64 | 10,976 | 1 | 5.87 | 6.28 | 5.81 / 5.83 | 1.00× | 6 / 43 | 47% | 0.83 | yes | 18 / 28 |
| fp64 | 10,976 | auto | 6.11 | 6.56 | 5.80 / 5.84 | 0.99× | 29 / 69 | 47% | 0.83 | yes | 72 / 72 |
| fp64 | 19,652 | 1 | 8.71 | 8.29 | 8.62 / 7.44 | 1.16× | 9 / 81 | 30% | 0.85 | yes | 33 / 50 |
| fp64 | 19,652 | auto | 9.05 | 8.70 | 8.63 / 7.47 | 1.16× | 40 / 118 | 30% | 0.85 | yes | 127 / 51 |
| fp64 | 42,592 | 1 | 16.28 | 9.65 | 16.11 / 7.69 | 2.09× | 16 / 188 | 15% | 0.84 | yes | 71 / 107 |
| fp64 | 42,592 | auto | 17.20 | 10.15 | 16.11 / 7.70 | 2.09× | 104 / 236 | 15% | 0.84 | yes | 137 / 107 |
| fp32 | 2,048 | 1 | 1.29 | 1.36 | 1.28 / 1.27 | 1.00× | 1 / 9 | 100% | 0.85 | yes | 3 / 5 |
| fp32 | 2,048 | auto | 1.37 | 1.45 | 1.28 / 1.28 | 1.00× | 9 / 16 | 100% | 0.85 | yes | 13 / 13 |
| fp32 | 5,324 | 1 | 2.40 | 2.57 | 2.38 / 2.38 | 1.00× | 2 / 18 | 100% | 0.85 | yes | 9 / 13 |
| fp32 | 5,324 | auto | 2.55 | 2.71 | 2.38 / 2.39 | 1.00× | 16 / 31 | 100% | 0.85 | yes | 35 / 35 |
| fp32 | 10,976 | 1 | 5.16 | 5.57 | 5.11 / 5.12 | 1.00× | 5 / 43 | 47% | 0.83 | yes | 18 / 28 |
| fp32 | 10,976 | auto | 5.38 | 5.80 | 5.12 / 5.11 | 1.00× | 25 / 66 | 47% | 0.83 | yes | 72 / 72 |
| fp32 | 19,652 | 1 | 7.52 | 7.92 | 7.44 / 7.12 | 1.04× | 8 / 77 | 30% | 0.85 | yes | 33 / 50 |
| fp32 | 19,652 | auto | 7.94 | 8.41 | 7.60 / 7.20 | 1.06× | 33 / 116 | 30% | 0.85 | yes | 127 / 51 |
| fp32 | 42,592 | 1 | 13.65 | 9.28 | 13.50 / 7.34 | 1.84× | 14 / 187 | 15% | 0.84 | yes | 71 / 107 |
| fp32 | 42,592 | auto | 14.43 | 9.90 | 13.51 / 7.64 | 1.77× | 88 / 217 | 15% | 0.84 | yes | 206 / 109 |

Dilute (10% Ni) and 300 K at 19,652 atoms, fp64, prefetch 1:

| precision | atoms | prefetch | full ms/attempt | local ms/attempt | marginal full / local (ms) | speed-up | fixed full / local (ms) | patch | acceptance | same decisions | peak MiB full / local |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| fp64 | 19,652 | 1 | 8.72 | 8.29 | 8.63 / 7.47 | 1.16× | 9 / 79 | 30% | 0.87 | yes | 32 / 49 |
| fp64 | 19,652 | 1 | 8.71 | 8.31 | 8.61 / 7.46 | 1.15× | 9 / 82 | 30% | 0.72 | yes | 32 / 49 |

## CPU, 12 threads

| precision | atoms | prefetch | full ms/attempt | local ms/attempt | marginal full / local (ms) | speed-up | fixed full / local (ms) | patch | acceptance | same decisions |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| fp64 | 864 | 1 | 14.46 | 14.60 | 13.88 / 13.90 | 1.00× | 14 / 17 | 100% | 0.82 | yes |
| fp64 | 2,048 | 1 | 32.80 | 33.07 | 31.48 / 31.52 | 1.00× | 32 / 37 | 100% | 0.81 | yes |
| fp64 | 5,324 | 1 | 85.53 | 90.86 | 82.11 / 82.37 | 1.00× | 82 / 204 | 100% | 0.82 | yes |
| fp64 | 10,976 | 1 | 186.22 | 85.23 | 178.70 / 58.42 | 3.06× | 181 / 643 | 47% | 0.81 | yes |
| fp64 | 19,652 | 1 | 337.94 | 107.09 | 324.58 / 60.38 | 5.38× | 321 / 1121 | 30% | 0.84 | yes |

## Accuracy in fp32

The largest error over 32 random unlike-pair swaps against fp64 full evaluations. Local and full fp32 agree with
fp64 equally well.

| atoms | median abs ΔE (eV) | fp32 full | fp32 local |
|---:|---:|---:|---:|
| 19,652 | 0.029 | 3.2e-05 | 3.1e-05 |
| 42,592 | 0.034 | 3.5e-05 | 3.4e-05 |

## Findings

- **Decisions:** the same as full evaluations in every run, at every size, in fp64 and fp32, with and without
  prefetch. The patch changes equal full-evaluation differences to about 1e-11 eV in fp64.
- **The patch is about 6,000 atoms** whatever the cell, because it is the four-hop graph neighbourhood of two sites
  (6 Å cutoff). It costs about 7.5 ms per attempt on the B200, about 4 ms of it host work building the patch, and
  about 60 ms on 12 CPU threads.
- **CPU:** 5.4× faster per attempt at 19,652 atoms and 3.1× at 10,976. Below that, a walker's patch would be most
  of its cell and it keeps the full path (1.00×).
- **B200:** a full evaluation costs about 0.4 µs per atom, so the patch pays only from about 20,000 atoms: 1.15× at
  19,652 and 2.1× at 42,592 (1.8× in fp32). On CUDA a walker keeps the full path when the patch of two distant sites is
  more than a third of its cell; on the CPU, more than 60%.
- **Fixed cost:** about one more full evaluation and the host build of the cache's arrays (0.1 s on the B200 and
  0.8 s on the CPU at 19,652 atoms), paid again after every MD block. The cache is about 50 MiB at 20,000 atoms.
  The B200 runs also computed the site energies of walkers that keep the full path; that is now skipped, so the
  fixed part of those rows (below 19,652 atoms) is smaller than shown.
- **Long runs** (the JSON's `longrun` rows; `SwapMonteCarlo(model, seed=11).run(..., local=False|True)`, 3,000 swaps): identical final structures, counts and
  energies at 19,652 and 42,592 atoms in fp64 and fp32 (23 s against 48 s at 42,592 in fp64). With two walkers,
  `prefetch="auto"` and MD blocks the counts and energies match and positions agree to 4e-15 Å, the same as two
  runs of the full path on CUDA, whose MD is not bitwise reproducible.
- **Composition and temperature** don't move it: dilute Ni and 300 K give the same 1.15× at 19,652 atoms.
