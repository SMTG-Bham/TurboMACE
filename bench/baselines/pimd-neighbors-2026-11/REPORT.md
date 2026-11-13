# Shared centroid neighbour searches for PIMD (#138)

The shared search is implemented and validated as **opt-in** (`TM_PIMD_CENTROID=1`). It shortens most
measured rebuilds, but these full-run measurements do **not** establish a net speedup. Per-bead searches
remain the default; in particular, the measured CPU 8-bead run is 7% slower with shared candidates.

## Implementation and validation

Source: `6eea650`, following the CUDA microbatch fix `23d2f40`, based on merged main `6d4253c`.
The native engine binaries are unchanged. A centroid search uses `r_max + skin + 2*s`, where `s` is the
maximum bead distance from its centroid, then replicates candidates into whole-system microbatches.
The triangle inequality guarantees coverage of every bead's ordinary Verlet radius. The existing per-bead
displacement bound covers centroid motion and increasing spread. Extra candidates are retained; the model
masks those outside its cutoff.

The per-bead path is kept for comparison and as a fallback for one bead, `s > (r_max + skin)/4`, at least
2^20 bead atoms, regenerated graphs and coincident centroids. The latter need not imply coincident beads.
No force, accuracy or skin thresholds changed. An initial design filtered replicated candidates back to
the original skin radius with Torch operations; its conversion/gather cost was slower, so it was removed.

- **129 CPU checks pass:** 128 in the non-CUDA/non-slow PIMD suite and the optional pymbar reference check
  run separately in the reference environment.
- **15 CUDA PIMD checks pass**, including PLUMED, restart, captured half steps, speculative chunks and
  receiver tiling. The shared strategy is enabled for these runs.
- New checks cover fp64/fp32 mixed periodic/isolated walkers, partial microbatches, workspace release,
  growing bead spread, exact physical edge-set coverage, CUDA allocation retries and fallback behavior.
- The added CUDA microbatch coverage exposed a pre-existing `None` per-edge system array in the compact
  graph path. Recovering system ids from senders fixes explicit periodic shifts; the regression fails before
  the fix and passes afterward on both tiled and untiled calls.

On the trained MACE-OFF23 small phase probes below, CPU energies and forces are bit-identical between
strategies; maximum stress difference is 1.34e-16 eV/Å³. CUDA fp32 maxima are 6.01e-8 eV/atom in energy,
1.62e-4 eV/Å in force and 4.57e-8 eV/Å³ in stress, within the existing precision limits. Changing the graph
can change floating-point summation order; cross-strategy bit identity is not claimed on CUDA.

## Setup and full runs

13 November 2026, Intel Core i7-14700KF and RTX 4080 SUPER. One host/BLAS thread pinned to CPU 8.
CPU: GCC 15.3, MKL, AVX2, Torch 2.8.0+cpu. CUDA: toolkit 13.3, sm_89, Torch 2.9.1+cu130.
Both strategies load the same MACE-OFF23 small `.tmace` in fp32 with the default spline radial mode.
The model hash and complete scalar reports are in [evidence.json](evidence.json).

`bench.pimd` uses liquid-density water, 300 K, 0.25 fs, PILE, skin 0.5 Å and a classical initial ring.
CPU: 10 warmup steps, best of three 80-step runs. CUDA: 20 warmup steps, best of three 200-step runs.
Each backend runs the per-bead process before the centroid process; this is not an interleaved controlled
gate. The workstation was shared. Small differences should not be interpreted as established improvements.
Separate `return_stats=True` runs supply counters and stage profiles; their extra synchronizations are
excluded from wall timing. Both strategies produce the same rebuild counts in every measured case.

| Device | Waters | Beads | Per-bead ms/step | Shared ms/step | Change | Rebuilds / steps, both | Approx. steps between rebuilds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 16 | 8 | 26.191 | 28.014 | +7.0% | 12 / 80 | 7.27 |
| CPU | 16 | 32 | 108.875 | 108.684 | -0.2% | 19 / 80 | 4.44 |
| CUDA | 16 | 8 | 0.979 | 1.011 | +3.3% | 31 / 200 | 6.67 |
| CUDA | 16 | 32 | 2.118 | 2.139 | +1.0% | 47 / 200 | 4.35 |
| CUDA | 64 | 8 | 1.988 | 2.012 | +1.2% | 32 / 200 | 6.45 |
| CUDA | 64 | 32 | 6.073 | 6.069 | -0.1% | 51 / 200 | 4.00 |

The last column is `steps / (rebuilds - 1)`, excluding the initial build; the partial final interval is included
in the step count. It is a run-average estimate, not a distribution of individual intervals.

| Device / waters / beads | Per-bead bead-atom steps/s | Shared bead-atom steps/s |
| --- | ---: | ---: |
| CPU / 16 / 8 | 14,662 | 13,707 |
| CPU / 16 / 32 | 14,108 | 14,133 |
| CUDA / 16 / 8 | 392,384 | 379,946 |
| CUDA / 16 / 32 | 725,176 | 718,019 |
| CUDA / 64 / 8 | 772,556 | 763,291 |
| CUDA / 64 / 32 | 1,011,666 | 1,012,439 |

## Rebuild and force probes

These separate probes use the same `bench.pimd.water_box` fixtures, with independent Gaussian bead
displacements of standard deviation 0.08 Å from a Torch generator seeded with 3. They are fixed-coordinate
probes, not frames from the timed trajectories. Rebuild time is the median of seven adapter rebuilds;
force time is the median of seven warm calls including strain. Device synchronization surrounds each
GPU sample. Shared candidates were used in every centroid probe.

| Device / waters / beads | Per-bead rebuild ms | Shared rebuild ms | Per-bead force ms | Shared force ms |
| --- | ---: | ---: | ---: | ---: |
| CPU / 16 / 8 | 0.898 | 0.337 | 24.358 | 25.062 |
| CPU / 16 / 32 | 2.704 | 0.475 | 101.876 | 104.345 |
| CUDA / 16 / 8 | 0.650 | 0.691 | 0.482 | 0.510 |
| CUDA / 16 / 32 | 0.820 | 0.655 | 1.373 | 1.551 |
| CUDA / 64 / 8 | 0.813 | 0.620 | 1.393 | 1.460 |
| CUDA / 64 / 32 | 1.529 | 0.617 | 4.536 | 4.783 |

Rebuilds improve by up to 82%, but extra edges increase force work. This explains why rebuild savings
alone do not justify enabling the option by default. The benchmark's `neighbours` profile stage measures
skin checks; actual rebuild work occurs inside the force adapter, so it must not be read as rebuild time.

## Memory and reproduction

| Device / waters / beads | Per-bead peak process RSS MiB | Shared peak process RSS MiB | Per-bead retained CUDA engine MiB | Shared retained CUDA engine MiB |
| --- | ---: | ---: | ---: | ---: |
| CPU / 16 / 8 | 346.9 | 347.3 | — | — |
| CPU / 16 / 32 | 394.5 | 403.8 | — | — |
| CUDA / 16 / 8 | 1618.9 | 1634.3 | 15.1 | 18.9 |
| CUDA / 16 / 32 | 1620.2 | 1635.4 | 59.5 | 75.7 |
| CUDA / 64 / 8 | 1620.6 | 1641.0 | 59.8 | 76.0 |
| CUDA / 64 / 32 | 1654.3 | 1674.7 | 240.4 | 291.6 |

RSS is a process high-water mark and includes earlier cases and classical comparison runs; it is not a
per-case allocation delta. CUDA engine bytes are retained planned buffers, excluding spline tables and
the CUDA context. Torch allocator peaks and device-wide changes are recorded separately in the evidence;
they must not be added as if they were disjoint measurements of a single peak.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 8 \
  python -m bench.pimd --model MACE-OFF23_small.tmace --device cuda --precision fp32 \
  --molecules 16 64 --beads 8 32 --steps 200 --warmup 20 --repeat 3 \
  --neighbor-list bead --output bench/results/pimd-bead.json
```

Repeat with `--neighbor-list centroid` and a distinct output. CPU used `--device cpu --molecules 16
--steps 80 --warmup 10`. Raw logs, phase-probe scripts and reports are retained locally under ignored
`build/pimd-neighbors-138/`. Existing accuracy targets remain unchanged; no broad CPU/GPU timing-gate
pass or sampling-convergence claim is inferred from these short runs.
