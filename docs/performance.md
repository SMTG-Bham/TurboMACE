# Performance

This page gives typical speeds, the comparison with other codes, and how to choose settings for speed and memory.
Every figure names the machine, model, structure and archived run it comes from; a figure measured on one machine,
one model and one kind of structure is indicative for others.
Archived runs cited as `bench/baselines/<set>/` are in
[TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store) at that path.

## AMD GPUs (HIP)

The HIP engine runs on AMD GPUs and was qualified on an MI210 (`gfx90a`, ROCm 6.3.4, ARCHER2). It uses eager
execution, host-built graphs, strict hipBLAS and GPU kernels adapted from the CUDA implementation; JIT and graph
replay are disabled, receiver tiling and interaction-layer checkpointing are explicit and off by default
(`model.engine.checkpointing=True`, or `auto_checkpoint=-1` for memory-based selection), and the convolution sender
uses block barriers. Radeon (wave32) GPUs are not qualified.

- **What was qualified on the MI210:** the synthetic-model numerical suite; host-array, resident-tensor, prepared-graph
  and caller-stream inference; multi-GPU inference over independent structures (#246, one thread per device,
  structures split by atom count); first-order `torch_op.energy`; host D3/D4 dispersion after host-array readback
  (#215); receiver tiling with kept or replayed tile values (#214, #228, #230); host spline preparation on OpenMP
  threads (set `OMP_NUM_THREADS` within the allocated CPU count; with a dynamic LibSci BLAS the cold table builds of
  several engines are serialised); batched vibrations and phonons; automatic native-memory budgets for `compute`
  batches (20% of free memory reserved; `max_atoms` sets a lower target).
- **Reports:** the 3% gates, wall times, atom-steps/s, owned device peaks and host RSS of these changes are in their
  reports under `bench/baselines/`: [controlled baseline](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-mi210-controlled-2026-11/REPORT.md),
  [host workflows](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md),
  [host uploads](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-uploads-2026-11/REPORT.md),
  [autograd wrapper](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-autograd-2026-11/REPORT.md),
  [multi-GPU](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-multigpu-2026-11/REPORT.md),
  [table preparation](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-tables-2026-11/REPORT.md),
  [checkpointing](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md) and the
  [integrated qualification](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).
- **Speed figures:** the MI210 cannot be reached from the cluster used for the other figures on this page, so its
  speeds are left out until they are measured again on the present engine (#366).

| Precision / radial (MI210, synthetic 512-atom model, graph scope) | Median wall time (ms/call) | Atom-steps/s | Owned device peak (MiB) |
| --- | ---: | ---: | ---: |
| fp64 / spline | | | |
| fp64 / exact | | | |
| fp32 / spline | | | |
| fp32 / exact | | | |

## Typical speed

**Single-point evaluations** (energy, forces and stress, steady state):

| Hardware | Model | System | TurboMACE | Compared with |
| --- | --- | --- | --- | --- |
| A100 80 GB, fp32 | MACE-OMAT-0 medium | SrTiO3, 40,000 atoms | 548k atom-steps/s on a prepared graph, 508k with the GPU neighbour list | 2.0x Symmetrix-XL 0.2.0 (ASE, same GPU), 6.0x mace-torch + cuEquivariance 0.13 |
| A100 80 GB, fp32 | MACE-OMAT-0 medium | SrTiO3, 40,000 and 975,560 atoms in LAMMPS, 1 GPU | 507k and 518k atom-steps/s | 1.9x and 2.0x Symmetrix-XL 0.2.0 (same `lmp`), 5.1x and 4.5x mace-million (ML-IAP) |
| A100 80 GB, fp64 | MACE-OMAT-0 medium | SrTiO3, 40,000 atoms | 265k atom-steps/s with the GPU neighbour list (275k on a prepared graph) | 2.1x Symmetrix-XL 0.2.0 (ASE; its fp64 forces are 4e-5 eV/A from mace-torch fp64) |
| A100 80 GB, fp32 and fp64 | MACE-OMAT-0 medium | SrTiO3, 1080 atoms | 275k and 191k atom-steps/s with the GPU neighbour list (358k and 216k on a prepared graph) | 2.1x and 2.2x Symmetrix-XL 0.2.0 (ASE), 24x and 14x mace-torch + cuEquivariance 0.13 |
| One Xeon socket, 16 threads, fp64 and fp32 | MACE-OMAT-0 medium | SrTiO3, 40-10985 atoms | see "CPU engine" below | see "Other codes on the CPU" below |
| M1 Max, 10 threads, fp64 | MACE-MP-0 medium | 64-1000 atoms (ASE) | 7.3k-12.3k atom-steps/s (fp32: 11.6k-23.1k) | 39-60x mace-torch; 1.03-1.18x symmetrix 0.3.0 (fp32: 0.85-0.93x) |
| M1 Max GPU (Metal), fp32 | synthetic 128-channel model | diamond, 1728 atoms | 112k atom-steps/s (engine call, cached graph) | |
| M1 Max GPU (Metal), fp32 | MACE-MP-0 medium | 64-1728 atoms (ASE) | 21k-74k atom-steps/s | 1.9-2.2x Symmetrix-XL `d85c905` on Metal |
| A100 80 GB, fp64 and fp32 | MACE-MH-1, MACE-OFF23 small | Si 64-512 atoms, water 81-648 atoms | 25k-98k and 57k-368k atom-steps/s | 13-27x mace-torch on the same GPU |
| A100 80 GB, fp64 and fp32 | MACE-OMOL-0 extra-large | Si 64-512 atoms, water 81-648 atoms | 7.9k-18k atom-steps/s | 3-16x mace-torch on the same GPU |

"Atom-steps/s" is atoms times evaluations per second, counting every atom of a batch.

The A100 80 GB rows on SrTiO3 come from
[`bench/baselines/compete-sx020-a100-2026-12/`](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/compete-sx020-a100-2026-12/README.md)
(#369). Every code in a row ran in the same job on one A100-SXM4-80GB: TurboMACE main `5630f7a5`, Symmetrix-XL
0.2.0 built from its `v0.2.0` tag (the PyPI CUDA wheel fails in NVRTC there), mace-torch 0.3.17 with cuEquivariance
0.13, and mace-million `d07cbda`. Three rounds were run, and each figure is the median.

- **Scopes:** "prepared graph" is the engine call with the neighbour list built once. "GPU neighbour list" is
  `compute(atoms)` from host arrays, with the list built every call. Symmetrix-XL runs through its ASE calculator,
  in whichever of its `capacity` and `speed` profiles is faster at that size. mace-torch runs on a prebuilt batch.
  LAMMPS figures are the loop time of an NVE run on one rank, with TurboMACE's KOKKOS plugin and `pair_symmetrix`
  loaded into one executable. They come from the set's L1 rerun of 3 December (`L1-fix687/`, main `4e37a1b2` with
  the #687 fix; every code was rerun in that job).
- **Fidelity:** TurboMACE, Symmetrix-XL fp32 and mace-torch pass the fidelity gate against mace-torch fp64 (forces
  to 5e-3 eV/A in fp32 and 1e-6 in fp64). Symmetrix-XL's fp64 forces differ by 4.2-4.5e-5 eV/A, as 0.1.2's did, so
  its fp64 column is not a like-for-like fp64 comparison.
- **Ratios at other sizes:** TurboMACE (GPU neighbour list) against the faster Symmetrix-XL profile is 2.6x at 135
  atoms and 2.0-2.2x from 5,000 to 975,560 atoms in fp32.

The dated comparison with Symmetrix-XL 0.1.2 is `compete-2026-11/`.

The M1 Max rows come from
`bench/baselines/m1max-2026-11-17/` (two rounds on an otherwise idle machine, 17 November 2026; #354), where
the versions, threads and accuracy notes are.

**Trained checkpoints on the three backends** (#486; one structure per call, energy, forces and stress, a new
displacement every call so the neighbour list is rebuilt, minimum over rounds of the median of 10 calls). The CPU and
Metal columns are on an M1 Max (10 threads), and the CUDA columns are on one A100-SXM4-80GB with 8 host cores. The
mace-torch CUDA column takes the faster of plain mace-torch 0.3.16 and mace-torch 0.3.17 with cuEquivariance 0.13 at
each size. The A100 runs used TurboMACE `ls_dev` `dfcb174d`, because OMOL-0 in fp64 on CUDA needs `b907f171`, which is
not on `main` yet.

| model, system | atoms | mace-torch CPU fp64 | TurboMACE CPU fp64 / fp32 | TurboMACE Metal fp32 | mace-torch CUDA fp64 / fp32 | TurboMACE CUDA fp64 / fp32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MACE-MH-1 (`omat_pbe`), Si | 64 | 104 | 2,469 / 4,690 | 9,987 | 1,041 / 1,056 | 25,273 / 28,733 |
| MACE-MH-1 (`omat_pbe`), Si | 512 | 111 | 3,583 / 8,318 | 18,711 | 5,742 / 5,501 | 77,509 / 98,486 |
| MACE-OFF23 small, water | 81 | 751 | 16,734 / 21,610 | - | 2,675 / 2,976 | 56,580 / 62,776 |
| MACE-OFF23 small, water | 375 | 887 | 32,321 / 46,984 | - | 9,459 / 9,420 | 214,851 / 244,674 |
| MACE-OMOL-0 XL, Si | 64 | 47 | 295 / 763 | 2,646 | 626 / 618 | 8,553 / 10,124 |
| MACE-OMOL-0 XL, Si | 216 | - | 408 / 1,129 | 2,876 | 2,044 / 2,038 | 12,447 / 15,566 |
| MACE-OMOL-0 XL, water | 81 | 29 | 276 / 699 | 582 | 774 / 792 | 7,949 / 10,115 |
| MACE-OMOL-0 XL, water | 192 | - | 348 / 862 | 639 | 1,819 / 1,810 | 10,318 / 14,213 |

- **OMOL-0 water:** the CPU and Metal engines run the exact radial networks, because the tables exceed their default
  spline budgets. CUDA fits the H/O tables and uses splines ({doc}`guide/compute`).
- **OMOL-0 on CUDA flattens:** TurboMACE stays at 14-18k atom-steps/s from 512 atoms, while mace-torch with
  cuEquivariance keeps scaling. At 512-648 atoms the lead is 3-4x.
- **Sources** (in the data store): `bench/baselines/checkpoints-cpu-2026-11-29/`,
  `bench/baselines/checkpoints-metal-2026-11-29/` and `bench/baselines/checkpoints-cuda-a100-80gb-2026-11-30/`, which
  also has the other sizes and the plain and cuEquivariance mace-torch columns separately.

**Polar models** (MACE-POLAR-1-S, energy, forces and stress through the ASE calculators, `bench/polar.py`). k-space:
rattled NaCl; real space: a cluster of 64 water molecules. The electrostatics are float64 in both precisions, so they
weigh most on GPUs with slow float64; their cost grows with the square of the atom count, as in mace-torch
({doc}`guide/polar`). Milliseconds per call (median of 20 warm calls) and, in brackets, the speed-up over
mace-torch 0.3.17 (graph_longrange 0.4.4) in the same precision, timed in the same job: A100 80 GB PCIe (ASU Phoenix),
main 71bf968 with the receiver-bounds fix, 16 November 2026 (#367; `polar-cuda-fp32.json` and `polar-cuda-fp64.json`
in `bench/baselines/pimd-a100-80gb-2026-11-16/`).

| Hardware | Precision | NaCl 64 | NaCl 512 | NaCl 1728 | water 192 |
| --- | --- | --- | --- | --- | --- |
| A100 80 GB PCIe | fp32 | 3.56 (22x) | 6.24 (15x) | 11.8 (13x) | 4.70 (12x) |
| A100 80 GB PCIe | fp64 | 3.61 (20x) | 7.16 (14x) | 14.5 (12x) | 5.09 (12x) |

The three A100 80 GB rows come from the same-hardware competitor matrix (9 November 2026, TurboMACE main at #88, one A100-SXM4-80GB node type for every package, fidelity checked against mace-torch fp64 before timing where a reference exists). `bench/baselines/compete-2026-11/REPORT.md` has every table, the scope of each number (graph, end to end, ASE or LAMMPS), the competitors that could not be run, and what is not verified.

**First call.** Loading a model builds the spline tables and, on CUDA, compiles kernels specialised for the
model. For MACE-OMAT-0 medium this takes about 0.5 s on 16 CPU cores (SrTiO3, 40 atoms, one Ice Lake socket;
the "First call" table of "CPU engine" below) and about 1.5 s on CUDA (fp32, A100,
empty kernel cache; the NVRTC programs are compiled in parallel from the start of the first call, beside the
table build, `TM_NVRTC_THREADS`), once per process. Warm up before timing anything. On CUDA the compiled kernels
are cached on disk (`TM_KERNEL_CACHE`), which takes the compile off the first call of every later process (0.17 s
instead of 1.5 s at 40 atoms; 12 s before the programs were compiled in parallel). The multi-node kernels used
from 8192 atoms are compiled in the background from the second large call, in a helper process
(`TM_NVRTC_HELPER`, #507) that writes them to the kernel cache, so a process that makes several large calls no longer
waits for that compile when it exits (40,000 atoms, two calls, empty cache: exit 9.5 -> 0.57 s in fp32, 8.2 ->
0.60 s in fp64; the helper finishes about 7-8.5 s later and the next process compiles nothing). On CUDA the spline tables are built on the GPU by default (#507; `TM_TABLE_DEVICE=0` builds them on the host
instead, for A/B and as a fallback; the tables equal the host build's to rounding, not bit for bit): the warm first
call at 40 atoms takes 0.17 s in fp32 and 0.12 s in fp64 (0.67 and 0.71 s with the host build) and at 40,000 atoms
0.33 and 0.36 s (0.82 and 0.94 s), cold kernel cache 1.5 and 1.9 s at 40 atoms (1.8 and 2.1 s; then bound by the
longest NVRTC program); medians of 3 fresh processes, MACE-OMAT-0 medium, SrTiO3, A100-SXM4 node with 16 Ice Lake
cores, job 62886405. The table build no longer depends on the number of CPU cores. The host build runs on OpenMP
threads; with one core (for example a job that leaves `OMP_NUM_THREADS=1`) it takes about 6 s for MACE-OMAT-0 medium
with three elements (same table). The memory report is unchanged to 1% (`device_used` 780 MB with the device build, 786 MB with the host build, at 40 atoms).

**Host-array calls at 40-1080 atoms.** `compute(atoms)` and the ASE calculator add the neighbour list, host transfers and the Python layer to the engine call. MACE-OMAT-0 medium on an A100-80, fp32, per call (engine call alone in brackets): 135 atoms `compute` 1.50 ms and ASE 0.95 ms (0.68), 320 atoms 1.94 and 1.36 ms (1.07), 1080 atoms 3.66 and 3.07 ms (2.73); fp64 1080 atoms 5.75 and 5.21 ms (4.73). An ASE optimiser or MD step (a move, then `get_potential_energy()` and `get_forces()`) adds ASE's own change detection: 1.31 ms at 135 atoms. Under 1024 atoms the calculator's list reaches 1.0 A past the cutoff (`skin="auto"`), which costs 1-2% of such a call and saves most rebuilds of a run: ASE Langevin MD at 600 K takes 1.39 ms per step at 64 atoms (1.55 with `skin=0.5`), 1.76 at 135 (1.94) and 2.33 at 320 (2.48). Transfers are packed into one copy each way (`TM_PACKED_IO`), the GPU list of `compute()` is one block for up to 4096 atoms (`TM_NL_FUSE_SMALL`) and the ASE calculator keeps its skin list in the engine, so a step stages only positions and cell. An unchanged and a slightly moved structure cost the same in the ASE calculator (the list is reused); `skin=0` rebuilds the list every call (2.19 ms at 135 atoms). `compute()` builds the list on the GPU from 128 atoms per call; the atoms of a structure with a non-periodic axis (a molecule, a cluster, a slab) count half, so such structures alone switch at 256 atoms, because the host list is faster for them for longer: a 135-atom SrTiO3 cluster takes 1.26 ms and a 320-atom one 1.88 ms. Since #502 the engine call is 0.4-3.1% shorter at 64-1080 atoms (fewer launches: gradients set by their first writer, system tails folded, narrow readouts; `bench/baselines/cuda-small-n-2026-11-24/`). `turbomace.md` avoids the host layer altogether. The records are in `bench/baselines/cuda-md-skin-2026-11-16/` (fp32 cells, ASE MD) and `bench/baselines/cuda-host-calls-2026-11-16/` (fp64, structures without a periodic axis).

### CPU engine

One socket of an exclusive node per CPU type, MACE-OMAT-0 medium on SrTiO3, energy, forces and stress on a prebuilt
graph (no neighbour list, no Python front end), measured with the controlled procedure of #283
(`scripts/cluster/cpu_gate.slurm`). The tables are generated from the archived sets by `python -m bench.report`.

```{include} _generated/cpu.md
```

**Not measured:** AMD CPUs (Zen 2-5; `_isa.py` picks `v4` on Zen 4 and later and `v3` on Zen 2/3 without
timings), x86 CPUs without AVX-512, aarch64 servers (Graviton, Ampere; only the `base` build exists there) and
Apple Silicon CPUs with the procedure above. An M1 Max against symmetrix and mace-torch through the ASE calculators is
in `bench/baselines/m1max-2026-11-17/`. Apple Clang targets `apple-m1` by default on arm64 macOS, so
`TURBOMACE_NATIVE` does not change the machine code on an M1 (later Apple chips not measured).

### Other codes on the CPU

TurboMACE, Symmetrix-XL and mace-torch in one job on one exclusive Ice Lake node, each used as an installed package
through its public API (generated by `python -m bench.report` from the archived set):

```{include} _generated/cpu_codes.md
```

## Batched relaxation and MD

The single-thread CPU regression check for model composition exercised Nosé–Hoover chain
MD and gradient-descent relaxation with 1,000 and 100,000 atoms. Median wall times were
0.3–1.3% lower across the four cases on an i7-14700KF.
See the [timing report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/issue-45-cpu-2026-11-20/README.md),
[raw measurements](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/issue-45-cpu-2026-11-20/measurements.json) and
[benchmark script](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/issue-45-cpu-2026-11-20/measure.py).

`turbomace.relax` and `turbomace.md` (see {doc}`guide/relax` and {doc}`guide/md`) against the same work done
through torch-sim (driving TurboMACE or mace-torch) and ASE (one structure at a time), on the same
structures, model, precision and settings. Times are wall clock including neighbour lists. The tables and
plots below are generated from the archived results by `python -m bench.report`.

```{include} _generated/benchmarks.md
:relative-images:
```

## Many GPUs: one structure over domains

One structure split over GPUs with {doc}`guide/large-systems` (`MD(..., domains=...)`), measured on **Sulis**: three
A100-PCIE-40GB per node with no NVLink, nodes joined by InfiniBand at 100 Gb/s (NCCL `NET/IB`, GPU Direct RDMA off).
MACE-OMAT-0 medium in fp32 on SrTiO3, NVT Langevin, 2 fs, 0.5 Å skin; the rate runs from step 10 and includes
neighbour-list rebuilds. 40 GB GPUs over PCIe are slower than the A100-SXM4-80GB of the other sections (one GPU at
345k atoms: 753 ms per step here); compare scaling, not absolute rates. Raw records, the job list and the harness:
`tests/fixtures/benchmarks/sulis-dd-2026-11/records.jsonl`, `bench/domain/`, and in the
[TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store) `bench/baselines/sulis-dd-2026-11` (job list,
notes) and `archive/bench-retired-2026-11/bench/domain/` (job scripts, plots); read by hand, not by `bench.report`.

Each series below runs one engine memory mode at every GPU count, so the points compare like with like: *untiled*
(nothing recomputed), *tiled-keep* (32,768-row tiles keeping each tile's layer outputs: what the engine chooses by
itself at 1M atoms per GPU) and *recompute* (32,768-row tiles recomputing them: what the largest systems need). The
halo overlap and copy-engine P2P (`NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1`) are on. Every point is the mean of
three runs (spread under 2%, except 345k atoms on 18 and 21 GPUs: 4.7% and 3.4%); 1-9 GPUs ran on 18-23 Nov, 12-30
GPUs (4-10 nodes) on 24-26 Nov 2026.

```{image} _static/multi_gpu/speedup30.png
:alt: Strong- and weak-scaling speed-up on 1 to 30 A100 40 GB GPUs, log-log axes, against the ideal
:width: 100%
```

**Strong scaling** (ms per step; efficiency = speed-up / GPUs; 2.03M atoms against 12 GPUs, its smallest count here):

| GPUs (nodes) | grid | 344,605 atoms, untiled | 2,026,120 atoms, recompute | 6,655,000 atoms, recompute |
| --- | --- | --- | --- | --- |
| 1 | | 753.4 | | 23,958 |
| 2 | 1x1x2 | 409.8 (91.9%) | | 12,040 (99.5%) |
| 3 | 1x1x3 | 264.6 (94.9%) | | 8,006 (99.7%) |
| 6 (2) | 1x2x3 | 149.5 (84.0%) | | 4,063 (98.3%) |
| 9 (3) | 1x3x3 | 108.9 (76.9%) | | 2,730 (97.5%) |
| 12 (4) | 2x2x3 | 88.8 (70.7%) | 617.7 (100%) | 2,088 (95.6%) |
| 15 (5) | 1x3x5 | 71.4 (70.3%) | 491.7 (100.5%) | 1,608 (99.3%) |
| 18 (6) | 2x3x3 | 70.8 (59.1%) | 414.9 (99.2%) | 1,349 (98.6%) |
| 21 (7) | 1x3x7 | 59.1 (60.7%) | 368.5 (95.8%) | 1,159 (98.4%) |
| 24 (8) | 2x3x4 | 60.1 (52.2%) | 323.2 (95.6%) | 1,008 (99.0%) |
| 27 (9) | 3x3x3 | 54.8 (50.9%) | 290.5 (94.5%) | 900.7 (98.5%) |
| 30 (10) | 2x3x5 | 54.7 (45.9%) | 264.2 (93.5%) | 809.1 (98.7%) |

**Weak scaling** (ms per step; efficiency = per-GPU throughput against 1 GPU; recompute on 1-9 GPUs is one run each
from the host-offload jobs, an earlier build):

| GPUs (nodes) | 170k atoms per GPU, untiled | 1M per GPU, tiled-keep | 1M per GPU, recompute |
| --- | --- | --- | --- |
| 1 | 355.6 | 2,661 | 3,434 |
| 2 | 409.3 (91.4%) | 2,929 (94.4%) | |
| 3 | 397.6 (94.5%) | 2,884 (93.4%) | 3,532 (98.5%) |
| 6 (2) | 413.5 (89.8%) | 2,942 (92.0%) | 3,653 (95.6%) |
| 9 (3) | 412.5 (87.9%) | 2,932 (91.6%) | 3,616 (95.8%) |
| 12 (4) | 424.4 (86.4%) | 3,076 (88.9%) | 3,842 (91.9%) |
| 15 (5) | 420.6 (88.1%) | 3,027 (89.7%) | 3,769 (93.0%) |
| 18 (6) | 424.0 (87.3%) | 3,040 (89.3%) | 3,805 (92.0%) |
| 21 (7) | 424.5 (85.8%) | 2,994 (90.5%) | 3,682 (95.0%) |
| 24 (8) | 428.3 (84.9%) | 3,093 (88.7%) | 3,882 (91.2%) |
| 27 (9) | 419.6 (87.4%) | 3,035 (89.2%) | 3,800 (91.9%) |
| 30 (10) | 434.1 (85.9%) | 3,141 (87.3%) | 3,846 (92.0%) |

```{image} _static/multi_gpu/scale30.png
:alt: Parallel efficiency and the halo time left exposed per step, strong and weak scaling, 1 to 30 GPUs
:width: 100%
```

- **Large systems scale to 30 GPUs.** 6.66M atoms run at 98.7% on 30 GPUs over 10 nodes (29.6 times one GPU, 222k
  atoms per GPU), 2.03M atoms at 93.5% of their 12-GPU rate.
- **Where the time goes.** The engine splits perfectly: on 3 GPUs each rank's engine takes its ideal share (21.3 ms at
  29k atoms, 242-251 ms against 249 at 345k). What is lost is the halo. With the overlap, 345k atoms on 3 GPUs leave
  under 1 ms of halo exposed per step (94.9%). Across nodes 11-17 ms per step stays exposed at every count from 6 to 30
  GPUs (on 9 GPUs each rank holds 38k atoms with 52% ghosts and the transfer takes ~43 ms at ~4 GB/s), while the
  ideal step falls to 25 ms on 30 GPUs: the halo is 30% of the step there, and 27 and 30 GPUs run at the same speed.
  Weak scaling levels off at 85-92% from 12 GPUs, with 4-9% of the step exposed.
- **The grid shape shows.** GPU counts whose automatic grid cuts an axis in two (12, 18, 24, 30) run slower and
  leave more halo exposed (345k: 15-17 ms against 11-15 ms) than 15, 21 and 27, although their ranks hold fewer
  ghosts per atom. Other grids of the same counts (`dd.py --grid`, job 2307082, 29 Nov) confirm it for 345k atoms,
  but not at 1M atoms per GPU, where the automatic grid's thicker domains win on 18 GPUs (table below).
- **The two 1M series.** Recompute scales better only because its step is ~30% longer; tiled-keep is faster at every
  GPU count (9.6M against 7.8M atom-steps/s on 30 GPUs).
- **Weak 170k and strong 345k dip at 2 GPUs**, below 3. The overlap runs each rank's owned rows as an interior and a
  boundary tile; on one node (job 2297806, three runs each) that cut alone costs 13.6 ms per step on 2 GPUs and
  nothing on 3, so on 2 GPUs the overlap gains nothing over the exchange it hides (406.4 against 405.5 ms with the
  overlap off at 170k atoms per GPU), while on 3 it saves 17.7 ms (394.9 against 412.5 ms).

```{image} _static/multi_gpu/overlap_ab.png
:alt: Step time with the halo overlap off, with the tiles cut but no overlap, and with the overlap on, at 2 and 3 GPUs
:width: 100%
```

- **Same answer on any number of GPUs.** Runs of one structure agree in potential energy on every GPU count from 1 to
  30 to 3.0e-9 eV per atom (345k and 2.03M atoms; summation order only, no drift over 40 steps;
  `bench/domain/check_energies.py`); repeats are bit-identical across jobs and nodes.

```{image} _static/multi_gpu/gap.png
:alt: Strong scaling on 3 GPUs and the share of the step lost to the halo exchange, with and without the overlap
:width: 100%
```

**Grid shape** (ms per step, mean of 3 runs at 345k and 2 at 1M per GPU, range under 2.3%; in brackets the halo
left exposed per step; the automatic grid is the first column):

| System, GPUs | automatic | no axis cut in two | an axis cut in two, 2-D |
| --- | --- | --- | --- |
| 344,605 atoms, 12 | 2x2x3: 89.5 (16.1) | **1x3x4: 82.8 (10.1)** | 1x2x6: 89.2 (17.7) |
| 344,605 atoms, 18 | 2x3x3: 70.9 (16.9) | **1x3x6: 67.2 (14.2)** | 1x2x9: 73.0 (20.3) |
| 1M per GPU, 12 | 2x2x3: 3,059 (175) | **1x3x4: 3,005 (114)** | 1x2x6: 3,079 (163) |
| 1M per GPU, 18 | **2x3x3: 3,027 (157)** | 1x3x6: 3,155 (205) | 1x2x9: out of memory |

- At 345k atoms a grid without a two is 7.4% faster on 12 GPUs and 5.2% on 18; at 1M atoms per GPU its flatter
  domains carry more ghosts and the automatic grid is as fast or faster (1x2x9's ghosts do not fit at all). The best
  shape follows the halo's share of the step, so these numbers hold for this machine (three PCIe GPUs per node,
  InfiniBand), not as a rule; the automatic grid (fewest ghosts) stays the default. Energies agree across the grids to
  2.4e-9 eV per atom.

**Halo overlap** (`TM_HALO_OVERLAP`, on by default for domain runs): each layer's exchange runs beside the work on the
atoms that have no ghost neighbour.

| Case | Exchange first | Overlap | Overlap + copy-engine P2P | Halo left exposed |
| --- | --- | --- | --- | --- |
| 345k atoms, 3 GPUs (one node) | ~295 ms | 267-273 ms | 261-262 ms | 37-45 → 0.1-0.4 ms |
| Weak 1M, 6 GPUs (2 nodes) | 2,980 ms | 2,722 ms | 2,656 ms | 426 → 96 ms |
| Weak 1M, 9 GPUs (3 nodes) | 2,988 ms | 2,712 ms | 2,677 ms | 452 → 128 ms |

**NCCL transport** inside a Sulis node (all GPU pairs `SYS`, no NVLink): the default (`SHM`, through host memory) moves
12-20 GB/s between a pair but ~2 GB/s when three GPUs exchange with each other; copy-engine P2P
(`NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1`) ~4.2 GB/s. Between nodes 12 GB/s one way, ~4 GB/s both ways at once
(the halo's pattern). On PCIe nodes like these, set copy-engine P2P.

**Capacity** (largest system that runs domain-decomposed MD, 40 GB GPUs, counts-only graph; per GPU in brackets):

| GPUs (nodes) | Recompute | + host offload | Untiled |
| --- | --- | --- | --- |
| 1 | 6.84M | 10.2M | 487k |
| 3 | 20.1M (6.70M) | 30.1M (10.0M) | 1.37M (458k) |
| 6 (2) | 40.6M (6.77M) | 55.4M (9.24M) | 2.66M (443k) |
| 9 (3) | 60.8M (6.76M) | 83.9M (9.32M) | 3.65M (405k) |
| 12 (4) | 71.7M (5.98M) | 107M (8.95M) | 4.85M (404k) |
| 18 (6) | 121M (6.70M) | 165M (9.19M) | 7.21M (401k) |
| 24 (8) | 145M (6.03M) | 218M (9.09M) | 9.53M (397k) |
| 30 (10) | 180M (5.99M) | **270M (9.00M)** | 12.0M (401k) |

```{image} _static/multi_gpu/capacity30.png
:alt: Largest system against the number of 40 GB A100 GPUs by memory mode, and per GPU with the search bracket
:width: 100%
```

- Capacity grows with the GPUs: 270M atoms on 30 GPUs with host offload, 88% of 30 times one GPU. The search brackets
  each limit to within 15%, so read these to that: the recompute dips to ~6.0M per GPU on 12, 24 and 30 GPUs are its
  steps (12 GPUs ran 5.98M and failed at 6.75M per GPU, 18 GPUs ran 6.70M).
- Host offload (conv inputs in pinned host memory for the backward pass; automatic when no tile size fits) adds
  24-26%, and with the counts-only graph (no stored neighbour list; automatic when edges are rebuilt from the cell
  list) 53% over recompute with stored edges on one GPU. Offload costs 1-2% per step on one node and 1-5% across
  nodes, plus the halo overlap, which it turns off:

| GPUs (nodes) | 1M per GPU: recompute | + host offload | both with the overlap off | 2.03M atoms: recompute | + host offload |
| --- | --- | --- | --- | --- | --- |
| 1 | 3,434 | 3,478 (+1.3%) | | | |
| 3 | 3,532 | 3,592 (+1.7%) | 3,557 / 3,580 (+0.7%) | | |
| 6 (2) | 3,653 | 3,913 (+7.1%) | 3,807 / 3,887 (+2.1%) | | |
| 9 (3) | 3,616 | 3,898 (+7.8%) | 3,773 / 3,868 (+2.5%) | | |
| 12 (4) | 3,823 | 4,092 (+7.0%) | 3,972 / 4,054 (+2.1%) | 613.5 | 707.7 (+15.3%) |
| 18 (6) | 3,773 | 3,984 (+5.6%) | 3,912 / 3,960 (+1.2%) | 412.4 | 487.6 (+18.3%) |
| 24 (8) | 3,832 | 4,144 (+8.2%) | 3,961 / 4,077 (+2.9%) | 321.9 | 371.6 (+15.5%) |
| 30 (10) | 3,776 | 4,043 (+7.1%) | 3,854 / 4,043 (+4.9%) | 264.3 | 311.8 (+18.0%) |

ms per step; 1-9 GPUs one run each, 12-30 GPUs the mean of 2 (jobs 2307103-6, spread under 2.2%). The cost does not
grow with the GPUs; the 2.03M strong series pays more as its step shortens. Tiled and offload energies are equal at
every logged step.

- Untiled runs stop at about 0.4-0.5M atoms per GPU; with more atoms the engine tiles by itself.

The first pass of 15-16 Nov let the engine choose its memory settings per run; its 2.0M-atom strong series looked
superlinear (105% on 3 GPUs) because the one-GPU baseline recomputed and the others did not. Its tables, the step-time
split, the ghost-row counts and the transport probes are in the set's `README.md`.

## Path-integral MD

With MACE-POLAR-1-S and two periodic water molecules on one CPU thread in fp64, the
four-bead run took 35.3 ms/step and the 32-bead run took 221.9 ms/step. The explicit
long-range feature and energy operators (`lr_feat`, `lr_energy`, forward and backward)
together used 0.083 and 0.370 ms per force call, respectively, or 0.26% and 0.18% of
the profiled engine time. Learned charge and multipole prediction also uses other
operators. The small periodic cell limits the reciprocal-space work in this example.
To reproduce, run `python -m bench.pimd` with the exported checkpoint,
`--device cpu --precision fp64 --molecules 2 --beads 4 32 --skin 1 --warmup 3 --steps 12
--repeat 3 --profile-engine` and set OMP, MKL and OpenBLAS thread counts to one.
The step times include driver setup amortized over each 12-step run.

`turbomace.pimd.pimd` ({doc}`guide/pimd`) evaluates every bead of every walker in one engine call per step, so
its force cost is that of classical MD on `P x N` atoms. On CUDA the work around the force call costs little:
- **Half steps:** the half steps before and after the force call (normal-mode products, thermostat noise, kicks,
  free ring-polymer step) replay as two captured CUDA graphs.
- **Host syncs:** without a host-side bias, steps run in speculative chunks of up to `TM_PIMD_SYNC` steps (default
  16) with one host sync each. A chunk that met a rebuild or a non-finite value is undone and its good steps taken
  again, with the same numbers.
- **PLUMED:** a PLUMED bias needs its centroids on the host every step, and the non-finite check and, usually, the
  neighbour-list check travel in the same copy.

`python -m bench.pimd` measures this against `turbomace.md` on `P` replicas of the same box (MACE-OFF23 small,
fp32, liquid-density water on a grid, one walker, 0.25 fs, PILE-L, skin 1.0 Å, 200 steps, best of 3). A100 80 GB
PCIe (ASU Phoenix), main 71bf968, 16 November 2026 (#367); the reports are in
`bench/baselines/pimd-a100-80gb-2026-11-16/`. Host syncs per step are counted in a separate run with
`return_stats=True`; most of them are neighbour-list rebuilds of the unequilibrated box (14-20 in 200 steps).

| Water box | Beads | ms per step | Bead-atom steps/s | Host syncs per step | Classical MD, P replicas (ms) | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 32 molecules (96 atoms) | 8 | 1.82 | 4.2e5 | 0.56 | 1.12 | 1.62 |
| 32 molecules | 32 | 3.61 | 8.5e5 | 0.76 | 2.73 | 1.32 |
| 64 molecules (192 atoms) | 8 | 2.07 | 7.4e5 | 0.50 | 1.53 | 1.35 |
| 64 molecules | 32 | 4.75 | 1.3e6 | 0.73 | 4.12 | 1.15 |
| 32 molecules, PLUMED restraint | 8 | 2.00 | 3.8e5 | 1.17 | 1.09 | 1.83 |
| 32 molecules, PLUMED restraint | 32 | 3.63 | 8.5e5 | 1.25 | 2.68 | 1.35 |

- **Remaining syncs:** they come from neighbour-list rebuilds. Bead momenta have variance `m P kB T`, so beads move
  about `sqrt(P)` times faster than atoms; this is why `pimd`'s default skin is 1.0 Å, twice that of `turbomace.md`.
- **Profiling:** `pimd(..., return_stats=True)` reports `host_syncs`, `chunks`, `replays` and per-stage times.
  The stage times sync the device at every stage, so use them to profile, not to time a run.
- **A/B switches:** `TM_PIMD_GRAPH=0` and `TM_PIMD_SYNC=1` turn the graphs and chunks off; the trajectories are
  the same bit for bit.
- **Shared neighbour searches:** `TM_PIMD_CENTROID=1` searches once per walker and replicates centroid
  candidates across beads. This is opt-in: it shortens many rebuilds, but extra candidates can increase force
  time and memory. Compare full runs using `bench.pimd --neighbor-list bead|centroid`; the
  [13 November measurements](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/pimd-neighbors-2026-11/REPORT.md)
  record both costs, rebuild frequency and the tested CPU/CUDA scope.

## Choosing settings for speed

| Setting | Faster choice | Cost |
| --- | --- | --- |
| `precision` | `"fp32"`: 1.3-2x on GPUs; on the CPU see "CPU engine" (summary) | errors of about 1e-7 eV/atom and 3e-6 eV/Å ({doc}`accuracy`) |
| `radial` | `"spline"` (default) | `"exact"` on the CPU: the factor in "CPU engine" (exact against splines); on CUDA about 2x |
| `model.engine.tf32 = True` | CUDA fp32: dense layers 10-15% faster | errors of about 1e-3 relative |
| Batching | Give `relax`, `md` or `compute` many structures at once | none; small structures gain most |
| `skin` (`relax`, `md`, ASE, torch-sim) | the neighbour list is rebuilt only when needed. `relax`, `md` and the ASE calculator default to `"auto"`: 1.0 Å for GPU calls of under 1024 atoms, where the wider list costs little and removes most rebuilds (MD of 64-512 atoms 3-22% faster per step than with 0.5 Å), and 0.5 Å otherwise (larger calls, other devices, torch-sim) | `0` rebuilds every call |
| Front end | `turbomace.relax` / `turbomace.md` | ASE drives one structure at a time with Python overhead per step |
| Threads (CPU) | `OMP_NUM_THREADS` = physical cores of the job; the engine's graph build also uses them from 32768 atoms or edges (`TM_PARALLEL_GRAPH`). Several models in one process: give each its own count with `load(..., num_threads=n)` or `model.num_threads` (#314, {doc}`reference/configuration`). The BLAS library is kept at one thread inside engine calls whatever its own setting (OpenBLAS, MKL, BLIS, FlexiBLAS) | |
| OpenMP wait policy (CPU) | leave `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT` unset (libgomp's default: spin, then sleep). `active` and `GOMP_SPINCOUNT=100000000` are within 1% of it (5-200 atoms, 4 and 16 threads, one Ice Lake socket, job 61846959); `passive` and `GOMP_SPINCOUNT=0` are slower: +16 to +81% at 5-40 atoms and +5 to +10% at 135-200 atoms on 16 threads (job 61846959), +13 to +29% at 1080 atoms and +2 to +3% at 10985 atoms on 64-72 threads over two sockets (job 61846960) | `active` keeps idle threads spinning, which slows other work sharing the cores |
| CPU module | automatic; the time of each module is in "CPU engine" (ISA modules) | see `TM_ISA` in {doc}`reference/configuration` |
| Compiler (CPU build) | GCC 14.3 or newer: 4-11% faster per call than GCC 13.3 in 15 of 16 cases (MACE-OMAT-0 medium, 40-1080 atoms, fp32 and fp64, 1 and 16 threads, Ice Lake; #313, #506). The Conda environment (`make dev`) already uses a newer GCC; on a cluster, build with the newest GCC module rather than the toolchain's default | the `v3` and `v4` modules differ from a GCC 13 build at rounding level (fp64 about 1e-15, fp32 forces 6e-7); `base` is bit-identical. Clang was not faster |

Small structures on the CPU (MACE-OMAT-0 medium on SrTiO3, ZnO, H2O and C6H6, one Ice Lake socket, 3-200 atoms,
main 30d33575, job 61846959; tables in `bench/baselines/icelake-cpu-advice-2026-11-15/small-systems/`): 16 threads
is the fastest of 1, 2, 4, 8 and 16 from 5 atoms of SrTiO3 on (tied with 8 at 5 atoms in fp32); the 3- and 4-atom
cells (H2O, wurtzite ZnO) are 2-11% faster on 8 threads. The wait-policy row above covers `OMP_WAIT_POLICY` and
`GOMP_SPINCOUNT`: leave both unset. Of a 40-atom ASE step in fp64 on 16 threads (3.8 ms) the Python and
neighbour-list side is about 0.4 ms (ASE's `check_state` 0.17 ms). On a two-socket node, 36 threads run 15-21% faster spread over both
sockets (18 + 18) than on one full socket, which runs at its power limit (1080-98415 atoms, job 61846960); do not
bind the memory of a two-socket run to one node (see "Running across two sockets" below). At 72 threads over both
sockets a 1080- or 10985-atom call runs at 50-64% of the efficiency of one thread (job 61846960; tables in
`bench/baselines/icelake-cpu-advice-2026-11-15/threads/`).

**Subnormal weights.** Some trained models hold weights so small that they are subnormal numbers (below
2.2e-308 in fp64, 1.18e-38 in fp32), and on x86 CPUs arithmetic whose result is subnormal runs far slower; MACE-MPA-0
medium has 3217 of them in fp64, MACE-OMAT-0 medium and MACE-OFF23 small and medium have none. Every engine (CPU,
CUDA, HIP, Metal) sets the weights that are subnormal in its precision to zero when it loads a model, and the exporter
writes no fp64-subnormal value into a new `.tmace` file. On the CPU this gave the same energy, forces and stress bit
for bit on every model measured; on CUDA (A100, MACE-MPA-0 medium, 1080 and 10985 atoms, fp64 and fp32) flushed and kept weights gave the same bits and the same call time, so there the flush is for consistency between backends, not speed;
HIP and Metal were not run. `TM_FLUSH_SUBNORMAL=0` set before loading (or exporting) keeps the stored values, and the
engine then warns that the model has them ({doc}`reference/configuration`).

**Small and mid-size systems on CUDA** (under 1280 atoms) replay a captured CUDA graph automatically when the
neighbour list is reused (MD and relaxation with a skin), which removes kernel launch overhead; batching many small
structures is still much faster than calling them one by one. The internal neighbour graph is built on the GPU from
about 60 atoms per call. Tiled gradient schedules that build sender lists or receiver sub-blocks during execution
require host synchronization and run directly, with a notice, even when `TM_GRAPH=1`; host-offload statistics under
`TM_DEBUG` have the same restriction. Stored-list tiles, untiled receiver chunks and energy-only calls remain eligible
for replay. `turbomace.md` on CUDA lets steps run ahead of the host and checks the neighbour-list skin once every few
steps (`TM_MD_SYNC`); its integrator halves replay as CUDA graphs of two fused kernels (`TM_MD_GRAPH`, `TM_MD_FUSED`).
`turbomace.relax` replays the L-BFGS step and the `ExpCell` cell algebra as CUDA graphs on batches padded to a few
bucket shapes. The per-structure sums of `turbomace.relax` and `turbomace.md` run in a fixed order on CUDA, so
identical runs repeat bit for bit (`TM_DET_SUM=0` restores the atomic sums). The switches of these paths and of the
CUDA kernels (`TM_FWD_J`, `TM_LIN_SMALL`, `TM_CONV_SPLIT`, `TM_CONV_GHBUF`, `TM_SPLINE_PLANES`, `TM_CONV_LOC`) are
described in {doc}`reference/configuration`; what each change gained when it was made is recorded in `CHANGELOG.md`.

## Running across two sockets

A server with two processor sockets has two **NUMA nodes**: each socket has its own memory, and a core reads
memory attached to the other socket more slowly than its own. Linux places each page of memory on the node of the
thread that writes it first (**first touch**), unless `numactl` sets another policy.

Measured on the present engine (main 30d33575; MACE-OMAT-0 medium, SrTiO3 at 1080, 10985 and 98415 atoms, energy,
forces and stress on a prebuilt graph, fp64 and fp32, an exclusive node with two Ice Lake 8360Y sockets of 36 cores,
three interleaved rounds, job 61846961; tables in `bench/baselines/icelake-cpu-advice-2026-11-15/numa/`):

- **Do not bind the memory of a two-socket run to one node.** With `numactl --membind=0` and 72 threads a call
  takes 8-23% longer than with local first touch (fp64 18% at 10985 atoms and 23% at 98415, fp32 8% and 14%).
- The default (local first touch) and `numactl --interleave=all` give the same time, within 1.1%. The engine's
  working memory is first written by its worker threads, so it is already spread about evenly over both nodes.
- The convolution, the largest part of a call, gives each NUMA node's threads their own contiguous part of the atoms
  first (`TM_CONV_NUMA`, {doc}`reference/configuration`). With 72 and 64 threads over both sockets a call takes
  3.6-3.9% (fp64) and 2.1-2.3% (fp32) longer at 10985 atoms and 5.2-9.4% (fp64) and 3.9-5.0% (fp32) longer at
  98415 atoms with `TM_CONV_NUMA=0`; at 1080 atoms it is within 1.2%. The results are the same bits. On one socket
  nothing changes.
- Two separate processes, one per socket, each with 36 threads on its own node's cores and memory, compute
  12-15% more structures per second than one process with 72 threads over both sockets (10985 and 98415 atoms;
  each call takes longer, since it has half the cores); with interleaved memory the two processes gain 6-7%. For
  many independent structures, such as a screening run, one process per socket with local memory is the faster
  layout.

Example settings for one process over both sockets of a 2 x 36-core node:

```bash
export OMP_NUM_THREADS=72 OMP_PLACES=cores OMP_PROC_BIND=close
python run.py                        # memory: default local first touch
numactl --interleave=all python run.py   # equivalent
```

and for one process per socket:

```bash
export OMP_NUM_THREADS=36 OMP_PLACES=cores OMP_PROC_BIND=close
numactl --cpunodebind=0 --membind=0 python run.py part0 &
numactl --cpunodebind=1 --membind=1 python run.py part1 &
wait
```

With fewer threads than cores, spread them over both sockets (36 threads as 18 + 18 were 15-21% faster than one
full socket, which runs at its power limit; job 61846960), for example with `OMP_PROC_BIND=spread`.

## Order of the atoms in the input

On the CPU, large structures run faster when their atoms are **ordered spatially**. That means atoms that are
close in space are also close in the list of atoms: their indices are close. The neighbours of an atom then sit
near each other in memory, so the engine finds their data in the cache instead of fetching it from main memory.
The order does not change the results beyond rounding.

Measured on the present engine (main 30d33575; MACE-OMAT-0 medium, SrTiO3 at 10985 and 98415 atoms, fp32 and fp64,
1 and 16 threads, one Ice Lake 8360Y socket, three rotated rounds, job 61847093; tables in
`bench/baselines/icelake-cpu-advice-2026-11-15/order/`):

- Atoms in random order are 17-40% slower per call than the same atoms in spatial (Morton) order.
- A supercell in lattice order is already within 4% of the Morton order (Morton 0.5-3.9% faster at 98415 atoms,
  within 1% at 10985). Re-sorting it gains little.
- Not measured: fewer atoms, other structures (molecules, liquids, surfaces), other models, more than 16
  threads or two sockets, other CPUs, and the GPU backends.

Input that is usually ordered already:

- a supercell made by repeating a cell, for example ASE's `atoms * (n, n, n)` or `atoms.repeat((n, n, n))`.
  The same holds when the repeated cell itself is unordered: a shuffled 135-atom cell repeated to 10985 or
  98415 atoms was within 2.5% of the lattice order.

Input that is often not ordered:

- atoms in random order, for example after a shuffle;
- atoms appended in the order a packing or insertion tool placed them;
- a structure sorted by something unrelated to position, such as charge or a residue label.

The engine groups the atoms by element itself and keeps your order within each element. Ordering the whole list
spatially is therefore enough. The recipe below sorts the atoms along a Morton (Z-order) curve. It cuts the cell
into a fine grid along each cell vector and numbers the grid boxes so that boxes with nearby numbers are near
each other in space. Each atom's key is the number of its box. For a loaded `model` and an `ase.Atoms` object
`atoms`:

```python
import numpy as np

def morton_order(atoms, bits=10):
    """Indices that sort the atoms along a Morton (Z-order) curve of their fractional coordinates."""
    q = np.floor(atoms.get_scaled_positions(wrap=True) * (1 << bits)).astype(np.uint64)
    q = np.minimum(q, np.uint64((1 << bits) - 1))
    key = np.zeros(len(atoms), dtype=np.uint64)
    for b in range(bits):  # interleave the bits of the three coordinates: x0 y0 z0 x1 y1 z1 ...
        for d in range(3):
            key |= ((q[:, d] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + d)
    return np.argsort(key, kind="stable")

perm = morton_order(atoms)
sorted_atoms = atoms[perm]
res = model.compute(sorted_atoms)
forces = np.empty_like(res["forces"])
forces[perm] = res["forces"]  # forces in the original order of `atoms`
```

- The energy and stress are the same as for `atoms`, up to rounding.
- Forces and other per-atom results (`node_energy`, `charges`) come back in the order of `sorted_atoms`. The last
  two lines map them back to the order of `atoms`.
- In MD or a relaxation, sort once before the run. Atoms usually stay near their starting positions, so the order
  should stay good; this was not measured.

## Choosing settings for memory

On CUDA, `relax`, `md` and `compute` size their batches from the free device memory and halve the batch
after an out-of-memory error, so most runs need no tuning. When a single structure is very large:

- **fp32** halves the memory of the network values.
- **Tiling** is automatic: when a system does not fit, interaction layers run over blocks of atoms.
  MACE-OMAT-0 medium in fp32 runs 1.6 million atoms of SrTiO3 untiled (with automatic checkpointing) and 25.3 million tiled on one 80 GB
  A100 (fp64: 0.85 million and 13.0 million; MPA-0 medium on water, fp32: 25.7 million; bisected to 3% over three consecutive calls, `bench/baselines/compete-2026-11`), at some cost in speed (2.8e5 atom-steps/s at 25.3 million atoms against 5e5 untiled). Tiles are as large as memory allows (up to 32k atoms), and from 2^20 atoms `compute()` keeps the
  engine's buffers across neighbour-list rebuilds when the new list fits beside them. From the second tiled call the graph is built from the search's per-atom neighbour counts alone and every tile's edges are regenerated from its cell list (no pair arrays, no graph sort, the arena stays allocated; `TM_COUNTS_GRAPH`): 10.0 million atoms 29.4 -> 27.8 s per call, 4.0 million 11.2 -> 9.6 s. MACE-OMAT-0 medium fp32,
  SrTiO3, A100-80, a new neighbour list every call: 2.0 million atoms 4.6 s per call (4.4e5 atom-steps/s), 4.0
  million 9.8 s with 8k-atom tiles, 10.0 million 23-27 s (see below), 12.0 million 35.1 s with every tile kept;
  untiled 400k atoms 0.87 s (4.7e5). Above about 2 million atoms the layers cannot keep their values on the device
  and recompute their conv tile by tile in the backward pass, unless they keep the output of each conv's first
  consumer in pinned host memory (`TM_TILE_HOST`; the copies run beside the computation and the results are
  identical). That costs host memory: 16 KB per atom for OMAT-0 medium for every tile kept (153 GiB at 10 million
  atoms for all of them). By default it uses at most a quarter of the host memory available to the process
  (`TM_TILE_HOST_SHARE` sets another share, `TM_TILE_HOST_MB` a budget), keeps as many tiles as that holds, the layer with the
  more expensive conv first (its replay costs 2.4 times the other layer's per kept byte on OMAT-0 medium), and is off below a quarter of the
  tiles. 10.0 million
  atoms in a job with 240 GB of host memory (`bench/baselines/cuda-tiled-host-keep-2026-11-16/`, measured before the device keep and the materialised edges described below, so as with `TM_REGEN_ONCE=0 TM_TILE_DEV_KEEP=0`): no host keep 27.2 s per call; the default budget (59 GiB, 39% of the
  tiles) 24.5 s (4.08e5 atom-steps/s); half the available memory (`TM_TILE_HOST_SHARE=0.5`, 119 GiB, 78% of the tiles) 23.2 s; every tile (`TM_TILE_HOST=1`, 153 GiB) 22.9 s. The pinned buffer is allocated at once (`TM_HK_SYNC=0`: in the background while the first calls replay), so the first call keeps too; it is touched and registered in 128 MiB chunks beside the first call (`TM_HK_PROGRESSIVE`), so the call does not wait for it (10.0 million atoms with the default budget: first call 24.7-26.7 s, later calls 24.5 s). A job with
  about 128 GB gets a budget under a quarter of the tiles and runs without it. Set `TM_TILE_HOST=0` to give no host
  memory to it. Such a call also uses the device memory it would leave free (#105 round 2, on by default since the
  capacity runs of `bench/baselines/cuda-tiled-defaults-2026-11-17/`, same results): it materialises the edges once
  per call instead of regenerating them in every pass (`TM_REGEN_ONCE=0` turns that off), and keeps the tiles the
  host-keep budget leaves to replay in device memory (`TM_TILE_DEV_KEEP=0` turns that off). Both leave room for the
  next neighbour search and 3 GiB, and are off whenever the host offload is in use. 10.0 million atoms: 23.0 s per
  call (4.35e5 atom-steps/s; 73 GiB of device memory) against 24.5 s (54 GiB) with both off, and 22.5 s (4.45e5) with
  `TM_TILE_HOST_SHARE=0.5` as well (main `e140c456`, `bench/baselines/cuda-tiled-r2-2026-11-17/`). 12.0 million: 29.9
  against 30.3 s; from 14 million atoms there is no room and nothing changes.
- **Host offload** is automatic too: when no tile size fits, each tiled layer's input features wait in pinned
  host memory during the layer's backward pass (`model.engine.host_offload`, identical results). MACE-OMAT-0
  medium fp32 then needs about 3.3 KB of device memory per atom instead of 4.6, so one 80 GB A100 runs 25
  million atoms of SrTiO3; it costs 2.5 KB of host memory per atom (64 GB at 25 million atoms) and about 1% of
  speed at the same tile size (the copies from host memory run beside the computation). Near the limit the
  first call may use smaller tiles than later ones: the tile size grows once the free memory at the end of a
  call is known (#500, A100-80, `bench/baselines/cuda-tiled-500-2026-11-24/`: 24.1 million atoms 32k-row tiles from the
  first call, first call 80.1 s with the offload's pinned buffer registered beside it (82.5 s before), later calls
  76.1 s; 25.0 million 16k rows, 86.0 s and 79.3 s; 25.44 million 8k rows since the growth takes 0.9 of the room
  instead of half (4k rows before), 91.1 s and 84.6 s against 96.8 s and 89.6 s; earlier figures: 24.1 million 90 s and 85 s; 25.0 million 109 s and 90 s; 25.74 million 128 s and 123 s, three calls in a row: `compute()` returns torch's cache before staging a large call's inputs, since the last call's outputs left a forces-sized block of it reserved, #115; and it stages the species and system columns with the other inputs, so that they do not pin a segment the neighbour search freed, 18 MiB at 2.1 million atoms, #483). From the second call `compute()` builds the counts-only graph here too (#105 round 2, `TM_COUNTS_OFFLOAD=0` for the stored list): 25.4 million atoms fp32 91.7 -> 89.8 s per call (2.83e5 atom-steps/s), 13.0 million fp64 96.3 -> 95.2 s, three calls in a row (`bench/baselines/cuda-tiled-r2-2026-11-17/`). At the very limit that graph needs a little more device memory than the stored list: 25.74 million atoms run with it (127 s, then 121-122 s), and at 25.89 million the second call runs out of memory, is repeated with the stored list, and later calls keep to it (128 s, then 124-126 s; `bench/baselines/cuda-tiled-defaults-2026-11-17/`). In fp64 the limit is about 13.0 million atoms (6.4 KB of device memory per atom). `md` and `relax` take the same counts-only graph from 2^21 atoms (10 million atoms 29.0 s per MD step against 30.8 s with stored edges; 20 million atoms run, stored edges fail at 16 million; the skin list holds at most 2^31 edges, about 22 million atoms). On a shared node, ask the scheduler
  for that much host memory.
  An offload estimate can temporarily materialise the edges of a counts-only graph, even if the host-memory
  guard later declines offload. A fully tiled regenerating plan frees those arrays and restores counts-only
  state; later calls using the same graph materialise them again if their geometry plan needs stored edges.
  `memory_report()["graph_counts_only"]` reports the current state, not how the graph was originally built.
- **`model.engine.checkpointing = True`** recomputes each layer's internals during the backward pass:
  about 1.3x less memory per atom, about 8% slower, identical results. With tiling turned off (`auto_tile = False`) a
  call that would not fit checkpoints by itself (`model.engine.auto_checkpoint`, default automatic): MACE-OMAT-0
  medium fp32 then needs about 54 KB per atom instead of 70.
- **Spline tables** have a budget (by default 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 4 GiB on
  the CPU, 512 MiB on Metal; `load(..., spline_mem_budget=bytes)` changes it). Models whose radial functions
  depend on the element pair (MACE-OMAT-0, MACE-MPA-0) need tables per pair of elements present, so many
  elements in one structure grow them. Every backend gives each pair its own grid of intervals (per-pair grids;
  on Metal since #508: a 128-channel synthetic Agnesi model with 3 elements 148 -> 92 MB, a NonLinear one
  308 -> 142 MB, the same time per call). On the CPU, models with `apply_cutoff=False`, a distance transform and no
  element-pair inputs in the radial network switch to one table for all pairs (20-35x smaller, somewhat slower per
  call) when the per-pair tables exceed the budget (`TM_XTABLE`, #491). Otherwise, over budget, every backend falls back to `radial="exact"` with a warning
  (slower; on Metal the exact radial values and r derivatives take 16 bytes per edge per radial output column,
  for every edge of the graph). On CUDA, tiled convolutions and density sums compute radial weights
  per tile. Untiled consumers, including some layers of partially tiled attention models, still need weights
  for every graph edge and can limit system size; the planner accounts for both. Raise `spline_tol` or the
  budget, or use fewer distinct elements. Switching back to splines releases the per-view weights before
  uploading the tables, while retaining the shared radial scratch.
- `model.engine.memory_report()` lists device memory by category. On CUDA, `radial_exact_held` includes exact
  weight-buffer capacities and shared scratch; `radial_exact_planned` reports the current plan's raw byte
  requirement, with actual maximum tile edges and full-graph needs for untiled consumers. Held bytes can be
  higher due to retained capacity and allocation headroom. These diagnostics overlap `op_workspaces` and
  `radial_exact_scratch`, so do not add them to the category totals.
- Beyond one GPU, use {doc}`guide/large-systems`.

`torch.cuda.max_memory_allocated` does not see TurboMACE's memory, which is allocated outside torch's
allocator; use `nvidia-smi` or `memory_report()`.

## Timing your own runs

- Time steady-state calls (after a few warm-up calls), 30 or more of them.
- CUDA work is asynchronous: synchronise (`torch.cuda.synchronize()`) before reading the clock, or use CUDA
  events.
- Compare like with like: the same outputs (energy, forces, stress), batch size, precision and device.
- `TM_PROFILE=1` prints the time of every operation to standard error (it disables CUDA graph replay, so
  total times are slightly higher).
- On the CPU, `model.engine.set_profiling(True)` records the time of every call by op (forward and backward)
  and by stage outside the ops (graph build, spline preparation, geometry, buffer plan, spherical harmonics,
  gradient zeroing, dE/dvec, forces, virial); `model.engine.profile()` returns the sums since
  `reset_profile()`. The stages and ops tile the call, so they add up to the engine's call time; the
  difference to a call timed in Python is the Python front end. With profiling off nothing is timed.
  A `TURBOMACE_PROFILE_CONV=ON` build also splits the convolution (see {doc}`reference/configuration`).
  `python -m bench.suite run` stores this record for three extra calls after the timed samples
  (`--profile-calls`).

## Reproducing the benchmarks

The repository's benchmark suite times fixed workloads with seeded synthetic models, so it needs no model
download:

```bash
python -m bench.suite run --config bench/configs/smoke.json --output smoke.json --require-all
python -m bench.suite run --config bench/configs/cpu.json --model /path/to/model.tmace --output cpu.json
```

The CPU tables of this page come from `scripts/cluster/cpu_gate.slurm` (the controlled procedure of #283) and the
scripts archived with each set under `bench/baselines/`; `python -m bench.report` turns the archived sets into the
generated tables. `python -m bench.compare_serial` and `python -m bench.compare_batched` compare TurboMACE with
mace-torch (and symmetrix-xl, if installed) on your own model; `bench/README.md` describes every tool and the archived
result sets.

Experimental HIP preparation deduplicates full-key code objects within an engine and optionally persists them on disk. Measure cold compiler/provider hashing, warm cache startup, retained code memory and steady-state inference separately. Experimental graph replay stages geometry and outputs on each call; reduced launch overhead must outweigh these copies. Neither experiment has a GPU speed or 3% regression acceptance claim yet; see [runtime preparation](guide/hip-runtime-preparation.md).
