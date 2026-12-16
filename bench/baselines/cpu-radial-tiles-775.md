# Channel-tiled CPU convolution backward on Ice Lake (#775)

Keep the existing one-pass kernel. Both 16- and 32-channel tiles increased whole-call time in every thread and precision combination tested. On four cores in fp32, the faster tile still cost 18% more time per call.

## Workload and timings

MACE-OMAT-0 medium evaluated energy, forces and virial on a resident, rattled 6 × 6 × 6 SrTiO₃ cell with 1,080 atoms and 79,920 directed edges. Each round used five warm-up calls and 15 timed calls with a fixed graph and a fresh 10⁻⁵ Å positional perturbation. The table gives the median of three round medians. Variant order rotated between rounds. OpenBLAS used one thread. Atom-steps/s counts one full evaluation per atom.

| OpenMP threads | Precision | Existing (ms) | Tile 16 (ms) | Tile 32 (ms) | Atom-steps/s, existing / 16 / 32 |
|---:|---|---:|---:|---:|---|
| 1 | fp32 | 576.45 | 765.93 | 679.39 | 1,874 / 1,410 / 1,590 |
| 1 | fp64 | 984.95 | 1171.63 | 1132.46 | 1,096 / 922 / 954 |
| 4 | fp32 | 133.90 | 182.08 | 157.68 | 8,066 / 5,931 / 6,849 |
| 4 | fp64 | 236.42 | 281.31 | 254.58 | 4,568 / 3,839 / 4,242 |

The experiment at `0c17d653` (base `929e5f56`) splits the 128-channel receiver instruction into blocks, contracts weight gradients into eight deterministic partial sums and reuses the radial row for the reverse edge. The existing path handles shared ranges, unpaired edges, other channel counts and unsupported weight sources. Select a path in the experimental build with `TM_CONV_RADIAL_TILE=0`, `16` or `32` before starting the process.

## ISA, counters and peak memory

GCC 13.3 built the x86-64-v3 and v4 variants with a preferred vector width of 256 bits. The Ice Lake hardware counters cover eight warm whole calls on one thread, sampled in separate passes and divided by the total directed edge count. Packed-single counts are the hardware FP arithmetic events of each width. The last two columns come from a separate four-thread, 30-call run and include process setup in peak RSS.

| ISA | Tile | Cycles/edge | Instructions/edge | L1D load misses/edge | Packed 256/edge | Packed 512/edge | Wall (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 | 0 | 22,328 | 55,992 | 2,538 | 23,307 | 0 | 187.67 | 824.0 |
| v3 | 16 | 29,379 | 82,814 | 2,420 | 23,118 | 0 | 252.37 | 819.6 |
| v3 | 32 | 29,771 | 68,904 | 2,399 | 23,046 | 0 | 233.76 | 805.7 |
| v4 | 0 | 22,585 | 52,251 | 2,563 | 16,628 | 3,372 | 180.09 | 806.0 |
| v4 | 16 | 30,999 | 79,266 | 2,460 | 16,439 | 3,372 | 242.36 | 807.6 |
| v4 | 32 | 27,527 | 65,270 | 2,484 | 16,367 | 3,372 | 222.83 | 801.4 |

Both tiles reduced L1 load misses. The 32-channel tile increased retired instructions per edge by 23% on v3 and 25% on v4. Splitting receiver work across more instruction blocks cost more than the savings from consuming radial derivatives earlier.

## Numerical checks

On both ISAs, repeated calls produced bitwise-identical energies, forces and strain derivatives within each configuration. Across tile choices, energies matched exactly. The largest absolute differences in forces and strain derivatives were below 1.35 × 10⁻⁸ eV/Å and 1.31 × 10⁻⁷ eV in fp32, and 4.6 × 10⁻¹⁶ eV/Å and 1.5 × 10⁻¹⁵ eV in fp64. On the normalized random displacement, the central energy difference was −0.330124776 eV/Å in fp64 and −0.328849 eV/Å in fp32. The analytic projections were −0.330124778 and −0.330125 eV/Å, respectively, for all three variants.

A second central difference deformed the Cartesian positions and all three cell vectors together, rebuilding the graph on each side of a symmetric strain. For all three paths and both ISAs the fp64 directional energy derivative was −196.658501 eV, versus −196.658499 eV analytically (strain increment 10⁻⁵). In fp32 at 10⁻⁴ the finite difference was −196.996 eV and the analytic result −196.659 eV. The fp32 discrepancy was common to the baseline and prototypes.

## Compiler spills

To isolate each path, compile the same fp32 translation unit with each tile choice constant and inspect GCC 13.3 verbose assembly. Count instructions referencing a compiler-labelled stack spill slot (`%sfp` at a stack address) across the backward and one-pass functions and their clones. The table reports static instruction sites. Execution frequency and traffic from explicit scratch arrays are separate quantities.

| ISA | Stack spill sites, existing / 16 / 32 | Of those using SIMD registers |
|---|---:|---:|
| v3 | 913 / 892 / 895 | 0 / 0 / 0 |
| v4 | 967 / 944 / 952 | 7 / 7 / 7 |

The smaller static count accompanies substantially more retired instructions in the timed model call.

## CPU regression gate

The repository's `bench.cpu_gate` compared separate Release builds of `929e5f56` and the 32-channel prototype `0c17d653` with recorded build provenance. The single-thread `graph-1000-spline-fp32` case took 402.902 ms on the baseline and 458.416 ms on the prototype. The 13.8% regression exceeded the 3% threshold. Across three interleaved rounds the spread was 1.0% for the baseline and 0.3% for the prototype. The gate marked the shared node as uncontrolled because other processes occupied approximately 20 cores. The regression also appeared in all three independent SrTiO₃ rounds.

To reproduce the gate, build both revisions with identical CMake settings and record the installed extension with `build_tools/record_build.py`. Run `python -m bench.cpu_gate --config bench/configs/cpu-fp32.json --only graph-1000` with the OMAT model and the two builds' roots and Python executables. Set `TM_CONV_RADIAL_TILE=32` for the prototype process. The tested source is retained on the experiment branch `experiment/radial-tiles-775`.
