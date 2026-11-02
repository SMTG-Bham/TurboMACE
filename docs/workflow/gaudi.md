# Gaudi2 backend: port notes and measurements

Status: **in development**. No Gaudi engine is available from Python yet. This page records the
environment, the de-risking experiments (E0–E4) and the decisions they drive. The implementation
plan lives with the port's working notes. Every number here is from physical Gaudi2 hardware
unless marked otherwise.

## Environment (ASU Sol)

- **Nodes:** `gaudi` partition. Each node is Rocky Linux 9.8 with 8× HL-225 (Gaudi2, 96 GB HBM2E).
- **Habana stack:** driver and SDK 1.24.2. The SDK provides
  `/usr/include/habanalabs/synapse_api.h` and `tpc_kernel_lib_interface.h`, `libSynapse.so`,
  `libtpc_kernels.so`, and `tpc-clang` 2.7.33 from the `habanalabs-tools` rpm.
- **No PyTorch-HPU bridge on the host.** The backend uses only the native Synapse C API and
  custom TPC kernels.
- **Requesting a card:** `salloc -p gaudi -q public -N1 -n1 --gpus=1 -c 18 -t 4:00:00`, then
  `source scripts/cluster/sol_gaudi_env.sh`. That script:
  - sets `LD_LIBRARY_PATH` so the environment's libstdc++ comes first;
  - moves `HABANA_LOGS` to scratch;
  - reports the assigned card.
- **Selecting the card.** Slurm's `SLURM_JOB_GPUS` lists `/dev/accel/accelK` minors, while the
  runtime acquires cards by module id (`/sys/class/accel/accelK/device/module_id`). The two
  numberings differ (accel6 is module 1 on gaudi002), and so does the hl-smi index. All 8 cards
  are visible to every job, so a process must never assume module 0.
- **Python environment.** `module load mamba/latest` fails on the Gaudi nodes. Build the
  environment with `PATH=/packages/apps/mamba/2.9.0/bin:$PATH bash build_tools/create_env.sh`.
  It takes 11 min with 18 cores.
- **libstdc++ load order.** Without `LD_LIBRARY_PATH`, importing torch before turbomace loads
  the system libstdc++ (GCC 11). `_core` then fails with `GLIBCXX_3.4.31 not found`.

## Experiments

Sources are in `bench/gaudi/`; build them with `bench/gaudi/build.sh`. All figures are from job
326463 on gaudi002, module 1.

### E0: runtime and MME

- **GEMM accuracy.** fp32 GEMMs with `syn_type_single` are IEEE: the relative error against
  float64 is 3e-7 to 9e-7.
- **GEMM throughput:**

  | Shape | TFLOPS |
  |---|---|
  | `[262144,128]×[128,128]` | 67.6 |
  | `[393216,64]×[64,1280]` | 50.3 |
  | `[393216,1280]×[1280,64]` | 53.7 |

- **Other data types.** `syn_type_tf32` is 2.7e-4 off and barely faster. Both `tf32` and
  `hb_float` give wrong results (relative error 1.36) for `[E,64]×[64,1280]`, so they are not
  used.
- **Compile and launch.** Single-node graphs compile in milliseconds. Launch plus sync is 31 µs;
  pipelined launches cost 7 µs each.
- **Host transfers.** Pinned H2D is 9.4 GB/s and D2H 10.6 GB/s. A 4 KiB copy plus sync takes
  16 µs. This makes O(E) per-step transfers costly at millions of edges: `[E,4]` up and `[E,3]`
  down cost about 17 ms per step at 6M edges.
- **Determinism.** Repeated launches are bitwise identical.

### E1: custom TPC kernels

- **Basic route works.** A glue library that exports `GetKernelGuids`, `InstantiateTpcKernel`,
  `GetShapeInference` and `GetLibVersion` is prepended to `GC_KERNEL_PATH`. Its kernel runs
  inside a GEMM → custom → GEMM graph with relative error 3.6e-7 against float64.
- **Load order.** The host process `dlopen`s the glue library before `synInitialize`, so the
  graph compiler and the host share one instance and one ELF registry.
- **Runtime-registered kernels.** An ELF registered at run time and selected by a variant key in
  the node's user params gives bitwise the same results as the embedded one. This is the route
  for model-specialised kernels compiled at load time with tpc-clang.
- **Recipe serialisation.** A recipe written with `synRecipeSerialize` replays in a fresh process
  with no glue library: kernel binaries travel inside the recipe, so a disk cache works.
- **No C++ runtime in the glue.** The glue libraries depend only on libc, so they cannot clash
  with whichever libstdc++ the process has loaded.

### E2: TPC memory access

| Pattern | Result |
|---|---|
| Contiguous copy, 1 GiB each way | 1.29 TB/s read+write |
| Row gather by scalar index (`s_i32_ld_g`), 256 B / 512 B / 1 KB / 2 KB rows | 0.53 / 0.67 / 0.98 / 1.92 ns per row (up to 2.1 TB/s) |
| Spline rows, 1280 columns × 4 coefficients per edge, one 64-column block per index-space member | 24 ns/edge (0.85 TB/s), latency bound |
| Same, interleaved `[row][block][4][64]` layout | 24 ns/edge (layout is not the limit) |
| Same, one member covers all 20 blocks of its edges (block count a compile-time constant) | **9.0 ns/edge (2.27 TB/s)** |
| Row and t formed from r on the scalar unit, one block per member | 36 ns/edge (longer dependency chain) |

**Decisions:**
- **Kernel shape.** An index-space member owns a chunk of edges and loops over all channel and
  radial-column blocks with compile-time trip counts. That keeps enough independent loads in
  flight to reach near-peak HBM bandwidth. Model-specialised kernels are the main path.
- **Per-edge interval data.** Spline row and t are computed once per edge per step by a small
  edge kernel and read with scalar loads.
- **Float-to-int conversion.** `(int)x` rounds to nearest on TPC. Interval location must correct
  it to floor.
- **Radial path.** The fused spline path (R0) evaluates 1280 columns in about 9 ns/edge. That is
  close to the estimate for the low-rank MME path (R1: GEMM at 3.3 ns/edge plus writing and
  re-reading R), and R0 needs no `[E, n_out]` buffers. R0 is the default candidate; E4 compares
  them inside the real conv kernels.

### E3: conv forward kernel (in progress)

**Tools:**
- `bench/gaudi/gen_conv.py` generates a model-specialised TPC-C conv forward kernel from an
  exported `conv` op:
  - CG coefficients, block offsets and trip counts are compile-time constants;
  - an index-space member is (receiver chunk, instruction group, 64-channel block);
  - groups pack instructions so their output rows fit a register budget of accumulators;
  - per edge, the kernel loads the sender, spline row, t and the needed Y components as scalars,
    forms the `CG·Y` products on the scalar unit, loads each sender row once, evaluates the
    spline columns inline and does one vector-scalar MAC per (M, m1) pair.
- `bench/gaudi/e3_conv.py` runs the kernel on a random receiver-sorted graph through
  `bench/gaudi/run_node` and checks it against a float64 numpy reference.

**Results, MACE-MP-0 medium layer 2** (10 instructions, 86 triples, 40 output rows, C=128):
- **Correct:** maximum relative error 4.7e-7 to 5.9e-7 against float64.
- **Speed:** 10k atoms × 60 neighbours (600k edges): **20.4 ns/edge** with register budget 21
  (2 groups × 2 channel blocks) and explicit MACs. A budget of 16 gives 29.1 ns/edge, 28 gives
  22.0, and a single group (spilling) gives 29.0. The number of receiver chunks (96–1536) makes
  no difference.

**Compiler findings:**
- tpc-clang does not contract `a*b + c` into `mac`, even with `-ffp-contract=fast`. The generator
  emits `v_f32_mac_b(x, scalar, acc, 0, 1, 0)` explicitly. That took the group-0 edge loop from
  98 to 70 VLIW bundles and its spills from 20 to 2.
- `-O3` takes over 150 s to compile, which is too slow for load-time specialisation. `-O2` takes
  about 0.3–0.4 s.
- Interleaving two edges per iteration (`--unroll 2`) is 1.3–1.7× slower. Not yet understood.

**Open.** Each member-edge costs about 200 cycles against 70 bundles, so the loop is limited by
the exposed latency of the per-edge dependent loads (scalar index, then sender row and spline
rows). Candidates, to try next:
- prefetch the next edge's scalars (software pipelining by register rotation);
- one member covering both channel blocks with VLM accumulators, so per-edge scalar work and
  `CG·Y` happen once per edge;
- precomputed per-edge `CG·Y` products;
- Y formed from the unit vector on the scalar unit.

At 20 ns/edge, the layer-2 forward alone would take about 120 ms at 6M edges. The full step
needs roughly another 2–3× from this kernel family to reach the A100-class target.

## MACE-MP-0 medium inventory

`python -m bench.op_inventory model.tmace` prints this for any exported program.

- **Checkpoint:** `2023-12-03-mace-128-L1_epoch-199.model`, sha256 `01bfe221…35845`.
- **Op kinds:** 9, the same as the `residual` synthetic case: embed, radial, elem_linear, linear,
  conv, symcon, add, act, energy.
- **Radial:** Bessel ×10 basis, polynomial cutoff p=5, r_max 6 Å. Two MLP groups `[10,64,64,64,n]`
  with n = 512 and 1280. The last layers are affine, so both groups are eligible for R1.
- **Conv layer 1:** `128x0e` → 16 output rows; 4 instructions, 16 CG triples. Its input depends
  only on species, so it has no sender-gradient pass.
- **Conv layer 2:** `128x0e+128x1o` → 40 output rows; 10 instructions, 86 triples, 76 (M, m1) pairs.
- **Symmetric contraction:** 16 input components, correlation 3. L=0 has 165 monomials; L=1 has
  416 monomials (layer 1 only).
