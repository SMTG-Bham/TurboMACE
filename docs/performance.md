# Performance

HIP #218 avoids four redundant topology H2D submissions on stable host graph generations, while preserving per-call positions/shifts and output readback. Copy-count reductions alone are not a speed claim: the [MI210 report](../bench/baselines/hip-host-uploads-2026-11/REPORT.md) records whole-compute/ASE wall time, atom-steps/s, native peak/RSS and the unchanged124-case 3% gate. Observed ASE median falls1.555%, but the unaffected negative-version compute control also falls2.706%; the original timing magnitude is not isolated. Minimal candidate-before-baseline confirmation also lowers graph/ASE medians2.135%/1.878%. Both orders use the same small synthetic fixture; no universal percentage is claimed. Pinned staging and further batching remain separate alternatives until profiling justifies them.

Resident `torch_op.energy` requests energy and forces during forward, saves its own force output,
then performs a Torch gather/multiply in backward. Compare forward-plus-backward with direct resident
energy/force inference on the same graph; include Torch-owned saved outputs separately from native
capacity. It introduces no new native kernel or implicit host staging; first/new topology may block.
The four MI210 wrapper comparisons pass the unchanged 3% cutoff (-0.256% to +0.199%);
see the [cost and ownership scope](../bench/baselines/hip-autograd-2026-11/REPORT.md).

HIP multi-GPU inference (#246, MI210-qualified) partitions independent structures by atom count and executes each device in a separate thread. Matched trained fp64 spline runs on two MI210 GPUs scale 1.800x for eight 128-atom structures and 2.066x for 32; the [report](../bench/baselines/hip-multigpu-2026-11/REPORT.md) gives wall time, throughput, memory and cold diagnostics. Scaling requires enough work per device; thread scheduling and host neighbor construction can dominate small batches. Report whole-call wall time, atom-steps/s and both per-device and summed native peak memory; do not equate the sum with total process VRAM.

Dynamic LibSci HIP cold table builds serialize batched host MLP evaluations across engines and OpenMP workers. Measure this first-call cost separately from cached-table throughput; the lock is outside ordinary GPU computation. Compare one and two devices with identical source, runtime and BLAS settings.
MI210 validation scope and measured costs: [integrated qualification report](../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


HIP receiver tiling on MI210 (#214/#228/#230): explicit receiver slices can reduce tile-arena intermediates; keep trades retained backward values for less recomputation, while lazy lists trade list memory for per-tile rebuilding and synchronization. Exact radial Wm/dWm, geometry and virials remain full-graph, so no whole-device memory reduction is promised. Kept-value logical bytes overlap node_values and must not be added to owned totals. Required hardware evidence includes same-node 30+ call wall/event time, atom-steps/s, owned peak and host RSS against untiled/keep/replay baselines with the unchanged 3% gate; measured costs and memory tradeoffs are recorded in the integrated report.

HIP host dispersion on MI210 (#215): the explicit correction runs synchronously on the host after ordinary HIP host-array readback. It reuses existing host geometry and adds no geometry download; total call time includes native host D3/D4 and its cache/EEQ work. `TM_PROFILE=1` separates host dispersion stages. The integrated report records controlled wall time, atom-steps/s, native GPU-owned peak and host RSS, profile staging/readback/host work, and scopes >3% cost against the same uncorrected HIP workload.

This page gives typical speeds, the published comparison with other tools, and how to choose settings for
speed and memory. All numbers are indicative: each comes from one machine, one model and one kind of
structure.

The [controlled HIP host-workflow comparison](../bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes the 3% gate on MI210 for 124 recorded graph/e2e/ASE and batch cases. Radeon timing remains unqualified.
The generic engine uses eager execution, host-built graphs, strict hipBLAS and GPU kernels adapted
from the existing CUDA implementation. JIT and graph replay remain disabled; receiver tiling is explicit and off by default; the convolution
sender uses block barriers. The synthetic-model numerical suite passed on MI210 (`gfx90a`,
ROCm 6.3.4). Compiler/host checks are not inference benchmarks, and CUDA-versus-AMD timings on
different hardware do not satisfy the 3% regression gate.

A [controlled MI210 baseline](../bench/baselines/hip-mi210-controlled-2026-11/REPORT.md) now records
124 graph/e2e/ASE cases and 12 per-op profiles on an exclusive ARCHER2 node. Its measurements
provide the reference for the matched host-workflow comparison above.

HIP `compute` batches use an automatic native-memory budget, or an explicit `max_atoms` limit.
Budgeting adds one free-memory query to a multi-structure submission; single structures avoid it.
The bound limits retained workspace but can add launches and host graph construction. Benchmark
both small and large batches in `e2e` scope when changing it; graph-scope timings bypass this policy.
An initial 4096-atom cap cut owned GPU memory roughly in half but slowed 8192-atom batches by 4-8%.
The accepted budget instead reserves 20% of free memory, with the conservative per-atom estimate and
typed allocation recovery. An explicit `max_atoms` remains available for a lower memory target.

The [workflow archive](../bench/baselines/hip-host-workflows-2026-11/REPORT.md) also measures HIP
Vibrations using a synthetic constrained-water model, comparing serial and batch-eight force
submissions on the same candidate. It records workflow/force wall time, atom-steps/s and host/device
peak memory. These measurements do not predict trained-model throughput or displacement convergence.

The same archive covers HIP Phonons on a synthetic periodic carbon cell. Across both workflows,
batch-eight force submissions improve atom-steps/s by 5.47-5.67x and full-workflow throughput by
3.86-4.08x versus serial submissions on the same candidate. This is not a comparison against a
previous HIP displacement release. Existing CPU parity and batch-invariance gates pass; raw reports
retain wall times, atom-steps/s, owned device peaks and process RSS.

HIP host spline construction now uses the C++ compiler's OpenMP runtime on GNU
as well as Clang hosts. Set `OMP_NUM_THREADS` within the allocated CPU count.
Tables are prepared lazily: compare fresh-process `first_call_seconds`, alongside
`setup_seconds` and peak host RSS, at the same thread count. `TM_PROFILE=1` reports
column-scale, grid-search and fill phases separately from device layout/upload.
The [controlled MI210 extraction report](../bench/baselines/hip-host-tables-2026-11/REPORT.md) passes
all 124 fresh matched warm cases (largest slowdown 1.493%) and 18 cold comparisons. Cold first-call
medians improve 0.921–94.244%; at 16 threads NonLinear fp64 falls from 13.309124 to 0.766104 s.
OMAT fp32 at 16 threads falls from 6.701963 to 0.604263 s while pre-validation peak host RSS rises
from 2449.195 to 2735.430 MiB (+286.234 MiB / 11.687%). Owned GPU peaks match in all pairs.
RSS includes libraries, workspace and allocator retention; this is an explicit measured host-memory
tradeoff, not a table-only allocation claim. Cold runs are phased old-before-new, with temporal drift
as a limitation; separate profiles explain table phases without replacing unprofiled timing.

The [CPU extraction report](../bench/baselines/cpu-host-tables-2026-11/REPORT.md) records 2,086 passes,
561 skips and a matched four-case warmed 3% gate on portable base ISA. Its startup diagnostics
retain the initial exact-fp64 outlier and interleaved recheck; this is CPU preservation evidence,
separate from the integrated HIP results above. Radeon execution remains unqualified.

HIP interaction-layer checkpointing is available explicitly through
`model.engine.checkpointing=True`, or by opting into `auto_checkpoint=-1` for memory-based
selection. Both remain off by default on HIP. It reduces retained node intermediates by
replaying their producers before backward; graph and radial buffers are unchanged. Measure
`node_arena_used` and fresh allocated capacities after `release_workspace()`, alongside owned
device peak, host RSS and 30+ warmed wall-time calls. AMD savings and recomputation cost are
recorded in the [MI210 checkpoint report](../bench/baselines/hip-checkpoint-2026-11/REPORT.md):
10.881–13.104% replay overhead, 36.066% arena reduction, but only 3.518–3.535% total-owned savings
in exact mode or 27.554–28.238% in spline mode. Exact radial buffers retain most of the footprint.
This opt-in cost exceeds 3% and is justified by measured memory reduction and calibrated automatic
success where the off path raises typed OOM; the independent default-off warm124 gate passes.
Host RSS is a same-process lifetime peak, not independent off/on host allocation measurement.
The 512 MiB-reserve pressure cases do not qualify recovery from a process-aborting HSA exhaustion.

Experimental ROCm resident tensors, reusable outputs, caller streams and prepared graphs are
MI210-qualified. The integrated report separates copy/latency/memory measurements for
host arrays, ordinary resident inputs, reused outputs and prepared topology, including first/rebuild
cost and steady-state calls. Graph rebuild currently uses the host sorter, which reads indices back;
prepared repeated calls avoid edge-array submissions. Features validate scalar values on the caller
stream; no feature-array readback is used. Warmed untiled cached topology has no traced copy/sync/allocation API calls over30 calls; first/new/default-negative topology setup may block. Representative host/prepared timing is reported separately from final default regression checks.

## Initial MI210 measurements

On 11 November 2026, one ARCHER2 MI210 in a shared `gpu-shd` allocation ran a synthetic residual
model with 512 atoms and 11,166 edges. These are graph-scope energy/force/stress measurements:
host transfers and output allocation are included, neighbour construction is excluded, and the
graph cache is enabled. Each case used one host thread, three warm-up calls and seven samples
of five iterations. All four cases passed their accuracy checks and bitwise-repeat checks.

| Precision / radial | Median wall time (ms/call) | Atom-steps/s | Owned device peak (MiB) | Process RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| fp64 / spline | 5.590493 | 91,584 | 20.428 | 1,991.988 |
| fp64 / exact | 6.137866 | 83,417 | 67.655 | 1,992.176 |
| fp32 / spline | 4.688341 | 109,207 | 10.984 | 1,996.961 |
| fp32 / exact | 5.181005 | 98,823 | 34.598 | 1,995.691 |

Owned device peak counts native `DeviceBuffer` capacities; it excludes hipBLAS, runtime/driver,
pinned and external allocations. Process RSS was sampled before oracle evaluation and includes
Python/PyTorch imports and setup. The result, native build provenance, numerical-test log and
profile are retained in `bench/baselines/hip-mi210-2026-11/`.
The shared-node run establishes an initial measurement, not the idle, controlled baseline/candidate
comparison required by the 3% gate. It does not qualify Radeon/wave32 performance.

## Typical speed

**Single-point evaluations** (energy, forces and stress, steady state):

| Hardware | Model | System | TurboMACE | Compared with |
| --- | --- | --- | --- | --- |
| A100 80 GB, fp32 | MACE-OMAT-0 medium | SrTiO3, 40,000 atoms | 522k atom-steps/s on a prepared graph, 480k with the GPU neighbour list | 2.3x symmetrix-xl 0.1.2 (ASE, same GPU), 5.7x mace-torch + cuEquivariance 0.13 |
| A100 80 GB, fp32 | MACE-OMAT-0 medium | SrTiO3, 40,000 atoms in LAMMPS, 1 GPU | 471k atom-steps/s | 2.1x symmetrix-xl 0.1.2, 4.6x mace-million (ML-IAP) |
| A100 80 GB, fp64 | MACE-OMAT-0 medium | SrTiO3, 40,000 atoms | 240k atom-steps/s with the GPU neighbour list (251k on a prepared graph) | 2.6x symmetrix-xl 0.1.2 (ASE) |
| A100 40 GB, fp64 | MACE-OMAT-0 medium | SrTiO3, 1080 atoms | 148k atom-steps/s through torch-sim | 2.5x symmetrix-xl 0.1.1 serial |
| A100 40 GB, fp32 | MACE-OMAT-0 medium | SrTiO3, 1080 atoms | 203k atom-steps/s; 280k batched x8 | 1.9x and 2.6x symmetrix-xl serial |
| 16 Ice Lake cores, fp64 and fp32 | MACE-OMAT-0 medium | SrTiO3, 40-10985 atoms | see "CPU engine on Ice Lake" below | see "Other codes on the CPU" below |
| M1 Max, 10 threads, fp64 | MACE-MP-0 medium | 64-1000 atoms | | |
| M1 Max GPU (Metal), fp32 | synthetic 128-channel model | diamond, 1728 atoms | 84k atom-steps/s | |

"Atom-steps/s" is atoms times evaluations per second, counting every atom of a batch. The M1 Max rows await a new
archived run (#354) before they carry comparison figures again.

**Polar models** (MACE-POLAR-1-S, energy, forces and stress through the ASE calculators, `bench/polar.py`; a
workstation shared with other jobs, so indicative). k-space: rattled NaCl; real space: a cluster of 64 water
molecules.

| Hardware | Precision | NaCl 64 | NaCl 512 | NaCl 1728 | water 192 |
| --- | --- | --- | --- | --- | --- |
| RTX 4080 SUPER | fp32 | 2.3 ms (14x) | 5.2 ms (12x) | 15.9 ms (11x) | 6.6 ms (5.9x) |
| RTX 4080 SUPER | fp64 | 12.4 ms (4.0x) | 54 ms (3.1x) | 160 ms | |
| 16 desktop cores | fp32 | 23 ms (8.3x) | 77 ms (10.6x) | | 85 ms (5.6x) |
| 16 desktop cores | fp64 | 78 ms (3.6x) | 152 ms (10.4x) | | 129 ms (6.6x) |

In brackets: how many times longer mace-torch 0.3.17 takes on the same device and precision (it ran out of GPU
memory for 1728 atoms in fp64). The GPU rows (6 November, after the k-space power tables) are medians of six
runs alternated with the previous build; mace-torch is the median of five calls (`--repeat 20`; the default
times only two, which still include warm-up, and the CPU rows are from such a run). The electrostatics are
float64 in both precisions, so they weigh most on GPUs with slow float64 such as the RTX 4080. The power tables
and the reorganised k-space kernels cut them from 32 to about 5 ms of GPU time in the 1728-atom fp32 step, which
went from 42 to 16 ms (2.6x; 2.4x at 512 atoms, 1.24x at 1728 atoms in fp64, where the float64 network
dominates). Their cost grows with the square of the atom count, as in mace-torch ({doc}`guide/polar`).

The three A100 80 GB rows come from the same-hardware competitor matrix (9 November 2026, TurboMACE main at #88, one A100-SXM4-80GB node type for every package, fidelity checked against mace-torch fp64 before timing where a reference exists). `bench/baselines/compete-2026-11/REPORT.md` has every table, the scope of each number (graph, end to end, ASE or LAMMPS), the competitors that could not be run, and what is not verified.

**First call.** Loading a model builds the spline tables and, on CUDA, compiles kernels specialised for the
model. For MACE-OMAT-0 medium this takes about 0.45 s on 16 CPU cores (SrTiO3, 40 atoms, one Ice Lake socket,
OpenBLAS; #314 in `CHANGELOG.md`) and about 1.4 s on CUDA (fp32, A100,
empty kernel cache; the NVRTC programs are compiled in parallel from the start of the first call, beside the
table build, `TM_NVRTC_THREADS`), once per process. Warm up before timing anything. On CUDA the compiled kernels
are cached on disk (`TM_KERNEL_CACHE`), which takes the compile off the first call of every later process (0.6 s
instead of 1.4 s at 40 atoms; 12 s before the programs were compiled in parallel). The multi-node kernels used
from 8192 atoms are compiled in the background after the first large call, so a process that makes several large
calls waits for that compile (about 9 s) when it exits. The
table build runs on OpenMP threads; with one core (for example a job that leaves `OMP_NUM_THREADS=1`) it
takes about 5.9 s for MACE-OMAT-0 medium with three elements (the same #314 measurement).

**Host-array calls at 40-1080 atoms.** `compute(atoms)` and the ASE calculator add the neighbour list, host transfers and the Python layer to the engine call. MACE-OMAT-0 medium on an A100-80, fp32, per call (engine call alone in brackets): 135 atoms `compute` 1.68 ms and ASE 1.11 ms (0.71), 320 atoms 2.11 and 1.54 ms (1.11), 1080 atoms 3.85 and 3.28 ms (2.76); fp64 1080 atoms 6.17 and 5.64 ms (4.98). Transfers are packed into one copy each way (`TM_PACKED_IO`), the GPU list of `compute()` is one block for up to 4096 atoms (`TM_NL_FUSE_SMALL`) and the ASE calculator keeps its skin list in the engine, so a step stages only positions and cell. An unchanged and a slightly moved structure cost the same in the ASE calculator (the list is reused); `skin=0` rebuilds the list every call (2.5 ms at 135 atoms). `turbomace.md` avoids the host layer altogether.

### CPU engine on Ice Lake

One Ice Lake socket of an exclusive node, MACE-OMAT-0 medium on SrTiO3, energy, forces and stress on a prebuilt
graph (no neighbour list, no Python front end), measured with the controlled procedure of #283
(`scripts/cluster/cpu_gate.slurm`). The tables below are generated from the archived set by `python -m bench.report`.

```{include} _generated/cpu.md
```

### Other codes on the CPU

No other code was re-measured for these pages after the CPU roadmap (#281). The last same-node comparison is the
run of 4 November 2026 (`bench/baselines/plan-2026-11/REPORT-CPU2.md`): TurboMACE main of that day (with the
`TM_CONV_SKIP` skin-edge fix; the report records no commit), before every change of the roadmap, against
Symmetrix-XL 0.1.1 (untuned) and mace-torch, on an Ice Lake 8360Y node, MACE-OMAT-0 medium on rattled SrTiO3,
16 threads, energy, forces and stress through the ASE calculators (ASE scope, not the graph scope above). Two streams
ran at once on the two sockets, so its pinning differs from the one-socket tables above, and its times must not be
divided by theirs. In that run TurboMACE was 1.06-1.22 times as fast as Symmetrix-XL above about 300 atoms and
0.77-0.98 times as fast at 5-200 atoms, and 63 times (fp64) and 77 times (fp32) as fast as mace-torch at
1000-10000 atoms. The report found no 2x result and calls the earlier, larger ratios not reproducible.

## CPU types measured

Every CPU number in these pages comes from Intel Xeon CPUs. Measured on main c6f5b6b (#315; exclusive node, one
socket pinned, MACE-OMAT-0 medium on SrTiO3, energy, forces and stress on a prebuilt graph; full tables, method
and provenance in `bench/baselines/cpu-types-2026-11/`). This main predates the edge-tiled convolution (#316) and
the NUMA-split schedule (#298), so the times are higher than now; for Ice Lake on present main see "CPU engine on Ice
Lake" above. The ratios between CPU types and modules are those of c6f5b6b:

| CPU | Module chosen | ms per call, 1080 atoms, 16 threads (fp64 / fp32) | 1 thread (fp64 / fp32) |
| --- | --- | --- | --- |
| Xeon Platinum 8360Y (Ice Lake) | `v4` | 72.8 / 41.1 | 1054 / 589 |
| Xeon Platinum 8480CL (Sapphire Rapids) | `v4` | 67.8 / 38.8 | 1037 / 572 |
| Xeon Platinum 8570 (Emerald Rapids) | `v4` | 60.4 / 34.7 | 954 / 523 |

- On Sapphire and Emerald Rapids the automatic module (`v4`) is the fastest at every size and thread count:
  `TM_ISA=v3` is 3-10% slower and `base` 1.6-1.8x slower. On Ice Lake `v4` is fastest too, except on 16 threads at
  40 atoms (`v3` 6% faster in fp64, 11% in fp32) and 320 atoms in fp32 (3%).
- fp32 takes 0.53-0.64 of the fp64 time on all three.
- The linear-layer kernel (`TM_LIN_KERNEL`) and the symmetric-contraction chunk widths are the fastest settings
  on all three.
- The modules use 256-bit vectors. A `v4` rebuilt with 512-bit vectors was 4-8% faster in fp64 on Emerald Rapids
  (0-4% on Sapphire Rapids) but 12-35% slower in fp32, and slower in both precisions on Ice Lake, so it is not
  shipped (`TODO.md`).

**Not measured:** AMD CPUs (Zen 2-5; `_isa.py` picks `v4` on Zen 4 and later and `v3` on Zen 2/3 without
timings), x86 CPUs without AVX-512, aarch64 servers (Graviton, Ampere; only the `base` build exists there) and
Apple Silicon CPUs.

## Batched relaxation and MD

`turbomace.relax` and `turbomace.md` (see {doc}`guide/relax` and {doc}`guide/md`) against the same work done
through torch-sim (driving TurboMACE or mace-torch) and ASE (one structure at a time), on the same
structures, model, precision and settings. Times are wall clock including neighbour lists. The tables and
plots below are generated from the archived results by `python -m bench.report`.

```{include} _generated/benchmarks.md
:relative-images:
```

## Path-integral MD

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
fp32, liquid-density water, one RTX 4080 SUPER, 0.25 fs, PILE-L, skin 1.0 Å, best of three 200-step runs):

| Water box | Beads | ms per step | Bead-atom steps/s | Host syncs per step | Classical MD, P replicas (ms) | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 32 molecules (96 atoms) | 8 | 1.52 | 5.1e5 | 0.56 | 1.25 | 1.22 |
| 32 molecules | 32 | 4.19 | 7.3e5 | 0.76 | 4.01 | 1.04 |
| 64 molecules (192 atoms) | 8 | 1.97 | 7.8e5 | 0.50 | 1.71 | 1.15 |
| 64 molecules | 32 | 5.66 | 1.1e6 | 0.72 | 6.41 | 0.88 |
| 32 molecules, PLUMED restraint | 8 | 1.52 | 5.1e5 | 1.17 | 1.25 | 1.22 |
| 32 molecules, PLUMED restraint | 32 | 3.98 | 7.7e5 | 1.25 | 4.00 | 1.00 |

- **Remaining syncs:** they come from neighbour-list rebuilds, every 10-15 steps here. Bead momenta have
  variance `m P kB T`, so beads move about `sqrt(P)` times faster than atoms; this is why `pimd`'s default skin is
  1.0 Å, twice that of `turbomace.md`. In these runs a 0.5 Å skin was 3-14% slower, and equal at 128
  molecules x 32 beads.
- **Profiling:** `pimd(..., return_stats=True)` reports `host_syncs`, `chunks`, `replays` and per-stage times.
  The stage times sync the device at every stage, so use them to profile, not to time a run.
- **A/B switches:** `TM_PIMD_GRAPH=0` and `TM_PIMD_SYNC=1` turn the graphs and chunks off; the trajectories are
  the same bit for bit.
- **Shared neighbour searches:** `TM_PIMD_CENTROID=1` searches once per walker and replicates centroid
  candidates across beads. This is opt-in: it shortens many rebuilds, but extra candidates can increase force
  time and memory. Compare full runs using `bench.pimd --neighbor-list bead|centroid`; the
  [13 November measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/pimd-neighbors-2026-11/REPORT.md)
  record both costs, rebuild frequency and the tested CPU/CUDA scope.

## Choosing settings for speed

| Setting | Faster choice | Cost |
| --- | --- | --- |
| `precision` | `"fp32"`: 1.3-2x on GPUs; on the CPU see "CPU engine on Ice Lake" (summary) | errors of about 1e-7 eV/atom and 3e-6 eV/Å ({doc}`accuracy`) |
| `radial` | `"spline"` (default) | `"exact"` is 1.7-2.0x slower on the CPU (MACE-OMAT-0 medium, Ice Lake) and 2x on CUDA |
| `model.engine.tf32 = True` | CUDA fp32: dense layers 10-15% faster | errors of about 1e-3 relative |
| Batching | Give `relax`, `md` or `compute` many structures at once | none; small structures gain most |
| `skin` (`relax`, `md`, ASE, torch-sim) | default `0.5` Å: the neighbour list is rebuilt only when needed | `0` rebuilds every call |
| Front end | `turbomace.relax` / `turbomace.md` | ASE drives one structure at a time with Python overhead per step |
| Threads (CPU) | `OMP_NUM_THREADS` = physical cores of the job; the engine's graph build also uses them from 32768 atoms or edges (`TM_PARALLEL_GRAPH`). Several models in one process: give each its own count with `load(..., num_threads=n)` or `model.num_threads` (#314, {doc}`reference/configuration`). The BLAS library is kept at one thread inside engine calls whatever its own setting (OpenBLAS, MKL, BLIS, FlexiBLAS) | |
| OpenMP wait policy (CPU) | leave `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT` unset (libgomp's default: spin, then sleep). `active` and a large spin count are within about 1% of it (5-1080 atoms, 1-16 Ice Lake cores, #300 and #286); `passive` and `GOMP_SPINCOUNT=0` are slower: +14 to +62% at 5-40 atoms on 16 threads (#286), +9 to +20% at 1080 atoms on 64-72 threads (#285), 0 to +3.5% at 10985 atoms | `active` keeps idle threads spinning, which slows other work sharing the cores |
| CPU module | automatic: the baseline x86-64 build takes 1.6-1.8x the time of the automatic `v4` on Sapphire and Emerald Rapids (main c6f5b6b, "CPU types measured"); for Ice Lake on present main see "CPU engine on Ice Lake" | see `TM_ISA` in {doc}`reference/configuration` |

Small structures on the CPU (MACE-OMAT-0 medium, Ice Lake, 16 threads, 3-200 atoms; measurements in
`bench/baselines/cpu-small-systems-2026-11/small-systems.md`): 16 threads is the fastest of 1-16 from 10 atoms; at 3-5
atoms 8 threads is faster (5 atoms: 8% in fp64, 21% in fp32). The wait-policy row above covers `OMP_WAIT_POLICY` and
`GOMP_SPINCOUNT`: leave both unset. Of a 40-atom ASE step in fp64 (4.7 ms) the Python and neighbour-list side is about
0.5 ms (ASE's `check_state` 0.17 ms). On a two-socket node, 36 threads run 9-18% faster spread over both sockets
(18 + 18) than on one full socket, which runs at its power limit; do not bind the memory of a two-socket run to one node
(up to +23% at 98415 atoms; see "Running across two sockets" below). Efficiency at 72 threads is 52-67% of one
thread's rate (`bench/baselines/cpu-thread-scaling-2026-11/thread-scaling.md`, #285).

On the CPU the convolution reads materialised edge weights where they are stored (#291, `TM_CONV_INPLACE=0` copies
them per edge as before): the attention block's edge-MLP output and, with `radial="exact"`, the exact radial weights.
Bit-identical; an attention model is 1.2-3.0% faster per call and MACE-OMAT-0 medium with `radial="exact"` 4.2-4.3%
in fp64 at one thread (320-1080 atoms, Ice Lake; under 1% at 16 threads). The spline path is unchanged.

With `radial="exact"` the CPU keeps only the input of each radial network's last layer per edge and evaluates the last
layer for a block of one atom's edges just before the convolution or density sum reads them (#296; `TM_REX_BLOCK=0`
keeps every edge's weights as before). On MACE-OMAT-0 medium (SrTiO3, exclusive Ice Lake node, job 61737196) calls are
23-34% faster and the exact path costs 1.67-2.00x the spline path instead of 2.43-2.79x at 320-10985 atoms; peak memory
at 10985 atoms is 3.3 GB instead of 23.7 GB in fp64 and 1.9 GB instead of 12.1 GB in fp32. There is no memory budget
and no slower per-edge fallback any more. Results change at rounding level and do not depend on the thread count.

The CPU convolution's forward pass works on tiles of a node's edges (#316, `TM_CONV_TILE=0` for the per-edge kernel):
the output rows of an instruction stay in registers across 8 (fp64) or 16 (fp32) edges, and the spline weights are
evaluated from the table row inside the kernel. Results are bit-identical. MACE-OMAT-0 medium on SrTiO3, exclusive Ice
Lake node (job 61814599), per call against main:

| build, threads | fp32 | fp64 |
|---|---|---|
| default (v4), 1 and 16 threads, 40-10985 atoms | -8.5 to -11.3% | -5.0 to -7.1% |
| default (v4), 36 threads, 320-10985 atoms | -5.7 to -8.3% | -4.5 to -5.4% |
| v3, 16 threads, 320-10985 atoms | -6.5 to -7.0% | -3.5 to -4.3% |
| base, 16 threads, 320-1080 atoms (kernel forced on) | -3.8 to -4.1% | +6.0 to +6.8% (off by default) |

At 1080 atoms the conv forward goes from 22.9 to 18.8% of a 16-thread fp64 call (15.7 -> 12.2 ms) and from 23.9 to
16.4% in fp32 (9.9 -> 6.2 ms). Other models, 16 threads, 320-1080 atoms: 16 channels -12 to -13% (fp64) and -19%
(fp32), l = 2 features at 64 channels -3% and -9%, `radial="exact"` -0.5 to -1.0% and -3%, an attention model -0.3%
and -1.5 to -2.0%; a `max_ell` 4 model keeps the per-edge kernel (no change).

Subnormal weights (CPU). Some trained models hold weights so small that they are subnormal numbers (below 2.2e-308
in fp64, 1.18e-38 in fp32), and on x86 CPUs arithmetic whose result is subnormal runs far slower. MACE-MPA-0 medium
has 3217 of them in fp64. The CPU engine sets such weights to zero when it loads a model (default since 14 Nov 2026),
which gave the same energy, forces and stress bit for bit on that model; with them flushed its fp64 calls were
17.5-19.9% faster than with them kept on an exclusive Ice Lake node (SrTiO3, 320 and 1080 atoms, 1 and 16 threads,
AVX-512 build; the second interaction's linear layer `msg1` alone 10-13x faster), and 5-6% in the baseline build
(shared node). fp32 is not affected (within 0.6%): the float conversion already makes most of them zero, and the 513
that stay subnormal in fp32 cost nothing measurable. `TM_FLUSH_SUBNORMAL=0` set before loading keeps the stored
values, and the engine then warns that the model has them ({doc}`reference/configuration`). MACE-OMAT-0 medium and
MACE-OFF23 small and medium have none.

Small and mid-size systems on CUDA (under 1280 atoms) replay a captured CUDA graph automatically when the
neighbour list is reused (MD and relaxation with a skin), which removes kernel launch overhead; batching many small
structures is still much faster than calling them one by one. The internal neighbour graph is built on the GPU from
about 60 atoms per call.
Tiled gradient schedules that build sender lists or receiver sub-blocks during execution require host
synchronization and run directly, with a notice, even when `TM_GRAPH=1`. Host-offload statistics under
`TM_DEBUG` have the same restriction. Stored-list tiles, untiled receiver chunks and energy-only calls remain
eligible for replay. The direct path retains the selected memory plan and numerical work.
`turbomace.md` on CUDA also lets steps run ahead of the host and checks the neighbour-list skin once every few
steps (`TM_MD_SYNC`, trajectories unchanged): on an A100 a 64-atom MACE-OMAT-0 medium NVT step went from 1.30 to
1.03 ms in fp32 (84 instead of 67 ns/day at 1 fs), 135 atoms from 2.00 to 1.72 ms.
Its integrator half then replays as CUDA graphs (`TM_MD_GRAPH`, bit-identical): 64 atoms 0.92 to 0.63 ms per step in fp32 and 0.90 to 0.78 in fp64 (with `TM_TAIL_SMALL`) (the engine call is 0.42 / 0.57 ms); larger cells are bound by the engine.
Single steps, rebuilds and the engine's input and output buffers join the graphs (`TM_MD_GRAPH_SINGLE`, `TM_MD_REBUILD_CACHE`, `TM_STATIC_IO`, all bit-identical; interleaved A/B on one A100 node): 64 atoms 0.595 to 0.549 ms per step in fp32 and 0.748 to 0.704 in fp64, 135 atoms 1.034 to 0.962 and 1.366 to 1.291, 8 x 60 atoms 1.945 to 1.862 and 3.150 to 3.066, 1080 atoms 3.518 to 3.445 and 5.773 to 5.692.
The two integrator halves of those step graphs are two fused kernels instead of about 35 small ones (`TM_MD_FUSED`, bit-identical; interleaved A/B on one A100 node): per step 64 atoms 0.561 to 0.521 ms in fp32 and 0.703 to 0.657 in fp64, 135 atoms 0.950 to 0.910 and 1.278 to 1.239, eight 60-atom systems 2.54 to 1.74, 1080 atoms unchanged (the engine call is 0.40 / 0.55 ms at 64 atoms, 0.77 / 1.08 at 135).
The fused kernels by ensemble (#122; MACE-OMAT-0 medium, A100-80, median of three interleaved repeats in one job, 61440653; ms per step, `TM_MD_FUSED=0` -> default): fp32 64 atoms NVE 0.472 -> 0.452 (-4.1%), Bussi 0.551 -> 0.531 (-3.6%), Berendsen 0.512 -> 0.495 (-3.2%), Langevin 0.514 -> 0.481 (-6.5%); 135 atoms NVE -2.8%, Bussi -2.0%, Berendsen -2.4%, Langevin -4.0%; eight 60-atom systems -1.1 to -1.2% (Langevin -2.4%); fp64 64 atoms -3.2% / -2.3% / -2.4% / -5.6%, 135 atoms -2.2% / -1.4% / -2.0% / -2.9%, eight 60-atom systems -0.7 to -0.9% (Langevin -1.6%). Bussi and Berendsen gain less than Langevin because their post half keeps the torch kernels. In this job the unfused eight-system fp32 step was 1.72 ms (2.54 in the job that added the kernels), so there the kernels now save 1-2%, not 31%; not investigated why the unfused path is faster now.
Small-cell engine and chunk planning (round small-md-2, bit-identical, interleaved A/B on one A100 node): the ZBL repulsion runs one block per node up to 4096 nodes (`TM_ZBL_BLOCK`), the node-energy op is two kernels (`TM_ENERGY_FUSE`) and `md` plans its speculative chunks with factor 1.0 up to 256 atoms (`TM_MD_PLAN_SAFETY`); per MD step in fp32 64 atoms 0.499 to 0.478 ms, 135 atoms 0.886 to 0.849, eight 60-atom systems 1.695 to 1.669 (fp64 0.641 to 0.619, 1.215 to 1.177, 2.916 to 2.889); the engine call is 0.398 to 0.390 ms at 64 atoms and 0.754 to 0.724 at 135 in fp32.
On CUDA, `turbomace.relax` replays the L-BFGS step and the `ExpCell` cell algebra as CUDA graphs on batches padded to a
few bucket shapes, so refills reuse them (`TM_PY_GRAPH`, `TM_PY_GRAPH_PAD`): 256 mixed structures with L-BFGS and a
variable cell relax at 2413 instead of 1906 structure steps per second in fp32 on an A100 (FIRE 5118 instead of 4771).
The neighbour-list rebuilds of `turbomace.relax` (a variable cell cannot reuse the search's host preparation) got 3 ms cheaper at ~100 systems per batch (`TM_NL_PREP`, identical edges): 256 structures with a variable cell relax 2-6% faster (FIRE fp32 6128 to 6479 structure steps per second, L-BFGS 2977 to 3100).
A rebuild's host window then fell from 1.7-2.0 to 1.2-1.3 ms (#118: the drivers' batches take the fused search, the skin reference uses the search's host inverses, and `prepare_graph` lost its own synchronisation; identical results): 256 structures relax 2.8-4.6% faster (FIRE with a variable cell, L-BFGS at a fixed cell, fp32 and fp64), NPT MD of 64 small cells 1.7-3.0% faster, fixed-cell NVT 1.0%. Building the search's bin table in one native call instead of numpy (`TM_NL_TABLE`, identical edges) takes another 0.15 ms off each rebuild (window 1.02-1.17 ms) and 0.8-1.3% off the 256-structure relaxations.
Refills of `turbomace.relax` got cheaper and deterministic (`TM_REFILL_FAST`, `TM_REFILL_RULE`; A100, 256 mixed structures with a variable cell, interleaved A/B, median of three runs): the refill path alone (identical results bit for bit) is 1.9-2.9% faster at one batch and 3.9-6.4% faster when a 1200-atom budget makes the queue refill (FIRE and L-BFGS, fp32 and fp64), the modelled `refill="auto"` rule (same batches in every run; refills 95 -> 21 in FIRE, 81 -> 18 in L-BFGS) adds up to 5% (one batch) and 10% (budget), the two together are +1.7 to +5.6% and +4.1 to +11.3% on structure steps per second. The automatic atom budget of `relax`, `md` and `compute()` was 13.5k atoms in both precisions (the model had no `precision` attribute, and the constants were 12x and 5x the measured working set of 0.205 MB/atom in fp32 and about 0.85 MB/atom in fp64); with the measured values 2048 mixed structures relax 6-9% faster in fp32 and 2-5% in fp64, 4096 structures 16% (L-BFGS) to 68% (FIRE) faster, and `compute()` of 4096 structures 13% (fp32) and 7% (fp64) faster.
The per-structure sums of `turbomace.relax` and `turbomace.md` run in a fixed order on CUDA, so identical runs repeat bit
for bit (`TM_DET_SUM=0` restores the atomic sums for comparisons); at a fixed amount of work this costs at most 1.1% per
relaxation step (L-BFGS with `ExpCell`, fp32; FIRE and fixed cells 0-0.6%) and nothing measurable per MD step.

Small graphs on CUDA split each node's edges in the convolution forward pass over up to four warps (`TM_FWD_J`,
`TM_FWD_JW`), so the pass fills more of the GPU: on an A100 a MACE-OMAT-0 medium call is 9-11% faster at 64-135
atoms in both precisions (64-atom NVT step 0.997 -> 0.933 ms in fp32, 1.149 -> 1.041 ms in fp64; 135 atoms 1.715 ->
1.567 and 2.112 -> 1.926 ms) and 5% faster for 8 x 60 atoms in fp32; from about 500 atoms (fp64) or 1000 (fp32)
the kernel is unchanged.

Small graphs on CUDA also run each linear layer as one kernel per pass instead of one cuBLAS GEMM per path and
element (`TM_LIN_SMALL`, up to 1280 atoms in fp32 and 512 in fp64): on an A100 a MACE-OMAT-0 medium call is about 30%
faster at 64-135 atoms in fp32 (GPU time 0.642 -> 0.435 ms at 64 atoms), 6-10% at 480-512 atoms, and 10% faster at
64-135 atoms in fp64. A later tile retune (fp32 4 x 4 outputs per thread, half-size K chunks, at most two thread blocks
per SM) took a further 4-5% off the call at 64 atoms to 1080 atoms in fp32 and 3-4% at 64-135 atoms in fp64 (Si 64
fp32 0.420 -> 0.404 ms, fp64 0.570 -> 0.548 ms; SrTiO3 135 fp32 0.848 -> 0.816 ms, fp64 1.165 -> 1.128 ms).

In fp64 on CUDA, the convolution's backward passes are tuned automatically (`TM_CONV_SPLIT`): the sender pass
runs as two kernels, each over part of the paths, from about 4000 atoms, and the receiver pass works on one
channel per thread where it would take two. MACE-OMAT-0, MPA-0 and MACE-OFF23 medium calls are 4-7% faster from
10k atoms to 1M, MACE-OFF23 small 2-3%; at 1000 atoms and below the device time is the same or lower. fp32
keeps its kernels (splitting was slower there).

On CUDA the convolution's receiver pass also writes each edge's contribution to dE/dH into an edge-sized buffer
when there is room for it beside the call's plan, and the sender pass only sums those rows per sender
(`TM_CONV_GHBUF`; 2 KB per edge in fp32 and 4 KB in fp64 on MACE-OMAT-0 medium). On an A100-80 this makes
MACE-OMAT-0 medium calls 9-17% faster from 135 atoms to 1M in fp32 and to 400k in fp64 (MACE-OFF23 medium
8-15%, MPA-0 medium 17%, MACE-OFF23 small 14% at 100k). Larger untiled calls run it in blocks of receivers,
tiled ones per tile, and in blocks of receivers inside a tile when a tile's rows do not fit (1M atoms fp64: 5.25 -> 4.47 s per call; 2M atoms fp32: 13%); near the capacity limit it is off. The buffer is never counted
when the engine decides to tile or checkpoint, so the largest system that fits is unchanged.

fp64 spline tables on CUDA store each row as two planes, the (a, b) coefficients of every column and then the
(c, d) coefficients (`TM_SPLINE_PLANES=0` for the interleaved layout), so each 16-byte coefficient load of a warp
reads one contiguous span: 2-3.5% faster per fp64 call on MACE-OMAT-0 medium from 1000 to 1M atoms, results
bit-identical.

The fp64 CPU engine reads a packed copy of its spline table (#294, `TM_SPLINE_PACK=0` for the double table): per
column and interval the coefficients A and B in double and C and D (the t^2 and t^3 terms) in float, 24 bytes
instead of 32. The grid search and the stored-table error include the float rounding, so `spline_tol` holds as
before; results move by the spline tolerance (another grid), not beyond the fp64 targets. MACE-OMAT-0 medium on
SrTiO3, exclusive Ice Lake node: 6.1-7.0% faster per fp64 call from 40 to 10985 atoms on 1 and 16 threads, conv
forward 13% and backward 7% less (1080 atoms, 16 threads). B stays double: in float its rounding (6e-8 of dR/dr
at every knot) used most of the default tolerance, and the packed table was refused on MACE-OMAT-0 medium.

The CUDA convolution finds each edge's spline row and interval once per pass group instead of in every kernel
(`TM_CONV_LOC=0` for the old kernels): a small kernel writes the row index and the interval parameter of every
edge of the call or tile (12 bytes per edge in fp32, 20 in fp64) before the forward pass and once before the two
backward passes, which then read them. MACE-OMAT-0 and MPA-0 medium calls are 4-5% faster from 10k atoms to 1M
(fp32 and fp64, tiled runs included), 2-4% at 1000 atoms; MACE-OFF23 small 2-4% at 10k atoms. Results are
bit-identical.

## Running across two sockets

A server with two processor sockets has two **NUMA nodes**: each socket has its own memory, and a core reads
memory attached to the other socket more slowly than its own. Linux places each page of memory on the node of the
thread that writes it first (**first touch**), unless `numactl` sets another policy.

Measured on the CPU engine (#298; MACE-OMAT-0 medium, SrTiO3 at 1080, 10985 and 98415 atoms, energy, forces and
stress, fp64 and fp32, an exclusive node with two Ice Lake 8360Y sockets of 36 cores, jobs 61810041 and 61822804;
details in `bench/baselines/cpu-numa-2026-11/numa.md`):

- **Do not bind the memory of a two-socket run to one node.** With `numactl --membind=0` and 72 threads a call
  takes 8-23% longer (fp64 16% at 10985 atoms, 23% at 98415).
- The default (local first touch) and `numactl --interleave=all` give the same time, within 1% (one noisy case 4%).
  The engine's working memory is first written by its worker threads, so it is already spread about evenly over
  both nodes.
- Since #298 the convolution, the largest part of a call, gives each NUMA node's threads their own contiguous part
  of the atoms first (`TM_CONV_NUMA`, {doc}`reference/configuration`). With 72 and 64 threads over both sockets
  and the edge-tiled forward kernel on (#316), a call is 3.2-4.1% faster at 10985 atoms and 6.3-6.7% at 98415 in
  fp64, and 2.6-3.5% and 4.3-5.1% in fp32, than with `TM_CONV_NUMA=0` (job 61837666; before #316: 2.4-2.7%,
  6.1-8.2%, 1.4-1.7% and 2.6-3.9% against main, job 61822804); 1080 atoms was unchanged (measured before #316). The
  results are the same bits. On one socket nothing changes.
- Placing each part of the working memory on the node whose threads use it was tried and gave nothing measurable on
  top of that (it is not in the engine).
- Two separate processes, one per socket, each with 36 threads on its own node's cores and memory, compute
  10-17% more structures per second than one process with 72 threads over both sockets (10985 and 98415 atoms;
  each call takes longer, since it has half the cores). For many independent structures, such as a screening
  run, one process per socket is the faster layout.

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

With fewer threads than cores, spread them over both sockets (36 threads as 18 + 18 were 9-18% faster than one
full socket in #285, which runs at its power limit), for example with `OMP_PROC_BIND=spread`.

## Order of the atoms in the input

On the CPU, large structures run faster when their atoms are **ordered spatially**. That means atoms that are
close in space are also close in the list of atoms: their indices are close. The neighbours of an atom then sit
near each other in memory, so the engine finds their data in the cache instead of fetching it from main memory.
The order does not change the results beyond rounding.

Measured on the CPU engine (#301; MACE-OMAT-0 medium, SrTiO3 at 10985 and 98415 atoms, fp32 and fp64, 1 and 16
threads, one Ice Lake 8360Y socket, job 61719593):

- Atoms in random order are 15-35% slower per call than the same atoms in spatial order. Almost all of the
  difference is in the backward pass of the convolution.
- A supercell in lattice order is already within 3% of the best order measured. Re-sorting it gains nothing
  worth having.
- Not measured: fewer atoms, other structures (molecules, liquids, surfaces), other models, more than 16
  threads or two sockets, other CPUs, and the GPU backends.

Input that is usually ordered already:

- a supercell made by repeating a cell, for example ASE's `atoms * (n, n, n)` or `atoms.repeat((n, n, n))`.
  The same holds when the repeated cell itself is unordered: a shuffled 135-atom cell repeated to 10985 or
  98415 atoms was within 3% of the best order.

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
  million 9.8 s with 8k-atom tiles, 10.0 million 26-31 s (see below), 12.0 million 35.1 s with every tile kept;
  untiled 400k atoms 0.87 s (4.7e5). Above about 2 million atoms the layers cannot keep their values on the device
  and recompute their conv tile by tile in the backward pass, unless they keep the output of each conv's first
  consumer in pinned host memory (`TM_TILE_HOST`; the copies run beside the computation and the results are
  identical). That costs host memory: 16 KB per atom for OMAT-0 medium for every tile kept (153 GiB at 10 million
  atoms for all of them). By default it uses at most a quarter of the host memory available to the process
  (`TM_TILE_HOST_MB` sets another budget), keeps as many tiles as that holds and is off below a quarter of the
  tiles. 10.0 million
  atoms in a job with 240 GB of host memory: no host keep 31.3 s per call; the default budget (59 GiB, 39% of the
  tiles) 29.2 s; every tile (`TM_TILE_HOST=1`, 153 GiB) 25.9 s. The pinned buffer is allocated at once (`TM_HK_SYNC=0`: in the background while the first calls replay), so the first call keeps too; it is touched and registered in 128 MiB chunks beside the first call (`TM_HK_PROGRESSIVE`), so the call does not wait for it (10.0 million atoms with the default budget: first call 28.2 s, later calls 25.7 s). A job with
  about 128 GB gets a budget under a quarter of the tiles and runs without it. Set `TM_TILE_HOST=0` to give no host
  memory to it.
- **Host offload** is automatic too: when no tile size fits, each tiled layer's input features wait in pinned
  host memory during the layer's backward pass (`model.engine.host_offload`, identical results). MACE-OMAT-0
  medium fp32 then needs about 3.3 KB of device memory per atom instead of 4.6, so one 80 GB A100 runs 25
  million atoms of SrTiO3; it costs 2.5 KB of host memory per atom (64 GB at 25 million atoms) and about 1% of
  speed at the same tile size (the copies from host memory run beside the computation). Near the limit the
  first call may use smaller tiles than later ones: the tile size grows once the free memory at the end of a
  call is known (24.1 million atoms: first call 90 s, later calls 85 s; 25.0 million 109 s and 90 s; 25.74 million 128 s and 123 s, three calls in a row: `compute()` returns torch's cache before staging a large call's inputs, since the last call's outputs left a forces-sized block of it reserved, #115). In fp64 the limit is about 13.0 million atoms (6.4 KB of device memory per atom). `md` and `relax` take the same counts-only graph from 2^21 atoms (10 million atoms 29.0 s per MD step against 30.8 s with stored edges; 20 million atoms run, stored edges fail at 16 million; the skin list holds at most 2^31 edges, about 22 million atoms). On a shared node, ask the scheduler
  for that much host memory.
  An offload estimate can temporarily materialise the edges of a counts-only graph, even if the host-memory
  guard later declines offload. A fully tiled regenerating plan frees those arrays and restores counts-only
  state; later calls using the same graph materialise them again if their geometry plan needs stored edges.
  `memory_report()["graph_counts_only"]` reports the current state, not how the graph was originally built.
- **`model.engine.checkpointing = True`** recomputes each layer's internals during the backward pass:
  about 1.3x less memory per atom, about 8% slower, identical results. With tiling turned off (`auto_tile = False`) a
  call that would not fit checkpoints by itself (`model.engine.auto_checkpoint`, default automatic): MACE-OMAT-0
  medium fp32 then needs about 54 KB per atom instead of 70.
- **Spline tables** have a budget (by default 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 2 GiB on
  the CPU, 512 MiB on Metal; `load(..., spline_mem_budget=bytes)` changes it). Models whose radial functions
  depend on the element pair (MACE-OMAT-0, MACE-MPA-0) need tables per pair of elements present, so many
  elements in one structure grow them. Over budget, CPU and CUDA fall back to `radial="exact"` with a warning
  (slower), and Metal raises an error. On CUDA, tiled convolutions and density sums compute radial weights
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

The CPU NonLinear density-gradient determinism fix has a four-case A/B report
in `bench/baselines/cpu-nl-gate-2026-11/REPORT.md`. All cases pass the 3% gate;
reported workspace/arena memory is unchanged in the fp64/fp32 spline profiles.
The report retains raw samples, per-operation profiles, compiler identity/flags,
library hashes and the measured timing variation.

The repository's benchmark suite times fixed workloads with seeded synthetic models, so it needs no model
download:

```bash
python -m bench.suite run --config bench/configs/smoke.json --output smoke.json --require-all
python -m bench.suite run --config bench/configs/cpu.json --model /path/to/model.tmace --output cpu.json
```

`python -m bench.compare_serial` and `python -m bench.compare_batched` compare TurboMACE with mace-torch
(and symmetrix-xl, if installed) on your own model; `bench/README.md` describes every tool and the archived
result sets.

The [CUDA capture compatibility check](../bench/baselines/cuda-graph-capture-2026-11/initial.json) compares
8 residual/attention cases at 1080 atoms on an A100, with bit-identical outputs and unchanged sampled peak
GPU memory. Two short stored-list runs exceeded 3%; the retained
[longer recheck](../bench/baselines/cuda-graph-capture-2026-11/recheck.json) uses 100 warm-up and 400 measured
calls per process in ABBA order and changes wall time by +0.02% (residual fp32) and -0.004% (attention fp64).
The other six initial cases remain within the 3% slowdown gate. Lazy-list and receiver-subblock cases
compare the fix's direct fallback against `TM_GRAPH=0`, because baseline capture fails for those schedules.
