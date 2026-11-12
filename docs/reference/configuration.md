| `TM_ENERGY_FUSE=0` | CUDA: the node-energy op (`CEnergy`) as one forward kernel (`k_energy_fwd`: the scaled readouts' sum, `k_energy_final` and the further `k_energy_add` terms per node) and one backward kernel (`k_energy_bwd`: every input's `y += a x`) instead of memset + one `k_axpy` per input + `k_energy_final` + `k_energy_add`s and one `k_axpy` per input (9 launches of 1.4-1.8 us at 64 atoms); same per-element arithmetic, bit-identical. OMAT-0 medium A100 call: Si 64 fp32 -1.3%, SrTiO3 135 -0.7%; the synthetic 1000-atom bench model -1.0%. The residual add's backward stays two `k_axpy`: fusing it made the NVRTC symcon kernels 8-36% slower at 1000 atoms fp32 (+4.5% per call, cause not found). `0` the separate launches (A/B, round small-md-2; the integers 1 and 2 select the forward or the backward half only) |

HIP host-array `version` is also the ownership key for topology uploads (#218): nonnegative versions promise unchanged species/system/sender/receiver values at fixed dimensions, while negative versions always rebuild. This adds no option or environment variable. Positions/shifts remain per-call values; errors/release/resident or prepared entry force restaging. MI210 correctness/direct-copy and strict124 checks pass; whole-call graph/ASE medians are lower in both measured orders, with the scope recorded in the report.

HIP `MultiGPU.load(..., devices=["hip:0", "hip:1"])` selects independent host-inference devices (#246, qualified on MI210). Default discovery uses PyTorch-visible devices, including ROCm; explicit HIP devices do not require Torch. Mixed HIP/CUDA models are rejected. No new environment setting is introduced.
HIP automatically serializes cold batched host spline evaluations only when the resolved `cblas_dgemm` library is dynamic LibSci. This introduces no option or environment setting; cached-table GPU calls remain parallel. Static/unknown providers retain the existing path.
MI210 validation scope and measured costs: [integrated qualification report](../../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


Pending HIP qualification: `engine.tile_rows` is nonnegative (default 0); `auto_tile` only accepts false. `keep_tiles` accepts -1 (automatic, default), 0 (replay) or 1 (keep). `lazy_tile_lists` accepts explicit 0 (default eager) or 1 (lazy); -1 is unsupported. `tile_lists_lazy` reports the active list strategy. Positive tiles require `TM_PLAN` enabled. CUDA tiling defaults and environment controls are unchanged; HIP does not opt into `TM_TILE_KEEP` automatically. See [compute](../guide/compute.md) for retry and memory-report semantics.

On MI210 (#215), `dispersion=Dispersion(...)` explicitly selects host D3/D4 alongside HIP host-array inference. It requires the selected CPU extension to have host dispersion compiled, and adds correction after HIP output readback. `TM_PROFILE=1` reports its host stages; `TM_EEQ_MAX_BYTES` also limits host D4 for a HIP model. No resident correction or silent fallback is provided.
| `TM_ZBL_BLOCK=0/1` | CUDA: ZBL pair repulsion (`CZbl`, `k_zbl` / `k_zbl_blk` in `cuda_radial.cu`). Default: graphs up to 4096 nodes run one block of 128 threads per node (`k_zbl_blk`: thread t evaluates the node's edges t, t + 128, ... at once; the forward adds the values in the order of the warp kernel through shared memory, the backward writes each edge's gradient once). A ZBL evaluation is ~2 us of double-precision exp/pow, so the warp-per-node kernel's 3-4 serial rounds, each as slow as its slowest lane, took 18 us per call at 135 atoms (`k_zbl_blk`: 7 us). OMAT-0 medium A100 call: SrTiO3 135 fp32 -2.9% (fp64 -1.9%), Si 64 -0.3%. `0` the warp-per-node kernel, `1` the block kernel at any size. Bit-identical (`tests/backends/cuda/test_cuda_small_kernels.py`; A/B, round small-md-2) |
| `TM_MD_PLAN_SAFETY=f` | `turbomace.md` speculative chunks: the factor of `_plan_chunk` (a chunk stops where the bound's extrapolated growth times `f` reaches the skin; default 1.0 up to 256 atoms per batch, else 1.5). A chunk cut short costs a host synchronisation (~0.1 ms of idle GPU), an undone step a whole engine call; fp32 A100 Si 64 -2.7% and SrTiO3 135 -0.9% per MD step (fp64 -2.1% / -0.6%, 8 x 60 atoms 0), trajectories bit-identical (A/B, small-md-2) |
| `TM_ZBL_BLOCK=0/1` | CUDA: ZBL pair repulsion (`CZbl`, `k_zbl` / `k_zbl_blk` in `cuda_radial.cu`). Default: up to 4096 nodes one block of 128 threads per node (`k_zbl_blk`: thread t evaluates the node's edges t, t + 128, ... at once; the forward adds the values in the order of the warp kernel through shared memory, the backward writes each edge's gradient once), because a ZBL evaluation is ~2 us of double-precision exp/pow and the warp-per-node kernel's 3-4 serial rounds took 18 us per call at 135 atoms (SrTiO3 135 fp32 call -3.9% with `TM_ENERGY_FUSE`, ZBL alone -3.0%; `k_zbl_blk` 7 us); `0` the warp-per-node kernel, `1` the block kernel at any size. Bit-identical (`test_cuda_small_kernels.py`; A/B, small-md-2) |
| `TM_ENERGY_FUSE=0` | CUDA: the node-energy op (`CEnergy`) and the residual add's backward (`CAdd`) as one launch each (`k_energy_fwd`: the readouts' sum, `k_energy_final` and the further `k_energy_add` terms per node; `k_energy_bwd`: every input's `y += a x`) instead of memset + one `k_axpy` per input + `k_energy_final` + `k_energy_add`s forward and one `k_axpy` per input backward (~9 launches of 1.4-1.8 us at 64 atoms: call -1.1%); same per-element arithmetic, bit-identical (A/B, small-md-2) |
# Options and environment variables

Every setting a user can change, in one place. Defaults are shown in the tables; the guide pages explain
when to change them.

## Loading a model

`turbomace.load(path_or_program, device="cpu", radial="spline", spline_tol=1e-7, elements=None,
precision="fp64", dispersion=None, spline_mem_budget=None)`

| Option | Values | Default | Effect |
| --- | --- | --- | --- |
| `device` | `"cpu"`, `"cuda"`, `"cuda:N"`, `"metal"`, `"hip"`, `"hip:N"` | `"cpu"` | Backend. `"cuda"` / `"hip"` mean index 0; HIP is experimental. Metal needs a macOS build and `precision="fp32"`; `"mps"` is not accepted (use `"metal"`). |
| `precision` | `"fp64"`, `"fp32"` | `"fp64"` | Precision of the network values and spline tables. Positions and outputs stay float64 (except resident Metal tensors). |
| `radial` | `"spline"`, `"exact"` | `"spline"` | Splined radial functions, or the radial network evaluated directly (CPU, CUDA and HIP). |
| `spline_tol` | float | `1e-7` | Target error of the spline tables relative to each column's maximum. Ignored with `"exact"`. |
| `spline_mem_budget` | bytes | per device | Largest size of the spline tables: CUDA/HIP 1/16 of GPU memory, between 512 MiB and 4 GiB; CPU 2 GiB; Metal 512 MiB. |
| `elements` | atomic numbers | none | Prepare for these elements in advance. Tables are always built for the elements present, so this only avoids a rebuild when a new element appears later; extra elements cost table memory. |
| `dispersion` | `None`, `turbomace.Dispersion(...)` | `None` | D3(BJ) or D4 correction on CPU/CUDA models and explicitly on the host with HIP (MI210-qualified) ({doc}`../guide/dispersion`). |

Invalid values raise `ValueError`; a CUDA device in a build without CUDA raises `RuntimeError`.

`"hip"` / `"hip:N"` selects experimental AMD inference through the separate `_hip` extension, in
fp64/fp32 with exact or spline radial evaluation. Missing/broken extensions raise `RuntimeError`;
older foundation-only extensions raise `NotImplementedError`. There is no CPU/CUDA inference fallback.
The build option/environment variable `TURBOMACE_HIP=ON` defaults to `OFF` and requires Linux,
ROCm/hipBLAS/hipCUB and explicit `CMAKE_HIP_ARCHITECTURES`. Host arrays and CPU tensors with explicit
Cartesian-shift graphs remain supported without ROCm Torch. Rebuilt extensions additionally expose
experimental resident `cuda:N` tensors, reusable outputs, caller streams and prepared/image geometry
behind `resident_api_version=1`, `has_resident`, `has_caller_streams`, `has_prepared_graph` gates.
These new capabilities await GPU qualification; older extensions reject them explicitly.
Resident calls require ROCm PyTorch and matching native/runtime major/minor; see {doc}`../guide/compute`.
`torch_op.energy` also uses this resident route for first-order position derivatives. Geometry and
forces remain float64 in both feature precisions; the returned energy/position gradient follow the
position tensor's dtype. Shifts/cells/charges are fixed inputs; higher derivatives are rejected.
HIP uses eager, untiled execution without JIT, TF32 or graph replay. Checkpointing is opt-in;
its HIP default remains off. MI210 qualification covers the recorded 512 MiB-reserve typed-OOM windows; extreme-exhaustion HSA abort is outside recovery.
Other CUDA-specific engine options are not exposed by the HIP binding. Portable fusion/spline controls and
`TM_PLAN`/`TM_PROFILE` apply. See {doc}`../getting-started/installation`.
HIP spline-table construction uses the C++ host compiler's OpenMP runtime when
`TURBOMACE_OPENMP=ON` and OpenMP is found, including GNU hosts. `OMP_NUM_THREADS`
sets its thread count; one thread or an OpenMP-disabled build keeps construction serial.
Numerical qualification is scoped in {doc}`../accuracy`, including the unresolved trained-model findings.
The [MI210 host-workflow comparison](../../bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes its 124-case 3% gate on `gfx90a`/ROCm 6.3.4. Radeon/wave32 execution remains unqualified.

HIP Vibrations and Phonons accept native HIP models through the host force workflow. Their `max_atoms` and
`max_batch` options bound force submissions; persistent checkpoints fingerprint the HIP extension
build. Existing constraint and model-feature restrictions apply. See {doc}`../guide/vibrations`.

## Per call

`model.compute(atoms, forces=True, stress=True, node_energy=False, max_atoms=None)`, and the graph-level
`compute_graph(..., forces=True, virial=True, node_energy=False, features=None)` and
`compute_torch(..., forces=True, virial=True, node_energy=False, features=None, check_geometry=False)`:

| Option | Effect |
| --- | --- |
| `forces`, `stress` / `virial` | Skip forces or stress to make the call cheaper. |
| `node_energy` | Also return per-atom energies, in input atom order. |
| `max_atoms` | CUDA/HIP `compute`: atoms per engine call (default estimated from free GPU memory; reduced after an out-of-memory error). HIP applies it at every batch size; CUDA uses it from 128 atoms. A larger single structure is evaluated alone. |
| `features` | Per-system features (total charge, spin) for models that use them; `compute` reads them from `atoms.info`. |
| `check_geometry` | CUDA `compute_torch`: synchronise and raise geometry errors (default asynchronous and trusting). |

HIP batches use native `hipMemGetInfo`, including memory used outside TurboMACE, without a Torch CUDA
allocator query. The initial untiled estimate reserves 20% of the free memory, budgets 4.8 MB per atom
in fp64 or 1.2 MB in fp32, and caps a chunk at 131072 atoms. This is a conservative heuristic, not a
model-specific capacity guarantee; explicit positive `max_atoms` overrides it. Single structures
avoid the query because they cannot be split. Only the native `turbomace._hip.OutOfMemoryError`
(`RuntimeError` subclass) triggers workspace release and retry; unrelated runtime errors propagate.
After the first allocation failure, remaining structures are grouped by their exact species sets, in
first-seen group order. Retry chunks stay within a group and discard unused species tables; completed
structures are not recomputed. Per-system features travel with their structures, and results are restored
to the original structure and atom order. One structure gets a single retry with its own species before an allocation failure
propagates. This is reactive grouping, not a prediction of spline-table capacity. An empty input list returns
float64 arrays with shapes `(0,)` for energies/per-atom energies, `(0, 3)` for forces and `(0, 3, 3)`
for stresses, including only requested outputs. Batches preserve structure and atom order.

The adapters ({class}`~turbomace.ase.TurboMACECalculator`, {class}`~turbomace.torchsim.TorchSimModel`) accept a
loaded model or a path; `radial` and `spline_tol` apply only to a path, and a value that conflicts with a
loaded model raises `ValueError`. Both take `skin` (default 0.5 Å). See {doc}`../guide/interfaces`.

The options of `relax`, `md`, `search`, {doc}`vibrations and phonons <../guide/vibrations>`, `MultiGPU`
and the constraints are listed on their guide pages and in the {doc}`API reference <api>`.

## Engine settings

Set these on `model.engine` after loading; they persist for that model.

| Attribute | Backend | Default | Effect |
| --- | --- | --- | --- |
| `tf32` | CUDA fp32 | `False` | TF32 tensor cores for dense layers: faster, about 1e-3 relative error. |
| `checkpointing` | CUDA | `False` | Recompute layer internals in the backward pass: about 1.3x less memory, about 8% slower, identical results. |
| `auto_checkpoint` | CUDA | `-1` (automatic) | Checkpoint (as `checkpointing`) a call that runs untiled, e.g. with `auto_tile = False`, when its plan does not fit in device memory; `0` never, `1` always. Identical results to `checkpointing`; `checkpoint_active` says what the last call did. |
| `checkpointing` | HIP | `False` | Recompute interaction-layer internals for backward. Explicit `True` takes precedence over `auto_checkpoint`. No replay is needed for energy-only calls. MI210 measured costs/savings and calibrated typed-OOM recovery are recorded in the checkpoint qualification report; no universal exhaustion recovery is claimed. |
| `auto_checkpoint` | HIP | `0` (off) | `-1`: select checkpointing when the untiled memory estimate does not fit; `0`: do not select it automatically; `1`: always select it when forces/virials are requested. Fixed-size decisions are cached; resetting this property or releasing workspace refreshes them after external allocations change. `TM_AUTO_CKPT` does not change the HIP default. |
| `checkpoint_active` | HIP | read only | Checkpoint mode selected by the most recent native call. With explicit `checkpointing=True`, this remains true on energy-only calls even though they need no backward replay. |
| `auto_tile` | CUDA | `True` | Run interaction layers over blocks of atoms when a system does not fit in memory. |
| `host_offload` | CUDA | `-1` (automatic) | Tiled runs: keep each tiled layer's input features in pinned host memory during the layer's backward pass, which frees about 2.5 KB of device memory per atom (MACE-OMAT-0 medium, fp32) for as much host memory, at about 1% of speed (the copies from host memory overlap the computation; `TM_H_PREFETCH=0` turns that off). Automatic: only when no tile size fits without it and host memory has room; `0` never, `1` always. Identical results; `host_offload_active` says what the last call did. Not used with domain decomposition. |
| `tile_rows` | CUDA | `0` (automatic) | Fix the tile size. |
| `memory_report()` | CUDA, CPU, HIP | | Memory by category; CUDA includes held/planned exact-radial bytes. HIP categories overlap; `_hip.memory_stats(device)` reports owned totals/peaks. |
| `release_workspace()` | CUDA, CPU, HIP | | Free per-call buffers. HIP refreshes automatic checkpoint/keep choices and retains cached model inputs. |
| `set_options(spline, tol, mem_budget, rmin=0.4)` | all | | Change the radial mode, tolerance and budget after loading (rebuilds the tables). |

CUDA `memory_report()` includes `radial_exact_held`: the capacities of the exact-radial weight buffers and
shared forward scratch. It overlaps `op_workspaces` and `radial_exact_scratch`; do not add it to those categories.
`radial_exact_planned` is the raw byte requirement of the current plan, using its actual largest tile and
full-graph weights for any untiled consumers. Held bytes can exceed planned bytes because buffers keep capacity
and allocation headroom. Switching back to splines releases the per-view weights before table upload; the
shared scratch remains allocated.

## Warnings and fallbacks

When TurboMACE takes a slower path than the one you asked for, or a spline table misses its accuracy target,
it emits a `turbomace.TurboMACEWarning` (a `UserWarning`) once per message and model. `model.notices` lists
the messages so far.

| Where | Condition | What happens |
| --- | --- | --- |
| CPU | Spline tables over the memory budget | The exact radial network is used (about 1.6x slower for MACE-OMAT-0 medium; very large systems more). |
| CUDA | Spline tables over the memory budget | The exact radial network on the GPU (about 2x slower). Tiled convolutions and density sums compute per-tile weights; untiled consumers, including some layers of partially tiled attention models, still need graph-sized weights and can limit system size. The planner accounts for both. With receiver tiling off (`tile_rows = 0` and `auto_tile = False`, or `TM_REX_VIEW=0`) a system that cannot fit fails at once with an out-of-memory error that names the remedies. |
| CUDA | Graph replay requested for a tiled gradient schedule with lazy sender lists, per-tile receiver blocks, or host-offload statistics under `TM_DEBUG` | Execute directly with the same memory plan and numerical work; warn once per model. `TM_GRAPH=0` does not warn. |
| Metal | Spline tables over the memory budget | `RuntimeError`: raise `spline_mem_budget` or `spline_tol`. |
| CUDA | A layer is too large for the model-specialised kernels, or their compilation fails | Generic kernels, several times slower. |
| Metal | A layer exceeds the specialisation limits or shader compilation fails | Generic kernels, slower. |
| CPU | `TM_ISA` requests a module the CPU or build does not support | The baseline module (1.4-1.7x slower). |
| all | The spline tables miss `spline_tol` (for example because of float32 rounding) | The tables are used; the message gives the error reached. |
| CPU, D4 | More than 10,000 atoms | Warning about the dense charge solver's cost ({doc}`../guide/dispersion`). |

Choices you make yourself (`radial="exact"`, `TM_JIT=0`) do not warn. To turn the warnings into errors, or
hide them:

```python
import warnings
import turbomace

warnings.simplefilter("error", turbomace.TurboMACEWarning)
# or
warnings.simplefilter("ignore", turbomace.TurboMACEWarning)
```

## Environment variables

Set these before starting Python (they are read once per process).

| Variable | Effect |
| --- | --- |
| `OMP_NUM_THREADS` | CPU threads. |
| `TM_PROFILE=1` | Print the time of every operation to standard error (CPU, CUDA, Metal), and the stages of CPU dispersion. Disables CUDA graph replay. |
| `TM_DEBUG=1` | Print spline table sizes, kernel choices and memory details. |
| `TM_PLAN=0` | CPU/CUDA/HIP: give values separate buffers instead of the lifetime-planned arena; also disables CUDA tiling. CPU planner comparisons retain exact outputs in both precisions. For debugging and comparisons. |
| `TM_OVERWRITE=0` | CPU: zero gradients and accumulate every contribution instead of letting the first writer overwrite. Results remain exact with the default path, including NonLinear density gradients. For comparisons. |
| `TM_ISA=base\|v3\|v4` | x86-64 CPUs: force the baseline, AVX2 (`v3`) or AVX-512 (`v4`) build of the CPU engine. Default: the best the CPU supports. |
| `TM_JIT=0` | CUDA and Metal: use the generic kernels instead of compiling model-specialised ones (slower; for debugging). |
| `TM_KERNEL_CACHE=dir` | CUDA: directory of the on-disk cache of compiled model-specialised kernels. Default `$XDG_CACHE_HOME/turbomace/kernels`, else `~/.cache/turbomace/kernels`; `TM_KERNEL_CACHE=0` turns the cache off. Entries are keyed by the kernel source, GPU architecture, compiler options and NVRTC version, so the directory can be shared between models, GPUs, processes and MPI ranks; unreadable or corrupt entries are recompiled. Delete the directory to clear it. |
| `TM_GRAPH=0` / `TM_GRAPH=1` | CUDA: disable graph replay, or request it for every compatible schedule. Default: on for systems under `TM_GRAPH_MAX` atoms (1280). A graph is captured on the second call with the same neighbour list, so MD and relaxation with a skin list replay it, while `compute()` with a new list every call runs directly. Tiled gradient calls with lazy sender lists, per-tile receiver blocks, or host-offload debug statistics require host synchronization and run directly with a notice, including with `TM_GRAPH=1`. Stored-list tiles and energy-only calls remain eligible. |
| `TM_GRAPH_MAX=n` | CUDA: atoms below which graph replay is automatic (default 1280; `256` gives the rule before November 2026; for comparisons). |
| `TM_DEVICE_GRAPH_EDGES=n` | CUDA: build the internal neighbour graph on the GPU from `n` edges (default 4096); smaller graphs are built on the host. Identical results; for comparisons. |
| `TM_GRAPH_SCRATCH=0` | CUDA: the GPU graph build allocates its scratch memory on every build instead of keeping it (slower; identical results; for comparisons). |
| `TM_GRAPH_PREP=0` | CUDA `prepare_graph` (the graph the relax and MD drivers hand to the engine at each rebuild) on graphs built on the GPU: read the width of the image indices with a synchronisation of its own after packing them, and free the edge permutation at every rebuild, as before (A/B). Default: the graph check, which already synchronises, also reads the width, and the permutation's buffer is kept for the next build of graphs up to 2^19 edges; `prepare_graph` 0.30-0.37 to 0.18-0.19 ms per rebuild. Same graph and shifts bit for bit. |
| `TM_SPLINE_PLANES=0` | CUDA fp64: store spline rows interleaved per column ([n_out][4], two 16-byte loads per column at a 32-byte stride) instead of two planes ((a, b) of every column, then (c, d)); for comparisons. Results are bit-identical; the planes are 2-3.5% faster per fp64 call on MACE-OMAT-0 medium. fp32 always uses one float4 per column. |
| `TM_CONV_LOC=0` | CUDA: the specialised convolution kernels locate each edge's spline row themselves instead of reading the per-edge locations (row index and interval parameter, 12 bytes per edge in fp32, 20 in fp64, for the call's edges or a tile's) that a small kernel writes before each pass group; for comparisons. Results are bit-identical; the default is 4-5% faster per call on MACE-OMAT-0 medium from 10k atoms. |
| `TM_CONV_SPLIT=0/1` | CUDA: how the convolution's backward passes run. Default (automatic): fp64 only, the sender pass as one specialised kernel per group of paths from 4096 atoms per call or tile (`TM_CONV_SPLIT_MIN`; `TM_CONV_SPLIT_REGS=n` limits it to kernels needing at least n registers, default 0), and the receiver pass with one channel per thread where it would use two; 4-7% faster from 10k atoms on MACE-OMAT-0 medium. `0`: the previous kernels (one per pass). `1`: split the passes in `TM_CONV_SPLIT_PASSES` (default `frs`: forward, receiver, sender) into `TM_CONV_SPLIT_K` groups (default 2), in both precisions; for comparisons. Results agree to rounding. |
| `TM_CONV_GHBUF=0/1` | CUDA: how the convolution's sender pass forms dE/dH. Default (automatic): the receiver pass also writes each edge's dE/dH contribution (input components x channels: 2 KB per edge in fp32, 4 KB in fp64 on MACE-OMAT-0 medium) into an edge buffer and the sender pass only sums those rows per sender, whenever the call's plan plus that buffer fits under the 15% memory margin: untiled calls (in blocks of receivers when all edges do not fit), and tiled calls (one tile's edges, or when those do not fit, blocks of receivers inside each tile: fp64 at 1M atoms 15% faster, 5.25 -> 4.47 s) away from the capacity limit; never with checkpointing; 9-17% faster per call on MACE-OMAT-0 medium from 135 atoms to 1M in fp32 (to 400k in fp64). The tiling and checkpoint choices are made without it, so capacity is unchanged. `memory_report()` shows it as `conv_gh_edge`. `0`: always the previous sender kernels; `1`: use it whenever allowed without checking the room (for tests). `TM_CONV_GHBUF_MIN=n`: only from n atoms per call (default 0). `TM_CONV_GHBUF_SUB=R`: tiled calls always run it in blocks of R receivers inside each tile (tests, A/B; `memory_report()` `conv_gh_sub` is the block lists' scratch). The engine property `conv_ghbuf` (-1, 0, 1; `conv_ghbuf_active` for the last call) and the LAMMPS `pair_style turbomace ... ghbuf auto|no|yes` keyword override it per engine. Results agree to rounding (the sum order changes). |
| `TM_CONV_GHSKIP=0` | CUDA, with `TM_CONV_GHBUF` and the per-edge spline location buffer (`TM_CONV_LOC`): the receiver pass writes no dE/dH row for an edge past the cutoff, and the sender sum skips it. Skin lists (LAMMPS, `turbomace.md`, torch-sim) hold many such edges: 40,000 atoms of SrTiO3 with a 0.5 A skin (4.10M edges against 2.96M within the cutoff) 2.2% faster per call in fp32 and 1.3% in fp64 on an A100-40, bit-identical. `0`: every edge gets its row (zeros past the cutoff) and the sum reads them all (A/B). |
| `TM_FWD_J=1\|2\|4`, `TM_FWD_JW=n` | CUDA: warps per (node, channel slab) of the specialised convolution forward kernel. By default small graphs split each node's edges over J warps (J doubles up to 4 while the graph's warps times 2J stay within `TM_FWD_JW` per SM; default 40 in fp32, 32 in fp64: J = 4 at 64-135 atoms, 1 from about 500 atoms in fp64 and 1000 in fp32); `TM_FWD_J` forces J. J = 1 gives the previous results bit for bit, J > 1 sums each node's edges as J partial sums (rounding). |
| `TM_LIN_SMALL=0/1`, `TM_LIN_SMALL_N=n`, `TM_LIN_SMALL_CTA=n`, `TM_LIN_SMALL_RM=2/4`, `TM_LIN_SMALL_KCD=1/2` | CUDA: how linear and element-dependent linear layers run on small graphs. By default, while the graph has at most `TM_LIN_SMALL_N` atoms (default 1280 in fp32, 512 in fp64), each such layer whose channel counts are multiples of 4 (fp32) or 2 (fp64) runs as one kernel per pass (every irreps block, element and path) instead of one cuBLAS GEMM per path and element; on an A100, MACE-OMAT-0 medium calls are about 30% faster at 64-135 atoms in fp32 (6-10% at 480-512 atoms) and 10% faster at 64-135 atoms in fp64. `0`: always cuBLAS; `1`: the kernel at any size. `TM_LIN_SMALL_CTA` (default 2) sets the thread blocks per SM the kernel aims for when it splits the inner dimension, `TM_LIN_SMALL_RM` (fp32; default 4) the output rows per thread and `TM_LIN_SMALL_KCD` (default 2) the divisor of the 512-byte K chunk (tuning only; `RM=2 KCD=1 CTA=8` is the earlier shape, bit for bit). Results agree to rounding (another summation order). |
| `TM_LIN_TC=0/1`, `TM_LIN_TC_CHAIN=1/2/4` | CUDA fp32: linear and element-dependent linear layers of graphs above `TM_LIN_SMALL_N` atoms (and `1`: any size) run as one launch per layer and pass (every block, element and path, the segments of the small-row kernel) on the TF32 tensor cores with 3xTF32 compensation (`k_lin_tc` in `cuda_node_ops.cu`; each operand is split into a TF32 high part and a TF32 remainder and a product is `hi*hi + hi*lo + lo*hi`), instead of one cuBLAS fp32 GEMM per path. Needs channel counts that are multiples of 4 and 16-byte aligned buffers (the small-row kernel's rule). On an A100, MACE-OMAT-0 medium fp32, 102k atoms: GEMM time 31.5 -> 25.4 ms (call -3.3%); fp32 error against the fp64 engine 1e-7 -> 9e-7 eV/atom, forces unchanged (4e-6 eV/A). The tensor cores truncate when they accumulate, so each k8 step is summed in a fresh fragment and added with a rounded fp32 add; `TM_LIN_TC_CHAIN` sets how many k8 steps share a fragment (default 1; 2 and 4 are no faster and 2-5x less accurate in energy). `0`: cuBLAS (bit-identical to before). No effect in fp64. Results change at rounding level; each output depends only on its own row, so tiles and replays agree bit for bit. |
| `TM_LIN_TC2=0/1`, `TM_LIN_TC2_N=n` | CUDA fp32: the tensor-core linear (`TM_LIN_TC`) as `k_lin_tc2` (`cuda_node_ops.cu`, nonconv-2 round): 128 x 64 output tiles, 8 warps of 32 x 32 (two CTAs per SM, 128 registers, 55 KB dynamic shared memory), a two-stage `cp.async` pipeline, the TF32 split in integer arithmetic (`(bits + 0x1000) & ~0x1fff` is `cvt.rna.tf32` for every finite value; the conversion unit is not used) and the three MMAs of a k8 step issued breadth first over the warp's eight 16 x 8 tiles with a non-`volatile` MMA, so the dependent lo*hi, hi*lo, hi*hi chains of different tiles interleave. The same arithmetic as the 64 x 64 `k_lin_tc`, bit for bit (every output is one sum in the same order). MACE-OMAT-0 medium fp32 at 102k atoms: linear GEMM time 25.6 -> 23.5 ms per call. `0`: the 64 x 64 kernel (also used with `TM_LIN_TC_CHAIN` 2 or 4); `1` forced; `TM_LIN_TC2_N=n`: use it from `n` nodes up (default 0 = whenever the tensor-core path runs). |
| `TM_NVRTC_THREADS=n` | CUDA: threads that compile the model's NVRTC programs (default min(8, cores)). The first call starts every program of the model (conv layers, symmetric-contraction parts) at once, largest first, before the spline tables are built; the ops take the finished cubins when they prepare (same sources, same cache keys, so the kernels are bit-identical). `0` or `1`: no background compile, each op compiles in order as before (A/B). |
| `TM_SYMCON_ATOMS=n`, `TM_SYMCON_ATOMS_BWD=n`, `TM_SYMCON_ATOMS_N=n` | CUDA: nodes per thread of the NVRTC depth-first symmetric-contraction kernels, forward and backward (1-8; defaults 4 both in fp32, 4 forward and 2 backward in fp64; the 4-node fp64 backward spills registers, 8.1 -> 18.5 ms at 102k). The one-node kernel issues one coefficient load per FMA; a thread of R consecutive nodes loads each coefficient once for R multiply-adds (nodes of another element than the first run alone afterwards, past the end are not stored), the same arithmetic per node, so the same bits. Used from `TM_SYMCON_ATOMS_N` nodes (default 8192; below it the grid of the multi-node kernel would not fill the GPU, and the multi-node set is compiled in the background when a call first reaches that size, see `TM_NVRTC_THREADS`: the one-node kernels run until it is ready, with the same bits). 102k atoms: symcon 8.0 -> 6.9 ms per call in fp32, 13.6 -> 12.6 in fp64. `1`: one node per thread as before. |
| `TM_SORTED_OFFSETS=0` | CUDA: the device graph build counts the CSR offsets of its sorted keys (receivers, senders, species, systems) with `k_count` (atomics on the equal keys of a sorted array, 8 ms per call at 102k atoms) instead of `k_sorted_offsets`, one thread per index writing the offsets between its predecessor's key and its own (A/B, bit-identical). |
| `TM_MD_SYNC=n` | `turbomace.md`: at most `n` steps between the host syncs that check the neighbour-list skin and non-finite values (default 16 on CUDA, 1 on the CPU; `1` syncs every step). Steps between syncs run ahead speculatively and are taken again one at a time when a check fails, so trajectories are the same for any `n`. Each step of a chunk keeps a copy of positions, velocities and forces (and the step graphs a ring of them): the chunk length is also capped at a quarter of the free device memory over 72 bytes per atom (`_snapshot_cap`; 16.1M atoms: 1 step), and a chunk that runs out of memory anyway is retried shorter. Read at each `md` call. |
| `TM_MD_GRAPH=0` | `turbomace.md` on CUDA: the speculative chunks replay the integrator half of each step (snapshot, pre-step components, half kick, drift, thermostat noise, skin bound; then the second half kick and post-step components) as two CUDA graphs around the engine call, with the state in static buffers, a device step counter and the batch's `torch.Generator` registered with the graphs. Default on for `NVE`, `Langevin`, `Bussi` and `Berendsen` ensembles (components marked `graph_safe`) at a fixed cell without constraints; other ensembles and `TM_MD_GRAPH=0` take the eager chunk (same trajectories bit for bit; for comparisons). `MDStats.graph_chunks` counts the chunks. A capture failure warns once and falls back. |
| `TM_MD_GRAPH_SINGLE=0` | `turbomace.md` on CUDA with the step graphs: the single steps between speculative chunks (the first step, steps after an undone chunk or a short plan, rebuild steps) also replay the graphs, and a rebuild is done right after the graph's integrator half, from its positions, without undoing and repeating the step. `0` takes the eager single step (same trajectories bit for bit; for comparisons). |
| `TM_MD_FUSED=0` | `turbomace.md` on CUDA with the step graphs: the integrator halves are two fused kernels (snapshot, half kick, drift, Langevin noise and centre-of-mass removal, skin bound and non-finite probe in one launch per step; the second half kick in the other) instead of about 35 small torch kernels; for `NVE`, `Langevin` (torch noise), and the pre-step half of `Bussi`/`Berendsen`, systems of up to 1280 atoms. `0` keeps the torch kernels (same trajectories bit for bit; A/B). |
| `TM_MD_REBUILD_CACHE=0` | `turbomace.md` at a fixed cell: the host-side preparation of the neighbour search (cell checks, inverse cells, bin tables, clamped system index) and of the skin reference (cell checks, inverse cell, mode) is done once per batch instead of at every rebuild (about 0.6-0.8 ms of host time and four syncs per rebuild). `0` repeats it (same lists and trajectories bit for bit; for comparisons). |
| `TM_NL_PREP=0` | CUDA neighbour search and skin reference: host preparation per system and one host read per decision (A/B). Default: the cell checks of the search (determinants, inverse cells) are stacked LAPACK calls, not a Python loop over the systems (the same per-matrix results, so identical edges bit for bit; the loop took ~1 ms per rebuild of a ~100-system relaxation batch), and `skin_reference` reads its "periodic" and "singular cell" flags with one synchronisation instead of four. Relaxation rebuilds with a variable cell cannot cache this (the cells change), so a 256-structure run saves ~0.4 s (W4 round 8) |
| `TM_PACKED_IO=0` | CUDA host-array calls (`compute()`, `compute_graph`, the ASE calculator): per-array `torch.as_tensor` copies in and one synchronising `.cpu()` per output, as before (A/B). Default: every input of a call is packed into one page-locked staging buffer and copied with one transfer, the outputs are written into one persistent device buffer and read back with one copy (`turbomace._cuda_io.CudaIO`, per model, buffers kept between calls; up to 262144 atoms per call), `compute()` hands the search its cells and flags from the host arrays (no device round trip) and keeps the search's host preparation while the cells, flags and atom counts repeat, and the ASE calculator on a CUDA model gives the engine its skin list once per version (`prepare_graph`) and then stages only positions and cell per call (int32 image shifts formed in the engine, static IO). Bit-identical results (W4 e2e-small) |
| `TM_NL_FUSE_SMALL=0` | CUDA neighbour search of `compute()` (calls it builds itself, so the system index is trusted) up to 4096 atoms: the torch `clamp`/`argsort`/`searchsorted`/`cumsum` chain (~25 launches) instead of `k_nl_prep_small` (cell assignment, stable sort by bin and bin offsets in one block), the count pass, `k_nl_scan` and one read of the status; same edges bit for bit (A/B) |
| `TM_NL_TRUSTED=0` | Neighbour-list rebuilds of `turbomace.relax` and `turbomace.md` on CUDA: check the range of the system index in the search, which also keeps batches of up to 4096 atoms off the fused small-system search (~30 launches and two synchronisations instead of 4 and one), as before (A/B). Default: the drivers build the index themselves, so it is trusted as in `compute()`. Same edges bit for bit. |
| `TM_SKIN_HOST=0` | Neighbour-list rebuilds of `turbomace.relax` and `turbomace.md` on CUDA (not fixed-cell MD, which caches it): the skin reference takes the cells' determinants and inverses on the GPU (~37 small launches and a synchronisation), as before (A/B). Default: from the host copy of the cells that the search reads anyway, with stacked LAPACK calls. The inverses round differently, so the skin bound can differ at rounding level (a rebuild decision only at an exact tie); the edges and the relaxations measured were identical. |
| `TM_STATIC_IO=0` | CUDA: a `compute_torch(..., out=...)` call (the MD step graphs pass their static buffers) lets the engine's captured graph read the positions and cells and write the energy, forces and virial in place, instead of staging them (four device copies fewer per call, no copies of the results into the step graph's buffers). `0` stages them as for any other call (same results bit for bit). |
| `TM_TAIL_SMALL=0/1` | CUDA: on graphs of at most 1280 atoms (`1`: any size) with forces and virial, one launch (`k_forces_virial_small`) computes the per-node force sums (a warp per node, fixed shuffle tree) and the per-system virial partials (chunks of about 256 edges instead of 2048), before `k_sys_virial_fin`. A100, MACE-OMAT-0 medium per call: 64 atoms -3.4% (fp32) / -3.2% (fp64), 135 atoms -2.8% / -2.3%, 8 x 60 atoms -2.2% / -1.4%. `0`: the two kernels `k_forces` and `k_sys_virial_part` as before. Results agree to rounding. |
| `TM_PY_GRAPH=0` | CUDA: run the relaxation L-BFGS step and the `ExpCell` cell algebra (unconstrained `ExpCell` and `FrechetCell`) op by op instead of replaying them as CUDA graphs (slower; L-BFGS identical, the cell algebra to rounding). |
| `TM_PY_GRAPH_PAD=0` | CUDA: capture those graphs for each exact batch shape instead of padding the batch to a few bucket sizes (rows up to 1.5x, systems up to 2x, padding never live), so every refill captures new graphs (slower; L-BFGS identical, the cell algebra to rounding). |
| `TM_REFILL_FAST=0` | `turbomace.relax`: the earlier refill path (finished structures harvested at once, each with its ASE objects, the batch's index tensors built from one host copy each, and the cell stiffness scale of every batch). Default: the finished systems are gathered and copied to pinned host memory without waiting and turned into results when the run ends, the index tensors (system, rows, local index, sum plan, cell blocks) come from one host copy, the stiffness scale is built only for `CellAwareBFGS`, and the constraint weights only when a structure has constraints. Same results bit for bit; ~1.1 ms less host time per refill, 2-3% faster runs (A/B). |
| `TM_REFILL_RULE=timed` | `turbomace.relax`, `refill="auto"`: decide from the run's measured step and refill times (the earlier rule; on CUDA the batches, and the end point of a structure that never settles, can differ between runs). Default: modelled costs (`driver._REFILL_MODEL`), so the same run refills at the same steps every time (A/B). |
| `TM_REFILL_COST=r,b` | `turbomace.relax`, modelled `refill="auto"`: the model's host cost of a refill and of a neighbour-list rebuild in milliseconds (default 4,4; throughput is flat from 1 to 16 ms on 256 mixed structures; tuning). |
| `TM_DET_SUM=0` | CUDA, `turbomace.relax`, `turbomace.md` and constraints: sum per structure with `index_add_` (floating-point atomics) instead of the fixed-order segmented sums, so identical runs differ in the last bits and, over many steps, can end in different minima or trajectories; for comparisons only. The CPU always sums in a fixed order. |
| `TM_SYMCON_JIT_MAX=n` | CUDA: largest symmetric contraction compiled as a specialised kernel (default 20000 terms); larger ones use the generic kernels with a warning. |
| `TM_TILE_KEEP=0/1` | CUDA: initial value of `model.engine.keep_tiles` (replay or keep values in tiled layers; default automatic). |
| `TM_AUTO_CKPT=0/1` | CUDA: initial value of `model.engine.auto_checkpoint` (never or always checkpoint untiled calls; default: only when the untiled plan does not fit). |
| `TM_H_OFFLOAD=0/1` | CUDA: initial value of `model.engine.host_offload` (never or always keep tiled layers' inputs in host memory for their backward pass; default: only when no tile size fits without it). |
| `TM_H_PREFETCH=0` | CUDA, host offload: fetch each tile's rows from host memory right before the tile computes instead of copying them beside the previous tile's compute (slower; identical results; read when the model is loaded). |
| `TM_H_COPY_BLOCKS=n` | CUDA, host offload: thread blocks of the row copy that runs beside the computation (default 16; for tuning). |
| `TM_TILE_HOST=0/1` | CUDA: tiled layers that cannot keep their values on the device keep the output of their conv's first consumer in pinned host memory (copied per tile beside the computation) instead of recomputing the conv per tile in the backward pass. It costs 8 KB of pinned host memory per atom and layer for every tile kept (MACE-OMAT-0 medium fp32: 16 KB per atom, 153 GiB at 10M atoms if every tile is kept), and the first call is slower while that memory is prepared in the background (10M atoms, every tile: 34.6 s instead of 30.7 s; later calls 26.1 s). Default automatic: when a layer replays and the device ring of two tiles fits, as many tiles as the budget (`TM_TILE_HOST_MB`) holds; off when that is under a quarter of the tiles. `0` replays as before; `1` keeps every tile, allocated at once, limited only by the safety floor (4 GiB or a tenth of the available host memory always stays free). Identical results; read when the model is loaded. |
| `TM_TILE_HOST_MB=n` | CUDA, automatic host keep: pinned host memory it may use, in MiB (fractions allowed). Default: a quarter of the host memory available to the process (the smaller of MemAvailable and the job's cgroup limit minus its usage, plus what the host keep already holds). Always within the safety floor above. |
| `TM_TILE_HOST_FRAC=f` | CUDA, host keep: copy this share of the tiles instead of the share the budget allows (spread evenly; the others replay; still within the safety floor; for tuning). |
| `TM_TILE_GROW=0` | CUDA: do not grow tiles beyond what the 15% memory margin allows (by default tiles the margin holds under 32k rows grow into the remaining headroom, which is faster; for A/B). |
| `TM_NL_RELEASE=1` | CUDA, 2^20 atoms and more: free the engine's workspace before every neighbour-list build, as before (by default it is kept when the list fits beside it, which saves reallocating it; for A/B). |
| `TM_MD_EMPTY_CACHE=0` | `turbomace.md` / `relax` from 2^20 atoms on CUDA: keep torch's cached neighbour-search blocks after the engine has taken over a new skin graph, instead of returning them (`torch.cuda.empty_cache()`, as `compute()` does). The engine allocates with `cudaMalloc`, which cannot use cached blocks: at 10M atoms the cache left the host keep and the per-edge dE/dH buffer without room and the MD step 8% slower than `compute()` (for A/B). |
| `TM_MD_REGEN=0/1` | `md`/`relax` rebuilds from 2^20 atoms: pass the search's cell list so tiled plans regenerate edges, and (from 2^21 atoms, or `1` always) build a counts-only graph (`_driver_graph._counts_only`, `prepare_graph_counts`: no edge arrays, the engine regenerates every tile's edges); `0` never. Default: from 2^21 atoms counts-only, from 2^20 as `compute()` decides (`_counts_graph`), below stored edges. 10M atoms fp32 per step 30.83 -> 28.99 s; MD at 20.1M atoms runs (stored edges fail at 16M); the counts-only graph also runs skin lists beyond 2^31 edges (#112; stored-edge graphs keep the int32 limit with a clear error) (W1 close-out) |
| `TM_OPT_RELEASE=0` | `relax` from 2^20 atoms on CUDA with `TM_ENGINE_RESERVE=0`: keep the engine's workspace when the optimiser takes its first step on a batch (then `_release_for_optimizer` gives it back, so the optimiser's CUDA-graph capture finds memory; the next evaluation plans around what the optimiser holds). With the default engine reservation the first step needs no release; an optimiser step that still runs out of memory releases once and is repeated. 2.1M atoms fp32 L-BFGS + ExpCell ran out of memory at the first step before (A/B) |
| `TM_ENGINE_RESERVE=0` | `relax` and `md` from 2^20 atoms on CUDA: no engine reservation (A/B). By default the driver tells the engine how much device memory it will still need (`engine.reserve_external`, bytes; the optimiser's state and step temporaries in `relax`), and the engine's memory choices (tile size, checkpointing, host offload, keep, tile growth) plan around it instead of the driver releasing the engine's workspace. L-BFGS at 4.0M atoms fp32 and 2.1M fp64 then runs with no release and 8-10% faster |
| `TM_MD_RESERVE_STEPS=n` | `md` from 2^20 atoms on CUDA: reserve room for speculative chunks of `n` steps (72 B per atom and step). Default 0: at 15.9M atoms 4 steps gave chunks of 4 but the run was about 10% slower and its first neighbour-list rebuild ran out of memory |
| `TM_COUNTS_GRAPH=0/1` | CUDA `compute()` from 2^20 atoms with regenerated edges (`regen_edges`): build the engine's graph from the neighbour search's per-atom degrees alone, with no pair arrays and no graph sort (20 + 24 bytes per edge not allocated, the arena stays beside the search), and regenerate every tile's edges from the cell list. Default (unset): when the previous call here was tiled without the host offload and of about the same size, or when the stored path would not fit; `0` never, `1` always. A plan that is not fully tiled rebuilds the edges by regeneration first. Identical results; 10.0M atoms 29.4 -> 27.8 s per call. |
| `TM_TILE_LOCAL_IDS=0` | CUDA, lazily built tile sender lists (the default of fully tiled calls and of every counts-only graph): store each edge's global id as before, instead of its id within the tile plus one base per tile (`GView::send_base`), for comparisons. The tile-local ids let a counts-only graph (large `compute()` calls and MD/relax batches from 2^21 atoms) exceed 2^31 edges; the kernels reach the same edges, so the results are the same bit for bit. With `0` such a graph raises a clear error. |
| `TM_HK_SYNC=0` | CUDA, host keep: prepare large pinned buffers (above 4 GiB) on a background thread, calls replay until it is ready (the earlier rule). Default: allocated at once (`hk_ensure_host`), so the first call keeps. 10.0M atoms fp32 first call 32.9 -> 30.8 s, second call 29.2 -> 27.9 s (the second call re-planned with a larger arena after the buffer was adopted: plan 1.45 s); W2 close-out (A/B) |
| `TM_HK_PROGRESSIVE=0`, `TM_HK_CHUNK_MB=n` | CUDA, host keep, buffers allocated at once (above 2 chunks): `0` touches and registers the whole pinned buffer before the call (the earlier rule) instead of chunk by chunk on a background thread beside the call (`hk_prog`; copies wait for their slice, `hk_wait`; a chunk that fails to register stays pageable); chunk size in MiB (default 1024). Bit-identical; 10.0M atoms fp32 first call 29.19 -> 28.24 s (#115, A/B) |
| `TM_H_ALLOC=1` | CUDA, host offload: the pinned buffer from `cudaHostAlloc` (the earlier rule) instead of `posix_memalign` + parallel first touch + `cudaHostRegister(Mapped)` (`hk_pinned_alloc`; `h_host_reg`, `h_release_pinned`). 24.1M atoms fp32 first call 119 -> 89.9 s with this and the next row (A/B) |
| `TM_TILE_RESERVE_GB=x` | CUDA: reserve kept free by the first-call tile growth near the limit (`choose_tile_rows`, default 1, was 2: the estimate was 0.3 GiB off the measured free memory at 24.1M atoms, and the 2 GiB kept the first call at 16k-row tiles; the growth takes half of what is left above the reserve; A/B) |
| `TM_NL_BYTES_PER_EDGE=n` | CUDA `compute()`, `md` rebuilds from 2^20 atoms: bytes per edge assumed for the next neighbour list when deciding whether the engine's workspace fits beside it (default 64; tuning only, see `TM_NL_RELEASE`). |
| `TM_CONV_CHUNK=n` | CPU: nodes per dynamically scheduled chunk of the convolution's node loops. Default: the node count / (16 threads), between 1 and 4, so small systems use every thread and large ones keep chunks of 4. A value n > 0 forces n; results do not change; tuning only. |
| `TM_CONV_SIMD=0` | CPU: the previous kernels of the convolution's backward pass (auto-vectorised sender loops), for comparisons. Results agree to rounding; the default is 3-4% faster per call in fp64 (320-1080 atoms, 1 and 16 threads) and only 1-2% in fp32 on MACE-OMAT-0 medium. |
| `TM_LIN_TASKS=0` | CPU, more than one thread: run linear and element-dependent linear layers as one GEMM call per path and element, each split over the threads by rows only from 128 rows, after zero-filling the output on one thread (the earlier rule; for comparisons). Default: every (output block, element, row chunk of at least 16 rows) of a layer is a task in one dynamically scheduled loop, so 40-320 atom systems use every thread; the same results to rounding (bit for bit on SrTiO3 40 and 320 atoms with OpenBLAS 0.3.27 at 1 and 16 threads, the last fp32 bits differ at 135 and 1080 atoms; another BLAS or version may also round the row chunks differently; results stay deterministic at a fixed thread count; MACE-OMAT-0 medium, SrTiO3, 16 Ice Lake cores: 22-24% faster per call at 40 and 135 atoms, 9% at 320, 4-5% at 1080, 3% at 10985). One thread always takes the earlier loop. |
| `TM_REX_MB=n` | CPU, exact radial network: largest per-edge weight store in MB (default a quarter of the physical memory); above it a slower path that stores nothing is used. |
| `TM_REX_VIEW=0` | CUDA, exact radial network: keep the weights of every edge in tiled calls too (as before #113). By default each convolution or density sum computes only its required weight groups for its current view. Tiled consumers use tile edges; untiled consumers still use every graph edge, including in partially tiled attention models. The planner budgets both. A tile's weights are recomputed in the backward pass unless still cached. |
| `TM_SYMCON_TASKS=n` | CPU symmetric contraction: below `n` nodes per thread (default 8) the depth-first walk runs over (node, channel chunk) tasks instead of whole nodes, and every symcon node loop sizes its dynamic chunk from the node count (about four chunks per thread, at most 16 nodes). `0` restores the previous schedule (whole nodes, 16 per chunk, so 40 atoms kept 3 of 16 threads busy); a value that is not a whole non-negative number keeps the default. Same results bit for bit. MACE-OMAT-0 medium, 40 atoms, 16 threads: 11% (fp32) and 18% (fp64) faster per call. |
| `TM_EEQ_MAX_BYTES=n` | CPU D4 dispersion: largest dense charge-model matrix (default half of the physical memory); above it `RuntimeError`. |
| `TM_TIMING=1` | Metal: one line per call with host, encoding and GPU times. |
| `TM_FASTMATH=0` | Metal: compile the specialised kernels without fast math (strict rounding, slower). |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Needed to load some mace-torch checkpoints with torch 2.6 or later; `turbomace-export` sets it. |

Flags such as `TM_PROFILE` and `TM_DEBUG` are on for any value except empty or `0`.

## Build options

Pass CMake options to pip with `-Ccmake.define.NAME=VALUE`. `TURBOMACE_CUDA`, `TURBOMACE_DISPERSION`,
`TURBOMACE_OPENMP` and `TURBOMACE_NATIVE` can also be set as environment variables, for example
`TURBOMACE_CUDA=OFF pip install .`.

| Option | Values | Default | Effect |
| --- | --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO`, `ON`, `OFF` | `AUTO` | Build the CUDA backend (`AUTO`: when `nvcc` is found). |
| `CMAKE_CUDA_ARCHITECTURES` | e.g. `80;90` | | GPU architectures to compile for (80 A100, 89 RTX 40xx, 90 H100). |
| `TURBOMACE_METAL` | `AUTO`, `ON`, `OFF` | `AUTO` | Build the Metal backend (`AUTO`: on macOS). |
| `TURBOMACE_DISPERSION` | `ON`, `OFF` | `ON` | Include the D3/D4 dispersion code. |
| `TURBOMACE_OPENMP` | `ON`, `OFF` | `ON` | OpenMP threads on the CPU and for HIP host spline preparation. |
| `TURBOMACE_NATIVE` | `ON`, `OFF` | `OFF` | `-march=native`, for builds used only on the build machine. |
| `TURBOMACE_ISA_VARIANTS` | `AUTO`, `ON`, `OFF` | `AUTO` | Also build AVX2 and AVX-512 CPU modules and pick the best at import (`AUTO`: portable x86-64 builds off macOS). |

See {doc}`../getting-started/installation` for complete build commands.

Runtime preparation (#208/#220/#209) remains incomplete in draft279. Private helpers now snapshot resolved HIPRTC/COMGR/runtime providers, loaded ELF/build files and explicit extra compiler inputs; host-only loader/resource tests pass. Bounded per-engine memory caching deduplicates identical preparations even without disk, and earlier generic HIP errors propagate before optional recovery. An experimental generated CAdd forward path is available only with TM_HIP_RTC_ADD=1 and an absolute TM_HIP_RTC_LIBRARY; TM_JIT=0 disables it. Optional TM_HIP_RTC_CACHE must be absolute. Resource and actual-engine GPU/timing qualification remain pending. Generic HIP defaults are unchanged; see [preparation contracts](../guide/hip-runtime-preparation.md) and the WIP handoff in docs/development.

| Experimental variable | Effect |
|---|---|
| `TM_HIP_RTC_ADD=1` | Opt into the unqualified generated CAdd forward candidate. Unset/other values retain generic execution; `TM_JIT=0` always disables the candidate. |
| `TM_HIP_RTC_LIBRARY` | Absolute path to the pinned HIPRTC provider. Required by the candidate; preparation failure selects generic execution with one notice per engine. |
| `TM_HIP_RTC_CACHE` | Optional absolute persistent-cache root. Unset/empty uses preparation without disk storage. |
