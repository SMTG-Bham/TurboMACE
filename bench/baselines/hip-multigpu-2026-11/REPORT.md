# HIP independent-batch inference on two MI210 GPUs (#246)

On 12 November 2026, ARCHER2 MI210 host-array inference passed two-device qualification. Matched MACE-MP-0 medium fp64 spline runs achieved 1.800× scaling for eight structures and 2.066× for 32 structures. This qualifies independent inference batches; HIP MD, relaxation and domain decomposition remain unsupported.

The measured production commit was `95aded739e46530fd14834f7e782da86817e1c9d`, integrating current main with #218, #251 and #246. Fresh HIP/core builds passed. Before/after proofs verified all 1,447 tracked files against the pinned archive, including symlinks and actual native components. Later concurrency-test and documentation commits were not part of that archive and change no production source.

## Matched wall time and memory

An otherwise idle exclusive ARCHER2 node ran each process sequentially, using one or two MI210 (`gfx90a`, wave64, 64 GiB) devices. The runtime was ROCm 6.3.4, PyTorch 2.9.1+rocm6.3, Python 3.11.7, GCC 14 and LibSci 25.09. Each structure was a seeded, rattled 128-atom carbon cell. Both device counts used the same exported model, geometry, precision, spline mode, outputs, source and native libraries. Calls requested energy, forces, stress and per-atom energy.

After correctness/repeat checks and five warm-ups, seven blocks of five synchronous whole-batch calls supplied the median per-call wall time. Host neighbor construction, dispatch/scatter, inference and readback are included. Profiling ran separately and contributes no wall-time acceptance samples.

| Structures / atoms | GPUs | Wall ms | Atom-steps/s | Native peak per device, bytes | Sum of native peaks, bytes | Peak process RSS, KiB |
|---|---:|---:|---:|---:|---:|---:|
| 8 / 1,024 | 1 | 99.400 | 10,301.8 | 651,826,104 | 651,826,104 | 2,661,796 |
| 8 / 1,024 | 2 | 55.216 | 18,545.5 | 561,927,640 each | 1,123,855,280 | 3,914,112 |
| 32 / 4,096 | 1 | 430.145 | 9,522.4 | 1,154,817,080 | 1,154,817,080 | 2,718,660 |
| 32 / 4,096 | 2 | 208.183 | 19,675.0 | 831,543,832 each | 1,663,087,664 | 3,973,808 |

Native accounting covers process-wide `DeviceBuffer` allocated capacity per device. It excludes hipBLAS workspace, runtime/driver allocations, pinned host memory, external buffers and allocation padding. Summed per-device peaks are capacities, not a simultaneous whole-process VRAM peak; RSS includes imports and the reference computation. Replicated model/table storage raises aggregate native memory even as each shard's peak falls.

This is a matched one-versus-two-device scaling result, not a general speedup guarantee or an old-source regression comparison. The unchanged 3% regression gates for #218/#251 are reported in the [#218 topology-upload report](../hip-host-uploads-2026-11/REPORT.md) and [#251 autograd report](../hip-autograd-2026-11/REPORT.md); their prior results were not replaced by unmatched timing rows here. The earlier 99.36 ms single-device row is excluded. A separate 35-call profile recorded 2,870 kernels on each timeline, with kernel unions of 1.624464 s and 1.622230 s and 1.589127 s of cross-device overlap. Profiler timeline labels 4/5 are not HIP device ordinals.

## Cold preparation and correctness

Eight cold-first synthetic cases pass across fp64/fp32, exact/spline and residual/embedding variants, covering ordered outputs, unequal/empty shards, feature routing, failure recovery and reuse. The trained scaling rows pass the existing 1e-10 comparison limit against one-device results, with maximum absolute error 2.39e-15 and bitwise repeated results. This is engine/partition parity; trained-model accuracy against mace-torch remains the separate #202 qualification scope.

Two genuinely cold trained engines also pass before any reference compute with four effective GNU OpenMP threads confirmed in every dispatch worker. The bounded cold call took 1.397280 s. Single-engine cold diagnostics were 1.007676 s for the candidate and 1.263591 s for the frozen previous #246 implementation, one call each excluding imports. These first-call measurements include computation and are diagnostics, not statistical 3% timing claims. Combined-build #218 cache and #251 VJP smoke checks each pass four tests.

The narrow cold-table guard follows isolated LibSci 25.09 faults: overlapping direct CBLAS and Fortran DGEMM calls with valid private buffers both segfaulted. One CBLAS worker passed all six cases; the single Fortran worker passed six numerical cases but timed out during final hashing/reporting, so it is not a full-process pass. Increasing stacks to 64 MiB or selecting heap allocation did not repair the earlier CBLAS reproduction; locking only CBLAS calls did. No engine shared-buffer defect was identified, and no claim is made about every LibSci configuration.

Only HIP batched host spline evaluation is locked when the resolved `cblas_dgemm` library basename identifies dynamic LibSci. A PIC provider probe resolved `/opt/cray/pe/lib64/libsci_gnu_mp.so.6` and selected the guard; actual compile commands contained `TM_HIP_HOST_TABLES`. Static/unknown providers retain the existing path. Cached tables, GPU execution and other backends are outside this lock. A later host regression uses the production builder and a LibSci-named overlap-detecting numerical mock: two cold engines with two OpenMP workers each produce exactly the serial tables/error, guarded overlap is one, and an unguarded negative control overlaps. Provider tests also reject OpenBLAS, SciPy OpenBLAS and static-symbol false matches.

Failed setup attempts are retained in raw evidence: an initial non-PIC probe resolved its executable PLT; the corrected PIC probe passed. Initial cold OMP4 setup observed effective GNU max1 due to Torch initialization, and another launch stopped on a helper-transfer race before computation. The corrected complete run explicitly set and checked effective threads. No failed setup is counted as a workload pass.

## Evidence

[Compact evidence](evidence.json) records exact hashes and rows. The local `evidence-r6` archive contains 112 files including its inventory; all 111 inventory entries were independently checked for byte size and SHA256, and the 490,216-byte transport archive was independently hashed. Archive SHA256: `9277cdb56e90550bbead580441845fd2835cd0ab53399f49652c01bd28af6cfa`. Raw traces, build logs, native provenance, successful/failed controls and full per-call reports remain local and ignored. CI billing prevented hosted jobs from starting; this report does not claim green CI or Radeon qualification.
