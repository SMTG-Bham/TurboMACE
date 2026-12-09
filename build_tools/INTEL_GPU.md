# Intel GPU feasibility

The native CUDA implementation has three distinct porting costs. The generic convolution and symmetric-contraction kernels have already been isolated in the HIP build. Queue ordering and stable graph construction must be reproduced on a new runtime. NVIDIA-specific matrix instructions, generated kernels, and the cooperative dispersion solver need separate design work. [Feasibility issue #126](https://github.com/SMTG-Bham/TurboMACE/issues/126)

#126 is open on 9 December 2026: no backend, compiler or hardware has been chosen and no Intel code exists. The HIP backend now runs generic inference on an MI210 ([AMD development plan](AMD_PLAN.md)), so its generic kernel sources, logical-32 subgroup layer and runtime-compilation identity are the nearest templates for a second port.

## Reproduce the source inventory

```bash
python build_tools/cuda_inventory.py
python build_tools/cuda_inventory.py --sites subgroup
python build_tools/cuda_inventory.py --sites cooperative
```

On `63c4fbec` the summary is:

| Category | Engine | Dispersion |
| --- | ---: | ---: |
| `kernel` | 1062 | 321 |
| `runtime` | 495 | 233 |
| `jit` | 256 | 0 |
| `queues` | 176 | 129 |
| `memory` | 169 | 35 |
| `synchronization` | 96 | 64 |
| `width32` | 95 | 95 |
| `arithmetic` | 94 | 62 |
| `libraries` | 63 | 2 |
| `subgroup` | 40 | 27 |
| `graph` | 21 | 6 |
| `ptx` | 16 | 0 |
| `cooperative` | 4 | 9 |

The summary counts matching source lines in the working tree. Each category can be expanded to file, line and source text with `--sites`. The engine column covers tracked native sources under `cpp/src/cuda` and public CUDA headers under `cpp/include/turbomace`. The dispersion column includes its bridge, kernels and common headers. The scan includes generated-source strings and comments, and skips SDK test stubs, build products and data. Categories overlap. In particular, fixed-width arithmetic also occurs in ordinary indexing. Text matching cannot resolve template instantiations, macro expansion, execution paths or runtime costs. The fp32 translation units often include the same kernel sources with different types. The scan does not cover the Fourier D3 CUDA source `cpp/src/fourier_d3/fd3_cuda.cu`.

| Inventory categories | Effort and source evidence |
| --- | --- |
| `kernel`, `runtime` | **API translation.** Kernel entry points, launch syntax, work-item IDs, attribute queries and errors need backend bindings. The existing HIP build separates shared host graph and radial preparation from device setup. [HIP build](hip_backend.cmake) |
| `memory`, `queues`, `graph` | **Runtime semantics.** Match buffer ownership, pinned and mapped host buffers, asynchronous copies, waits between streams, capture keys and recovery when a replay update fails. The dispersion device API inspects capture on the caller's stream. [CUDA offload](../cpp/src/cuda/cuda_offload.cu), [HIP graph staging](hip_graph_adapter.py), [dispersion device API](../cpp/dispersion/src/cuda/device_api.cu) |
| `libraries` | **Library substitution with numerical checks.** The ordinary linear path calls S/DGEMM. The opt-in particle-mesh path of `lr_les` (MACELES, #544) and Fourier D3 use cuFFT. Graph construction uses CUB exclusive scan, radix sort of pairs and segmented radix sort. Reproduce tie order, segment boundaries and index widths against the host graph. The dispersion CUB wrapper also needs scan and sort. [GEMM calls](../cpp/src/cuda/cuda_engine_impl.cuh), [device graph](../cpp/src/cuda/cuda_graph.cu), [dispersion primitives](../cpp/dispersion/src/cuda/cub_primitives.cu) |
| `subgroup`, `width32`, `synchronization`, `arithmetic` | **Kernel semantics.** Audit lane ownership and masks, shuffle trees, shared-memory barriers, atomics and explicit floating-point rounding. Regenerated edges encode lane order in their sort key. HIP's logical-32 contract and test cases identify dependencies on wave width. Its implementation accepts physical widths 32 and 64. [Subgroup contract](../cpp/src/hip/hip_subgroup.hpp), [edge regeneration](../cpp/src/cuda/cuda_graph.cu), [neighbour cutoff arithmetic](../cpp/include/turbomace/cuda_neighbors.hpp) |
| `ptx` | **Specialized kernel redesign.** The forward linear code uses fp64 and compensated TF32 matrix instructions and an asynchronous shared-memory pipeline. HIP provides a starting point for a generic implementation through BLAS. [CUDA node ops](../cpp/src/cuda/cuda_node_ops.cu), [HIP source adaptation](hip_transpile.py) |
| `jit` | **Compilation and launch redesign.** Convolution and symmetric contraction generate CUDA source and launch driver-module functions. The NVRTC helper and cache depend on the compiler, device target and binary format. The generic HIP source selection identifies kernels that can run ahead-of-time, and its RTC cache illustrates which identities are target-specific. [Generic kernels](hip_generic_ops.py), [CUDA kernel cache](../cpp/src/cuda/cuda_kernel_cache.hpp), [HIP RTC identity](../cpp/src/hip/hip_rtc_identity.hpp) |
| `cooperative` | **Solver redesign or a verified grid-wide synchronization equivalent.** The dispersion EEQ MINRES solver performs grid-wide synchronization and bounds its cooperative launch by occupancy. A work-group barrier alone would change the solver. HIP's host dispersion route supplies an independent comparison for this part. [EEQ solver](../cpp/dispersion/src/cuda/k_eeq_solver.cu), [AMD development plan](AMD_PLAN.md) |

## Prototype boundary

For the prototype in #126, start with the generic `k_conv_fwd` receiver computation and its receiver CSR input, then check the receiver gradient in `k_conv_bwd_recv`. Compare fp32 and fp64 against the current implementation with the same sorted edges. Exercise the graph sort separately with tied keys, empty rows and segmented inputs. Hardware access, compiler and device versions, same-model timings and the choice of backend remain open. [Receiver convolution](../cpp/src/cuda/cuda_conv.cu), [AMD source audit](AMD_PLAN.md)
