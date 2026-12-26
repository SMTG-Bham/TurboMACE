# Intel GPU feasibility — receiver convolution and graph operations

**Recommendation for [#126](https://github.com/SMTG-Bham/TurboMACE/issues/126).**
Reserve a short paired Intel Data Center GPU Max and A100 test. Defer a
production backend until that test establishes the cost of the receiver
reduction, sorting and memory movement on an actual Intel GPU. There is
no Intel GPU device option in TurboMACE.

## What ran

On a Linux x86-64 host, the SYCL kernels ran through Intel OpenCL on an
AMD EPYC 9V74 **CPU**. The machine exposed no Intel GPU or NVIDIA GPU.
The compiler was DPC++ 7.2.1 (Clang 23.1.1, `88b17fd4`), targeting
`spir64`. The CPU runtime reported `2026.22.12.0.06_160000`. The sort
and segmented sum used oneDPL 2022.14.0 (`66efa97e`). Paired CUDA
programs compiled with NVCC 12.9.86 for `sm_80`. Neither GPU execution
nor speedup was measured.

### Porting inventory

At `c024d45f`, run `python build_tools/cuda_inventory.py`. Add
`--sites subgroup`, for example, to inspect locations. These are
overlapping candidate **lines**, including generated code. They cannot
be added to estimate the number of kernels.

| Construct | Engine | Dispersion | Work to check |
| --- | ---: | ---: | --- |
| Inline PTX | 52 | 0 | Replace tensor-core and low-level instructions or select generic paths |
| Subgroup operations | 162 | 27 | Check participation and reduction order |
| Potential width-32 assumptions | 326 | 95 | Separate logical channel tiles from hardware subgroup width |
| Cooperative operations | 5 | 9 | Check residency and cross-block synchronisation |
| Runtime code generation | 402 | 0 | Establish compiled fallbacks before specialising kernels |
| Graph operations | 27 | 6 | Check capture, replay, allocations and pointer lifetimes |
| Library calls | 68 | 2 | Check key stability, segment handling, BLAS and FFT conventions |

The inventory also covers queues, synchronisation, memory, arithmetic,
kernels and runtime calls. See the [per-family review](https://github.com/SMTG-Bham/TurboMACE/issues/126)
and the [AMD audit](https://github.com/SMTG-Bham/TurboMACE/issues/198#issuecomment-7550410724).

### Receiver prototype

The probe uses `conv_stage_T`, `k_conv_fwd` and `k_conv_bwd_recv<2>`
from [cuda_conv.cu](../../cpp/src/cuda/cuda_conv.cu) and the row and
weight descriptors from [cuda_math.cuh](../../cpp/src/cuda/cuda_math.cuh).
Specialise to materialised radial weights, their derivatives and weight
adjoints. Avoid computing on inactive tail columns while keeping every
barrier unconditional. The forward group has 128 threads. The receiver
gradient uses two 64-thread groups per receiver, with alternate edges.

SYCLomatic 21.0.0 (`1bf01294`) translated the shuffle to a subgroup shift
and requested subgroup width 32. The tested variant uses a typed local
accessor and a tree of **logical** 32-column sums at offsets 16, 8, 4, 2
and 1. Each level ends with a group barrier. Add the two partial sums
in increasing order. This keeps the CUDA pairing independent of physical
subgroup size at the cost of extra barriers. The largest trained forward
case used 15,040 local bytes per group in fp64. Both builds disabled
floating-point contraction for this numerical check.

Twenty synthetic cases per precision checked empty and truncated rows,
halo senders, padded strides, overwriting and accumulating gradients,
and 1, 15, 31, 32, 33, 63, 64, 65, 96 and 128 channels. Against a direct
ungrouped scalar sum and its derivatives, maximum absolute component
errors across the four outputs were 2.13e-7 in fp32 and 4.00e-15 in fp64.

### Trained input check

Use MACE 0.3.16 and PyTorch 2.8.0 in fp64 on one CPU thread. Start from
`ase.build.bulk("Si", "diamond", a=5.43, cubic=True)` and call
`atoms.rattle(0.04, seed=42)`. Capture the second interaction's input
features, spherical harmonics, radial weights and output energy adjoint
through PyTorch forward hooks and autograd. Evaluate that tensor product
again with independent inputs to isolate its derivatives from earlier
layers. Check the radial chain rule against autograd. Use
`turbomace.gaudi.gen_conv.spec_from_program` for the exported coupling
tables. Sort the same edges stably by receiver then sender in both
precisions, retaining the order of duplicate periodic images.

Compare the forward result, harmonic adjoint, radial derivative and
weight adjoint with the independent fp64 MACE values. For each array
divide the largest absolute error by the largest absolute reference
component, then take the maximum over the four arrays. Repeating three
disconnected copies of each graph gave the same maxima. Compiling
the receiver probes again with required subgroup sizes of 8 and 16
gave the same reported errors as the default CPU build in both
precisions, including the synthetic cases.

| Second interaction | Sites | Edges | Channels | Paths | fp32 | fp64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MACE-MP-0b2 small | 8 | 224 | 128 | 4 | 7.30e-7 | 4.94e-15 |
| MACE-MPA-0 medium | 8 | 362 | 128 | 10 | 2.13e-7 | 3.38e-15 |

The two original checkpoint SHA-256 values in table order were
`d5773bf9440e96d6eb8c598f84bd0e6369fcfa432f626a87f890e07da3c651c9`
and `75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638`.
This isolates the receiver. Full forces also need the sender gradient,
geometry and other operations.

### Graph primitives

Check oneDPL `stable_sort_by_key` on 64-bit keys with original edge
indices as values. After sorting, `reduce_by_segment` omits empty
receivers. Zero the dense output and scatter the resulting sums by
receiver. The CUDA counterpart uses CUB `DeviceRadixSort::SortPairs`
and `DeviceSegmentedReduce::Sum` with explicit segment offsets.

Five cases per precision used 1, 37, 1,023, 8,193 and 65,539 edges.
All permutations agreed exactly with a host stable sort, including
63,316 adjacent equal keys in the largest case. All sums agreed exactly
on signed multiples of 1/64, including 342 empty receivers out of 513
in the largest case. A second check used signed, non-exact fractions
scaled by powers of two from −12 through 12. The largest error divided
by the sum of absolute input values in the segment was 1.15e-7 in fp32
and 1.49e-16 in fp64 versus a host long-double sum.

## Decision and cost

Start with direct SYCL for these kernels. Share the graph descriptors,
coupling tables and comparison cases with CUDA and HIP. Introducing an
additional execution framework now would still require checking the
same memory layouts and reduction order. Reconsider Kokkos if a larger
shared-kernel effort justifies the dependency.

1. Confirm access to a GPU Max device with fp64 and an A100. Verify
   the selected device and driver, local memory, subgroup widths and
   shared allocation support. Reject a CPU fallback in timing runs.
2. Recheck all outputs on both devices. Compare identical trained
   fixtures at 1, 16 and 128 disconnected copies. This separates small
   launch-bound calls from higher occupancy without changing the edge
   distribution. Time graph operations separately. Include the cost of
   preserving the input and filling missing rows. Record cold setup,
   warm repeats, memory and run-to-run spread.
3. Profile barriers, spills, synchronisation and transfers before
   choosing subgroup specialisations. Use real single-domain cells for
   any subsequent end-to-end inference decision.

A planning estimate for one engineer with device access is one to two
weeks for that paired study and a further six to ten weeks for a
limited fixed-graph inference prototype including linear algebra,
the sender pass, geometry and numerical tests. Dynamic graphs,
dispersion, runtime specialisation, packaging and multi-device support
need separate estimates after the pilot. These ranges are engineering
judgement. They are independent of the line counts above.
