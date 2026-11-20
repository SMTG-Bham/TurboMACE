# Metal parity checklist (#23)

This is the original gap inventory. The [Metal follow-up](https://github.com/SMTG-Bham/TurboMACE/issues/391)
closed after the supported features landed and the remaining backend limits were documented. The current
[capability matrix](../../docs/reference/capabilities.md) lists those limits. The
[M1 Max measurements](../../bench/baselines/m1max-2026-11-17/README.md) cover the shipped implementation.
The Metal oracle tests in `tests/backends/metal/` now select every architecture in the shared registry for
both radial modes, including all exported heads and the independent Chebyshev force reference.

The engine-parity review of issue #23 inventoried the CPU, CUDA and Metal engines and verified every gap
against the code. The CPU and CUDA items were done on Linux. The Metal items below need an Apple GPU to
build and test (`device="metal"` is fp32 only, so fp64 items do not apply). For the optimisations, keep a change
only if it is measured faster on the Apple GPU (`TM_TIMING=1`, `TM_PROFILE=1`, alternating runs, as in
CLAUDE.md's Metal notes).

## Features

- **Exact radial MLP and the over-budget fallback (F1).** Metal throws when the spline tables exceed the budget
  (`metal_engine.mm` near the `fail("the Metal backend needs radial spline tables...")` call) and `model.py`
  rejects `radial="exact"` for Metal. Port the per-edge radial MLP (value and d/dr, LayerNorm, pair inputs,
  `tanh(x)^2` post) as a kernel that writes the E x K weights and feeds them through the materialised-weight conv
  path (`use_wm`), with dW/dr for forces and virial. The CUDA implementation of #23 is the reference; the CPU
  exact path (`cpu/radial_host.hpp`) is the numerical oracle.
- **Dispersion D3/D4 (F2).** Run the host fp64 implementation added for the CPU engine on Metal's unified-memory
  outputs (energy, forces, virial, node energies) after `MetalEngine.compute`; relax the Metal guard in
  `model.py`.
- **Engine-owned graph (F3).** `prepare_graph`, integer image shifts with `set_image_cells`, and compute without
  per-call edge arrays, matching the CUDA and CPU APIs, so `compute_torch`, `md` and `relax` use one path.
- **Domain halo and ghost-row skipping (F4).** `set_halo` / `clear_halo` / `halo_width` / `halo_values` (conv
  input and the edge_mlp sender term) and `set_owned_rows`. Split the command buffer before each layer that reads
  senders, pack and unpack rows on the shared buffers (or with gather/scatter kernels), add the reverse gradient
  exchange in backward and honour the owned rows in the row-local ops. This is what LAMMPS needs even on one rank
  (periodic self-images); then extend `lammps_api.cpp` and the dd drivers to accept a Metal engine.
- **`release_workspace` and `memory_report` (F6).** Drop every `MBuf` (values, `grad_arena`) and reset the graph
  cache; per-category byte counts.
- **Lifetime-planned arena (F8).** Plan data and gradient offsets by lifetime (each op declares the forward data
  its backward reads; gradients zeroed when their lifetime starts) into one data+grad arena of `MBuf` views,
  keeping the single gradient clear; an A/B switch and a bit-identity test as `tests/test_cuda_memory.py`.

## Optimisations (keep only if faster on the Apple GPU)

- **Specialised conv kernels for materialised attention weights (O1).** Extend `conv_fwd_jit` and the receiver
  kernel to read `w` from the materialised E x K weights and accumulate their gradient (as done on CUDA in #23).
- **Receiver pass: group CG entries by m2 (O2).** Hoist the distinct `h*g` products, accumulate
  `tq[m2] = sum cg*hg` (one FMA per entry), then `gw += y[m2]*tq` and `gyl[m2] += w*tq` once per m2. The receiver
  pass is ALU bound on Metal.
- **Forward and sender passes: `c(m1, M) = sum cg*y` factorisation (O3)**, as CUDA's `gen_contract`.
- **Channels per thread 2/3 in the receiver and sender kernels (O4)** (2 when C % 64 == 0, 3 when C % 96 == 0),
  sharing spline location, Y loads and the factored `c(m1, M)`; watch register pressure.

## Tests

- **All 24 variants on Metal fp32 (V2):** widen `METAL_VARIANTS` in `tests/test_metal.py` to every entry of
  `model_cases.VARIANTS` (Chebyshev with the reference force cases), and widen the MPS `compute_device` and CPU
  fp32 cross-checks to a few more variants (gaussian/soft transforms, agnostic, att_mixed, embedding_density,
  no_apply_cutoff, one_layer).

Refuted during the review (not to do): Metal device-resident node inputs (the joint embedding is computed on the
host on CUDA too), an on-device Metal neighbour list for the MPS path (no measured need), the receiver pass's
4-edge batching and float4 harmonic loads (no reason to expect a gain on Apple GPUs), indirect-command-buffer
replay for small systems (measurements argue against it).
