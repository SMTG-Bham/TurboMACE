# Test experimental HIP execution modes

The default HIP engine uses eager execution and generic kernels. The generated add and replay options produced correct outputs in scoped MI210 tests. Replay gave at most a 1% gain across the tested sizes. Radeon and wave32 remain unqualified. See [Run on AMD GPUs with HIP](hip.md) for supported inference and the [MI210 measurement notes](https://github.com/SMTG-Bham/TurboMACE/issues/209#issuecomment-7550407168) for test conditions. The MI210 tests passed for fp64 and fp32, each with exact and spline radials. Generated add was 2.8–3.2% slower in the measured cases. Peak-memory qualification remains pending.

## Try a generated node-add kernel

Set `TM_HIP_RTC_ADD=1` and point `TM_HIP_RTC_LIBRARY` to the absolute path of the pinned HIPRTC provider. An optional absolute `TM_HIP_RTC_CACHE` directory persists compiled code across processes. `TM_JIT=0` disables this path. Only the forward node-add operation is specialised.

Check `model.engine.memory_report()["rtc_add_launches"]` after running a model containing the operation. Compare outputs with the default engine. A successful call can use a generic fallback, so a positive launch count is necessary to demonstrate coverage. The provider and its required embedded compilation inputs must stay fixed over a run.

## Compile symmetric contractions on demand

This experimental path needs an absolute `TM_HIP_RTC_LIBRARY` as above.
It uses HIPRTC to specialise the depth-first walk (DFS) to the model's
monomials, components and output slots. Enable it before loading a model.

```bash
export TM_HIP_RTC_LIBRARY=/opt/rocm/lib/libhiprtc.so
export TM_HIP_RTC_CACHE="$HOME/.cache/turbomace/hiprtc"
export TM_HIP_RTC_SYMCON=1
export TM_HIP_SYMCON_NODES=1
```

One thread evaluates a channel of one node. Set `TM_HIP_SYMCON_NODES=2`
to share each coefficient load across two adjacent nodes with the same
element slot. A different slot runs separately. A missing second node
produces no store. Every forward and backward kernel uses 128 threads
per block. Use eager execution for these tests. Opting into HIPRTC
disables experimental graph replay.

The engine prepares and resolves every part in both directions before
launching any of them. The first part writes all outputs. For input
gradients, it respects the planner's overwrite decision. Later parts
add partial sums in walk order. The engine reads current coefficient
and element-slot pointers on every launch. A failed launch propagates
to the caller, since replay could add a partial gradient twice.

A missing compiler, rejected program or source limit selects the generic
implementation and records a notice. Check `model.engine.memory_report()`
for `rtc_symcon_preparations`, `rtc_symcon_launches`, `rtc_symcon_nodes`,
`rtc_symcon_fallbacks`, cache hits and `rtc_symcon_retained_code_bytes`.
The byte count covers retained host code objects. Driver allocations and
loaded modules need an external profiler. Allocation errors and lost
device contexts propagate.

The walk must satisfy the ordinary DFS limits. There are at most 64
input components, 64 output components, 64 coefficient pointers, 32 parts
and 20,000 walk nodes plus output pairs. A monomial and its pairs must
fit together. The compiler accepts at most 1 MiB of source per part and
direction, and 16 MiB per operation. `TM_SYMCON_JIT_MAX` can lower the
20,000 limit. `TM_SYMCON_JIT_PART` sets the target nodes plus pairs per
part, capped at 2,000. It defaults to 128 for one node per thread and
64 for two. Use the same value on both runs to isolate coefficient reuse.
`TM_JIT=0` disables generation. `TM_SYMCON_DFS=0` selects the per-block
implementation.

### Qualify the generated programs

Use a separate process for each setting. The first command checks
overwrites, mixed species, tails, failures, repeats, workspace release
and the CPU and MACE references. Check the skip summary and repeat it
with `TM_HIP_SYMCON_NODES=2`. The benchmark checks timed submissions,
including in the separate event-profile process. It rejects silent
fallbacks. Run on the same idle card with fixed clocks and CPU affinity.

```bash
python -m pytest -m hip -rs tests/backends/hip/test_hip_inference.py \
    -k 'symcon or all_variants_against_cpu_and_oracle'
export TM_SYMCON_JIT_PART=64
for mode in block walk rtc pair
do
    python -m bench.hip --symcon "$mode" --scopes graph --repeats 1 2 \
        --variants residual density att scalar --event-calls 2 \
        --require-controlled --output "symcon-$mode.json"
done
python -m bench.suite compare symcon-walk.json symcon-rtc.json \
    --compare-hip-symcon --require-controlled
python -m bench.suite compare symcon-rtc.json symcon-pair.json \
    --compare-hip-symcon --require-controlled
```

For a trained model pass `--model model.tmace` with one variant.
Compare cold and warmed wall time, atom-steps/s, per-operation events,
peak device memory and host RSS. Investigate any slowdown above 3%.
Check occupancy, memory bandwidth and spills on device.

ROCm 6.3.4 compiled the two OMAT-0-medium layers for gfx90a and gfx1100.
With the default part sizes the compiler reported zero vector-register
spills and zero private segment bytes for all 248 code objects across
the two targets, both precisions and both node counts. These are offline
compiler results. Device accuracy and performance remain open in #226
and #239.

## Test graph replay

`TM_HIP_EXPERIMENTAL_GRAPH=1` enables an experimental replay path for untiled inference without polar ops, halos, per-atom virials, node inputs, profiling or HIPRTC kernels. `TM_GRAPH=0` disables it. The first eligible call warms resources. Other schedules use eager execution. Check `experimental_graph_captures` and `experimental_graph_replays` in `memory_report()` and compare changing geometry against eager results. A graph launch failure propagates to the caller.

## Check batched bead forces

Run this qualification tool on an AMD GPU with a local H/O model and a new output directory.

```bash
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device hip:0 --output hip-pimd
```

The runner compares HIP bead energies and forces with CPU fp64 and records throughput and peak engine-owned device memory. `--device cpu` exercises the reference check. Add `--resident` to exercise the shared sampler as well.

For experimental sampling, set `TM_HIP_PIMD=1` and pass a model loaded on
`hip:0` to [pimd](pimd.md). This requires ROCm PyTorch and a HIP build with
caller streams, prepared graphs and device neighbour search. Use one card and
a single-head short-range model without dispersion. The sampler uses eager
propagation and synchronises each step by default. A failed allocation splits
a force call between whole bead systems. Multi-device PIMD remains disabled
for HIP. AMD qualification is pending (#269).

```bash
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device hip:0 --resident --output hip-pimd-resident
python -m pytest -m hip tests/backends/hip/test_hip_pimd.py
```

The resident check uses four beads and two walkers. It compares full batches,
one bead system per call and a checkpoint restart against a seeded CPU run.
The report includes centroid forces, kinetic estimators, trajectory and
momentum errors, full-call wall times, bead-atom steps/s and peak memory.
These short tests check execution and parity. They leave long-run sampling
statistics and performance qualification to separate measurements.

The i-PI socket client uses the ASE calculator and accepts `--device hip:0`
independently of the sampler switch. To check the socket against an installed
i-PI executable, set `TM_IPI` to its path and `TM_PIMD_MODEL` to a water
program, then run
`python -m pytest -m hip tests/pimd/test_pimd_ipi.py -k client_serves`.
