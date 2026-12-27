# Test experimental HIP execution modes

The default HIP engine uses eager execution and generic kernels. The generated add and replay options produced correct outputs in scoped MI210 tests. Replay gave at most a 1% gain across the tested sizes. Radeon and wave32 remain unqualified. See [Run on AMD GPUs with HIP](hip.md) for supported inference and the [MI210 measurement notes](https://github.com/SMTG-Bham/TurboMACE/issues/209#issuecomment-7550407168) for test conditions. The MI210 tests passed for fp64 and fp32, each with exact and spline radials. Generated add was 2.8–3.2% slower in the measured cases. Peak-memory qualification remains pending.

For the benchmark commands below, bind the process to a subset of host CPUs
on the device's socket. On Linux, `--require-controlled` checks host affinity
and samples node CPU activity before and during the timing window. For
multiple host threads set `OMP_PROC_BIND=close` and `OMP_PLACES=cores`.
Check the recorded `environment_check` warnings if a run fails. Monitor
GPU use and clocks separately on an exclusive device. Repeat older HIP
runs that lack these host observations before using this comparison gate.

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

## Compile convolution kernels on demand

The default HIP implementation uses the generic forward, receiver
and sender kernels. For a controlled trial, configure an absolute
`TM_HIP_RTC_LIBRARY` as above and set these options **before loading**.

| Setting | Effect |
| --- | --- |
| `TM_HIP_RTC_CONV_FWD=1` | Specialise the forward path to the packed convolution schedule. |
| `TM_HIP_RTC_CONV_RECV=1` | Generate receiver derivatives for harmonics, distances and materialised weights. |
| `TM_HIP_CONV_OUTPUTS` | Output components per forward launch, 1 to 64. Default 16. |
| `TM_HIP_CONV_TERMS` | Receiver budget per launch, 1 to 2048. Each instruction costs one plus its number of coefficients. Defaults are 56 for fp64 and 128 for fp32. |
| `TM_HIP_CONV_GHBUF=1` | With the generated receiver, store input gradients per edge for an ordered sender sum. |
| `TM_HIP_CONV_GHBUF_BYTES` | Optional limit on extra edge storage in bytes. Zero refuses every allocation. |
| `TM_HIP_CONV_REVERSE=1` | Try a single backward traversal of reciprocal edges on synchronous host inputs. Requires the generated receiver. |
| `TM_HIP_CONV_LOC=1` | Share cubic spline locations between the generated forward and receiver. Requires both directions. |
| `TM_HIP_CONV_LOC_BYTES` | Limit extra location storage in bytes. Defaults to 64 MiB. Zero refuses every allocation. |

The forward kernel assigns each output component to a single launch.
Every lane participates in both shared-memory barriers, including the
last incomplete channel group. The receiver uses independent groups of
32 lanes on both wave sizes. It keeps the next edge's sender and
distance ready, and processes all channels of a weight derivative in the
same launch. The stream orders the additions to the harmonic and
distance gradients. Changing partition boundaries can change rounding.

The two directions can be enabled independently. They support spline
tables, exact radial weights and stored attention weights. Each direction
resolves all of its kernels before the first write. Missing compilers,
overlapping weight ranges in the receiver, programs over 1 MiB per
part or schedules requiring more than 32 parts select the corresponding
fallback. `TM_JIT=0` disables generation. Use eager execution for these
trials. A launch error propagates to the caller.

### Measure location reuse

The [A100 measurements in #124](https://github.com/SMTG-Bham/TurboMACE/issues/124)
put the standalone lookup pass at 0.56 ms in a 216.6 ms call. The HIP
control performs the lookup inside **each** generated part. Splitting to
avoid spills can repeat the species gather and interval arithmetic.
The experiment trades these reads and calculations for an extra launch
and a write followed by reads of 12 bytes per edge in fp32 or 20 in fp64.
The balance depends on partition count, wave size and memory traffic.

The first consumer computes the row, local coordinate and inverse spacing
using the same shared or per-pair grid as a direct lookup. At and beyond
the cutoff, the row is negative. All parts keep their existing coefficient
layout and accumulation order. The cache expires at every new geometry,
even with an unchanged neighbour-list version. Only full, untiled passes
with a single cubic provider qualify. Exact and materialised weights,
halos, mixed precision, checkpointing and allocation refusals keep direct
lookup. The generic kernels and sender are unchanged.

Set the HIPRTC library path as above. Start on one idle card, with the
same pinned CPU, extension, compiler, model and graph in both processes.

```bash
python -m pytest -m hip -rs tests/backends/hip/test_hip_inference.py -k convolution_locations
for mode in both locations
do
    python -m bench.hip --conv "$mode" --radials spline --scopes graph \
        --variants residual density --repeats 1 2 --event-calls 2 \
        --require-controlled --output "lookup-$mode.json"
done
python -m bench.suite compare lookup-both.json lookup-locations.json \
    --compare-hip-conv --require-controlled
```

The benchmark checks `hip_loc_fills`, `hip_loc_hits` and `hip_loc_refusals`
across the timed calls. Each cached call must fill once and reuse that
result on every other forward or receiver pass. `conv_spline_loc` gives
the retained bytes. Check the energy, force and virial errors, compare
wall time, atom-steps/s, peak device memory and host RSS, then repeat
with a local trained model. Keep direct lookup as the default pending
results on Instinct and Radeon. Investigate regressions above 3%.

### Measure the sender memory tradeoff

An eligible backward pass reuses an allocation of
`edges × widest input × bytes per feature` across layers. The width
includes all input components of layers that need an input derivative.
Each layer clears its rows, so cutoff edges and inactive skin entries
contribute zero. Each sender sums contributions in transpose order.

The planner checks available memory before each call and reserves 15%
headroom. It uses the original sender when space is insufficient, the
byte limit is exceeded or the optional allocation runs out of memory.
Tiling, checkpointing, sender chunks, counts-only graphs and halo plans
keep the original sender. The independent buffered program can also fail
preparation without invalidating the ordinary receiver.

Use `memory_report()` to check `conv_gh_edge` for retained bytes,
`hip_gh_cols` for planned width, `hip_gh_gathers` for completed dispatches
and `hip_gh_refusals` for memory refusals. The `rtc_conv_fwd`,
`rtc_conv_recv` and `rtc_conv_buffer` prefixes cover preparation,
launches, cache hits and fallbacks. The `hip_conv_*` counters include
the number of operators, loaded parts and generic calls.

### Compare generated and generic convolution

Use a fixed binary on an idle AMD device with controlled clocks and
affinity. First run the hardware tests with the compiler available.
Review skips, then compare each mode in a new process.

```bash
TM_HIP_RTC_CONV_FWD=1 TM_HIP_RTC_CONV_RECV=1 \
    python -m pytest -m hip -rs tests/backends/hip/test_hip_inference.py \
    -k 'convolution or all_variants_against_cpu_and_oracle'
for mode in generic forward receiver both unsplit buffered
do
    python -m bench.hip --conv "$mode" --scopes graph --repeats 1 2 \
        --variants residual density att --event-calls 2 \
        --require-controlled --output "conv-$mode.json"
done
for pair in generic:forward generic:receiver generic:both unsplit:both both:buffered
do
    python -m bench.suite compare "conv-${pair%:*}.json" "conv-${pair#*:}.json" \
        --compare-hip-conv --require-controlled
done
```

The unsplit trial requires one program per operator in each direction.
Buffered trials require actual sender gathers during timing. Both the
timing and profiling workers check counter differences. Comparison also
requires bitwise repeats, matching settings outside the schedule and the
same HIP extension hash. Repeat with trained models using `--model` and
one variant. Record kernel profiles, wall time, atom-steps/s, peak device
bytes and host RSS, and investigate regressions above 3%.

For the second OMAT-0-medium convolution, ROCm 6.3.4 targeting gfx1100
reported 23 vector spills for an unsplit fp64 forward program and 128
for its receiver. With the defaults the compiler reported zero for
all three forward and both receiver parts. The extra launches need
device measurements to establish the overall cost. Device accuracy,
race checks, memory traffic and throughput remain open.

### Test reverse edges on a bounded graph

The CUDA experiment in [#124](https://github.com/SMTG-Bham/TurboMACE/issues/124)
found that extra registers could outweigh the cost of a separate sender
pass. This HIP trial uses a different schedule. Two 32-lane groups in a
workgroup each traverse one complete receiver row. For an edge from
`s` to `n`, the reverse contribution to the input derivative at `n` uses
the output derivative at `s`. The radial weight is the same and each
harmonic of odd degree changes sign. Each lane accumulates its channels
in a private column of shared memory. This avoids an atomic sum and
uses at most 32 KiB of shared memory per workgroup. A wave64 can lose
utilisation when the two rows have different lengths.

The CPU checks for a unique partner with swapped endpoints and opposite
Cartesian shift, including periodic self images. It retains two index
arrays for up to 1,048,576 edges (8 MiB). It rechecks pairs on **every**
call because a cell update can change the shifts at the same graph
version. A new version or a changed ordering requires sorting again.
Only reciprocal spline tables and complete, untiled graphs qualify.
Missing or duplicate edges, asymmetric shifts, exact or materialised
weights, halo exchange, checkpointing, alchemical weights and borrowed
device inputs retain the separate sender. Leave gradient buffering and
location reuse off for this trial.

On ROCm 6.3.4 the initial fully unrolled OMAT-0-medium fp64 experiment
reported up to 648 vector spills on gfx90a and 940 on gfx1100. With
lane-private shared storage, a loop over channel slabs and at most 32
terms per reverse part, the compiler reported zero spills for both
precisions on both targets for OMAT-0-medium and MP-0b2-small. The
extra launches, shared memory traffic and host checks can still be
costly. These are compiler observations only.

```bash
python -m pytest -m hip -rs tests/backends/hip/test_hip_inference.py -k reverse_convolution
for mode in separate reverse
do
    python -m bench.hip --conv "$mode" --radials spline --scopes graph \
        --repeats 1 2 --event-calls 2 --require-controlled --output "edges-$mode.json"
done
python -m bench.suite compare edges-separate.json edges-reverse.json \
    --compare-hip-conv --require-controlled
```

Both modes cap the receiver at 32 terms. Repeat with `--model` and a
trusted local checkpoint. Check `hip_reverse_host_bytes`, the number
of validated graphs, and the passes and launches per timed call. Any
re-sort, rejection or fallback during timing invalidates the comparison.
Keep this off by default. Require matching energies, forces and virials,
bitwise repeats and an end-to-end improvement above 3% including host
work before considering wider trials. Report atom-steps/s, peak device
memory and RSS alongside profiles and wall time.

## Compare grouped linear maps

HIP uses hipBLAS for dense and element-dependent linear maps by default.
To try the experimental fp32 or fp64 kernel, set `TM_HIP_LINEAR_ROWS`
to an integer from 1 to 256 before loading the model. Zero turns it off.
The limit is in rows of a matrix product, including the `2*l + 1`
components and counted separately for each nonempty element range.

The kernel uses ordinary fused multiply-adds in the feature precision.
A workgroup covers eight rows and 32 output columns. In both directions
it reads weights in contiguous runs and sums contributions to a block
in path order. Bias and density scaling still use the existing kernels.
A grouped call needs no new persistent device buffers.

A call stays on the generic implementation unless **all** its products fit.
The kernel supports widths up to 512, at most 16 output groups and 24
products including repeated element and ghost ranges. Unwritten output
blocks also select hipBLAS. The device and compiled images must agree on
gfx90a with wave64 or gfx1100 with wave32. Feature-qualified images
require an exact match. Other architectures keep the generic path.

Start with the native checks. On the same idle device compare two
processes from the same build. The value 128 is a trial limit.

```bash
python -m pytest -m hip -rs tests/backends/hip/test_hip_inference.py -k small_linear
for rows in 0 128
do
    python -m bench.hip --linear-rows "$rows" --scopes graph --repeats 1 2 \
        --variants residual density att --event-calls 2 --require-controlled \
        --output "linear-$rows.json"
done
python -m bench.suite compare linear-0.json linear-128.json \
    --compare-hip-linear --require-controlled
```

The comparison requires bitwise repeats and checks the row limit,
the binary and the counts of grouped forward and backward launches
between the start and end of timing. The report includes the number
of products these launches handle and the number of operations that
fell back. `hip_event_profile.linear_shapes` describes remaining
hipBLAS submissions and bias launches. Use the control to see the
original row counts and strides. Run again with trained models and
check total wall time, atom-steps/s, peak memory and numerical errors
before choosing a limit. There is no measured AMD crossover yet.

## Count small-graph reductions

The HIP adapter inherits two CUDA cutoffs. The short force/virial path
uses up to 1,280 atoms and standalone ZBL switches from a block per
receiver to a logical warp above 4,096 atoms. Neither cutoff is
qualified on AMD. Measure Instinct and Radeon separately. Record the
gfx target, wave size, ROCm version and exact model with each result.

Start with the shape tests. They include empty batches, one isolated
atom, a row of 170 periodic images and a mixture of systems. Then run
two modes from **one row** of the table on a single idle device. Use a
fresh process for each mode because the engine caches policy switches.

| Family | Modes passed to `--reductions` | What changes |
|---|---|---|
| Energy | `energy-split`, `energy-fused` | Separate additions or one energy kernel each way. Both disable readout composition so the energy operation runs. |
| Fold | `fold-off`, `fold-on` | Separate or folded system energy, gradient seed and eligible virial finalisation. |
| Tail | `tail-auto`, `tail-separate`, `tail-small`, `tail-warp`, `tail-fused` | Derivative, force and virial launches. Warp and fused need one system. The experiment disables convolution derivative fusion. |
| ZBL | `zbl-auto`, `zbl-block`, `zbl-warp`, `zbl-forward`, `zbl-pair` | Block or warp per receiver, or share the paired density reduction in the forward or both directions. Sharing needs two eligible density terms. |

```bash
python -m pytest -m hip -rs tests/backends/hip/test_hip_inference.py -k reduction_shapes
for mode in zbl-warp zbl-pair
do
    python -m bench.hip --reductions "$mode" --variants density_zbl \
        --structure triclinic --scopes resident --repeats 1 3 --event-calls 2 \
        --require-controlled --output "$mode.json"
done
python -m bench.suite compare zbl-warp.json zbl-pair.json \
    --compare-hip-reductions --require-controlled
```

The triclinic cell includes short contacts inside the repulsion cutoff.
Use `--batch 2` for two systems. For an initial threshold sweep use
`--structure bulk --repeats 5 6` for forces and `--repeats 8 9` for
ZBL. Those single-system cells contain 1,000 and 1,728 atoms or 4,096
and 5,832 atoms. Check available device memory first. Repeat with
`--model` and a trusted local checkpoint. The auto modes apply the
inherited size tests with the other switches in their family fixed.

For graph replay, replace `--event-calls 2` with `--replay direct` on
**both** sides, and save separate reports. Inspect
`memory.hip_timed_reductions.kernels_per_call`. It counts the selected
energy, density, ZBL, zeroing and force/virial kernels only. This excludes
copies, library calls and the rest of inference. Eager measurements
use submission counters around timing. For a replay the counts come
from the captured pipeline. The runner checks that all timed calls
replayed and no new reduction kernels were submitted by the host.
`--scopes graph` works for eager host-array tests without ROCm PyTorch.

The comparison checks the extension hash, dispatch counts and bitwise
repeats. Compare wall time, atom-steps/s, process RSS and peak owned
device bytes alongside the oracle errors and separate event profile.
Keep the existing thresholds until measurements on each target show
a repeatable latency benefit without regressions elsewhere.

## Test graph replay

`TM_HIP_EXPERIMENTAL_GRAPH=1` enables an experimental replay path for untiled inference without polar ops, halos, per-atom virials, node inputs, profiling or HIPRTC kernels. `TM_GRAPH=0` disables it. The first eligible call warms resources. Other schedules use eager execution. Check `experimental_graph_captures` and `experimental_graph_replays` in `memory_report()` and compare changing geometry against eager results. A graph launch failure propagates to the caller.

## Check batched bead forces

Start with a trusted, single-head H/O export. Use a new output directory each time.
To check both precisions before reserving a device, run on CPU with PyTorch and ASE.
A saved program needs no MACE installation on the worker.

```bash
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device cpu --check-precisions --resident --output cpu-pimd
```

In `qualification.json` check the two `cpu_controls` entries. Each compares 24 frozen
bead systems against CPU fp64, both packed together and in reverse order with a
one-system batch limit. CPU `compute` ignores `max_atoms`, so the reverse CPU
check makes one explicit call per system. HIP uses a single call with the batch
limit to exercise the device's own partitioning. Inspect the largest absolute
error per output, including
the corresponding signed values, index, step, bead and structure ID. Per-walker
averages have a null bead. In each order there are 48 energy and force comparisons
and 18 comparisons of potential, centroid force and centroid-virial kinetic energy.
A failure returns a nonzero exit status and prevents timing that precision. Retain
the measurements for comparison with any device failure. A CPU control leaves
`modes` empty. It cannot qualify a GPU.

Compare `environment.cpu_isa`, `environment.cpu_compile_features` and the
`extensions` hashes when checking a result on another host. A native `base`
module can use AVX2 and FMA while a portable `base` module uses BLAS for
linear layers. Older binaries can report null features. Keep the
[CPU kernel settings](../reference/configuration.md) fixed and compare both
layouts. The same model can miss a different fp32 limit in separate calls.

On an AMD GPU run the following with the same model digest.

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
Every timed repeat must match both the CPU run and the warmup. See
`timed_max_absolute_errors` for each repeat, including centroid forces, kinetic
estimators, radius of gyration, trajectory and momentum errors. The report also
gives full-call wall times, bead-atom steps/s and peak memory.
These short tests check execution and parity. They leave long-run sampling
statistics and performance qualification to separate measurements.

The i-PI socket client uses the ASE calculator and accepts `--device hip:0`
independently of the sampler switch. To check the socket against an installed
i-PI executable, set `TM_IPI` to its path and `TM_PIMD_MODEL` to a water
program, then run
`python -m pytest -m hip tests/pimd/test_pimd_ipi.py -k client_serves`.
