# Native CUDA activity and wall time after the portable changes

19 December 2026. Repeated the [three-change comparison](cuda-portable-results.md)
with unchanged runtime code at `c361d37eea4926c2a9ef4e68367d346e12baf7fd`.
No engine change, tuning switch or performance gate in this measurement.
The earlier implementation gates remain separate. [Measurements](cuda-native-reprofile.csv)
include timing dispersion, alternating orders, graph replay, active
edges, atom-steps/s, memory, frame hashes and numerical errors.

## Matched public calls

Symmetrix 0.3.1 default evaluator median time divided by TurboMACE
median time, with forces and stress on every call. Above one favours
TurboMACE. TurboMACE had the lower median in 26 of 30 MgO comparisons
using the complete A100 repeat. Both A100 jobs used the same physical
GPU and had the same three losses. Do not combine timings from different jobs.

| GPU, job | Model | 64 smooth | 128 smooth | 1,000 smooth | 1,000 fast | 1,000 jump |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060, rtx-recheck | MPA-0 | 1.049× | 0.993× | 1.096× | 1.181× | 1.133× |
| RTX 3060, rtx-recheck | OMAT-0 | 1.063× | 1.005× | 1.132× | 1.273× | 1.227× |
| A100, 65148479 | MPA-0 | 1.019× | 1.009× | 1.040× | 1.006× | 0.977× |
| A100, 65148479 | OMAT-0 | 1.044× | 0.988× | 1.038× | 1.008× | 0.981× |
| A100, 65148551 | MPA-0 | 1.058× | 1.008× | 1.038× | 1.006× | 0.978× |
| A100, 65148551 | OMAT-0 | 1.042× | 0.992× | 1.038× | 1.007× | 0.982× |
| B200, 1023970 | MPA-0 | 1.250× | 1.170× | 1.128× | 1.084× | 1.038× |
| B200, 1023970 | OMAT-0 | 1.289× | 1.174× | 1.130× | 1.087× | 1.034× |

## Separating wall time and CUDA activity

All times are µs per call. Bound is a diagnostic with prebound addresses and copied results, described below. Activity is from a separate trace. Use the complete A100 repeat here.

| GPU | Model | Case | TM wall | SX wall | Bound | TM activity | SX activity | TM wins |
|---|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 128 smooth | 1017.6 | 1010.8 | 992.9 | 941.9 | 905.7 | 11/30 |
| RTX 3060 | MPA-0 | 1000 jump | 8839.4 | 10012.2 | 8782.1 | 8620.6 | 9796.9 | 18/18 |
| RTX 3060 | OMAT-0 | 128 smooth | 1033.7 | 1038.7 | 1002.1 | 924.0 | 909.2 | 19/30 |
| RTX 3060 | OMAT-0 | 1000 jump | 8262.4 | 10134.5 | 8225.2 | 7984.4 | 9803.2 | 18/18 |
| A100 | MPA-0 | 128 smooth | 382.9 | 386.1 | 361.3 | 365.2 | 390.4 | 30/30 |
| A100 | MPA-0 | 1000 jump | 1579.1 | 1544.3 | 1551.8 | 1520.2 | 1512.2 | 0/18 |
| A100 | OMAT-0 | 128 smooth | 383.9 | 380.6 | 362.1 | 328.4 | 354.8 | 0/30 |
| A100 | OMAT-0 | 1000 jump | 1570.8 | 1542.5 | 1543.4 | 1512.8 | 1511.6 | 0/18 |
| B200 | MPA-0 | 128 smooth | 191.5 | 224.1 | 182.1 | 173.3 | 196.1 | 30/30 |
| B200 | MPA-0 | 1000 jump | 669.0 | 694.2 | 656.9 | 651.4 | 662.5 | 18/18 |
| B200 | OMAT-0 | 128 smooth | 191.9 | 225.4 | 182.4 | 173.1 | 195.9 | 30/30 |
| B200 | OMAT-0 | 1000 jump | 668.1 | 691.1 | 656.3 | 644.5 | 661.9 | 18/18 |

## What limits these calls

**1,000 atoms on A100.** Symmetrix won all 18 jump blocks on each
model in both jobs. The median wall deficit was 28–36 µs. Binding
the arguments on checked frames saved 27–29 µs. This is a useful
upper estimate of the opportunity in the public call. It includes
work required for correctness. The bound still trails Symmetrix on
MPA-0. TurboMACE won every 1,000-atom smooth and fast block.
In the repeat, the CUDA activity differences were only 8.0 and 1.2 µs
for MPA-0 and OMAT-0, against wall deficits of 34.8 and 28.3 µs.
The bound trailed by 7.5 and 0.9 µs respectively.

**Padding control.** Jump stored 122,000 directed edges with a mean
of 87,990 inside the cutoff, so 27.88% were inactive. Fast retained
94,566 with 6.30% inactive. Widening the initial smooth list from
0.04 to 0.48 Å took it from 92,000 to 122,000 entries. Actual distances,
frames and the mean 91,810 active edges were unchanged. A100 wall time
rose by 42–45 µs. In the repeat, MPA-0 activity rose from 1,468.5
to 1,506.7 µs and OMAT-0 from 1,462.2 to 1,504.5 µs. The forward
convolution alone added about 13 µs in both traces. This isolates the effect of that list choice, including
any scheduling change. The smooth control does not reproduce the
distances in jump. Its penalty and the binding estimate are separate
experiments and cannot be added.

**128 atoms.** Only 0.12% of stored edges were inactive on these
smooth frames. On the RTX 3060, MPA-0 lost by 6.8 µs, within the
13.3 µs median absolute deviation of paired differences. The
forward and receiver convolution kernels accounted for about 605 µs
of 944 µs summed TurboMACE CUDA events. On A100, OMAT-0 lost by
3–5 µs and MPA-0 won by about 3 µs. The bound saved about 21 µs.
The host path is a promising portable target, particularly for small
systems. The replay profiles also leave room in the convolution.
On A100 OMAT-0, TurboMACE had 26 µs less CUDA activity despite
the wall loss. Small differences in traces need care. A100 MPA-0
activity was 380 versus 383 µs in the first job and 365 versus
390 µs on repeat. TurboMACE led on every matched B200 case.

**Next experiment.** For jump, test a cheaper way to exclude inactive
edges before repeated convolution work. Check cost over short trajectories
and preserve all displacement and strain checks. At 128 atoms, measure
moving the checked submission into a single native call while retaining
current-stream handling, notices and result ownership. Do not lower
the skin globally. A black-box timing comparison cannot identify
the competitor's internal algorithms.

## Methods and scope

Use the [workload fixtures](../cuda_workloads.py), SHA-256
`93250195515ed32c683c5443eb4aff72b895b8da0cea461c9cbb7a4b64124bf2`.
Run the same MPA-0 and OMAT-0 medium exports as the previous comparison
in fp32 spline mode. Per GPU the engine module, Python runtime files
and model hashes matched the previous staged runs. Each case uses a
32-frame periodic trajectory. Smooth and fast combine two sinusoidal
displacements with scales of 0.005 and 0.09 Å. Jump draws independent
coordinate offsets in ±0.12 Å. Update positions for each call and include
host results. Compare `compute([atoms], forces=True, stress=True)` to
`evaluator.compute(positions, numbers, cell, pbc)` with the public default
skin. No third-party source or internal kernel attribution was used.

- Wall pass. Warm both public methods for 40 cycles at 64 and 128 atoms,
  six cycles at 1,000, check reuse over all 32 frames and run a final
  warm cycle per method. Rotate and reverse method order, synchronising
  before and after each block. Collect 30 blocks at 64 and 128 atoms,
  18 at 1,000. `tm_wins` counts faster paired blocks. Paired deltas
  subtract TurboMACE time from Symmetrix time. Even and odd block
  indices report sensitivity to reversing order.
- `floor` is a diagnostic only. On the same validated, fixed-cell
  trajectory bind TurboMACE's prepared addresses and stream, copy the
  current positions, invoke the engine and return copied forces and
  normalised stress. It skips public eligibility and motion checks.
  Its measured difference estimates avoidable and necessary host work
  together. It is unsafe as a general calling convention.
- Profile pass. In a separate process warm each method with four
  cycles, recheck the list, run another cycle and record a 32-call
  cycle with torch.profiler. Leave `TM_PROFILE` unset to preserve graph
  replay. Activity is the union of reported CUDA intervals divided by
  32, including copies. Event sums can double count overlap. These are
  instrumented durations, so wall time minus activity does not measure
  CPU time. Only TurboMACE events are grouped by kernel name. No hardware
  counters were requested.
- All TurboMACE default measurements retained their list across the
  sampled frames. Count directed entries within the physical cutoff
  using actual frame coordinates and stored periodic images. For the
  extra smooth MgO control override only the initial automatic build
  width to 0.48 Å and restore normal selection immediately. Si-512 jump
  is a TurboMACE-only control. Neither control enters the public ratios.
- For every frame compare energy per atom, forces and stress with
  a fresh TurboMACE `skin=0` search. This checks path parity against a
  common reference. It does not independently validate the potential.
  Peak RSS is the shared process high-water mark before parity checks.
  No per-method peak GPU allocation was measured.


## Repeatability and parity

The staged runtime was unchanged from `ebe96630501a6eb81761bcac98079b54c585823e`.
PyTorch versions were 2.8.0+cu128 on RTX 3060, 2.7.1 on BlueBEAR A100
and 2.15.0+cu132 on Baskerville B200. The first A100 job finished all
wall measurements before CUPTI failed with signal 11 after three
complete case traces. Blank activity fields indicate missing traces
or an unprofiled bound. Job 65148551 repeated wall timing and ran
each trace in its own process. All three GPUs have a complete set of
14 cases including controls. Each of the 45 recorded TurboMACE traces
had 32 graph launches. The CSV retains both A100 wall passes.

Maximum absolute differences across all frames and jobs, rounded up.

| Method | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| TurboMACE including controls | 1.268e-7 | 1.089e-6 | 1.572e-8 |
| Symmetrix | 3.204e-7 | 4.284e-6 | 4.897e-8 |
| Bound | 8.070e-8 | 1.198e-6 | 1.141e-8 |

The project handoff archive `reprofile-c361d37e.tar.gz` contains
the block samples, traces, build hashes and measurement scripts.
SHA-256 of `recheck.py` is
`dbb02cfad0efd45f0646e19a07c450a129fea538bcaf002a796a4fd5c327dd68`.
SHA-256 of the repeat driver `splitcase.py` is
`5531096ddce3ea69a2648e6f86a80404858555c473b2583f9235b5eba8709370`.
