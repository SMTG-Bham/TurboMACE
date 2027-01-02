# Portable CUDA spline experiments

19 December 2026. The reference is `1c68ae5ee445e50594f53dca63309fa5618ccc3e`.
All measurements below use existing fp32 spline MPA-0 and OMAT-0 medium
exports, energy, forces and stress, and one system per native
`compute([atoms])` call. No fitting, table validation or export changes.

## Receiver rows

**Reject both the reordered receiver and its two-path coefficient cache.**
A matching row allows reuse of four coefficients per path. Each edge still
needs its own coordinate and inverse spacing. The reordered version
uses the existing permutation for every staged load and writes derivatives
to the original edge. Only the atomic joint receiver participated.

| GPU | Adjacent hits, original → ordered | Wall savings from caching in order, 4,096 atoms |
| --- | ---: | ---: |
| A100 | 1.71% → 31.32% | −0.16% to +0.69% |
| B200 | 1.89% → 26.58% | −2.04% to −2.03% |
| RTX 3060 | Unavailable | +3.59% to +4.05% |

[Row counts](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-portable-matches.csv) pool the first 32 blocks of
each diagnostic launch at 512, 1,000 and 4,096 atoms, including the first
rattled frame, frame 64 and a further 0.09 Å Gaussian perturbation.
The first edge of each block is a miss. Instrumentation caused local
memory spills and fallback, so the second diagnostic allowed the spilling
kernel to run. No diagnostic printing ran during timing. The first B200
order-only version fell back and lost 3.42–4.55%. The second version
actually dispatched the ordered joint kernel and still lost 0.63–1.00%.
The first A100 order-only trial lost 4.66% at 1,000 atoms on MPA-0.
RTX 3060 at 1,000 atoms used the ordinary receiver, so differences
there cannot be credited to the cache. Only the first experiment ran
on RTX 3060. The second diagnostic has no desktop counts.

## Grouped linear products

**Reject the broader fixed-shape selection.** The grouped 128 × 128
products contained both single-term and multi-term segments. Other
observed shapes included 128 × 20 and 20 × 128. The first variant used
the existing constant dimensions and masked tails when a launch agreed
on shape. It also tried a masked scaled tail. The measured dense launches
used zero scaling mode. On A100 at 1,000 atoms, MPA-0 lost 3.02% and
OMAT-0 gained 1.45%. On RTX 3060 both lost about 1% at 4,096.
The second variant additionally selected a single-term loop on full
tiles. A100 gained 0.11–3.54%, B200 ranged from −0.03% to +0.15%.
Some shapes already used specialised code. The larger A100 gain
was not consistent across both models and the change did not establish
a portable benefit. Splitting heterogeneous launches was unnecessary
for the dominant shape.

## Forward convolution

The generic scalar paths can form one weighted input and share it across
3, 5 or 7 outputs. This removes 12 repeated scalar multiplications across
those three paths per edge and channel in the generated expression.
The compiler may fuse or schedule operations differently. Paired kernels
already handling the input separately are excluded. The initial screen
saved 0.72–0.97% on A100. The cluster repeat saved 0.46–1.07% on A100
and about 1.20% on B200 at 512 atoms. B200's paired path at 1,000 atoms
did not show a comparable gain. RTX 3060 lost 0.68–0.94% at 4,096.
These screening results motivated a separate, isolated build.

## Changing cells

**Reject the sufficient residual test.** The candidate checked the full
set of affine residuals in native code before constructing displacement
arrays in Python. It reserved a conservative rounding allowance and fell
back for marginal cases. [Changing-cell results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-strain-native.csv)
span −0.46% to +0.46% savings with identical hit counts. On RTX 3060 at
1,728 atoms, the profiled MPA-0 reuse check rose from 109 to 116 µs.
The check still computed the affine coordinates. These data cover hits,
not an acceleration of rebuilds.

The cell experiment used the initial large-window trial in both arms
with `neighbors.py` SHA-256
`f2d7af8751cd847d8dbdad4bd4ba5e6f91e20dbc13b7d85f7e31040b6578cda3`
and `2c3f4be9ee06065b21c0a96a13cebee862553f4113435cb2414180e9fb36184d`.
A100 job 65135312, B200 1023782 with gate continuation 1023791,
and RTX 3060 run `rtx-six`. Cell entries varied uniformly by ±0.006 Å
(seed 31) and positions by ±0.003 Å (seed 29), at 1,000 and 1,728 atoms.
Eight alternating block pairs used 32 warm-up and 32 timed frames.
Maximum fresh-search differences were 1.33e-8 eV/atom, 6.80e-7 eV/Å
and 2.51e-9 eV/Å³. All six [static controls](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-strain-gate.csv)
passed the 3% gate at 1,000 atoms with 32 warm-ups and nine samples of
32 calls. A fixed cell bypasses the experimental branch.

## Reproducing the screening measurements

[Kernel data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-portable-ops.csv) use positive percentages for lower
wall time. Revision 1 used jobs 65135532, 1023797 and `rtx-ksix`.
Revision 2 used 65135774 and 1023799. The following SHA-256 values
identify the isolated fp32 translation units, in convolution then
node-operation order.

- Revision 1 used `edc0fe2ec32854e825f43a7148844e6400fb7c2339de0561417060da9141577d`
  and `be7e1863f0bbada6576ddaf84b1019e3521d4723aebacf1cf03ed10c77e3888e`.
- Revision 2 used `18955c367298ad2ecc1ee7e2d192f23af3358e020fb2d82a9f56b855e4ac37de`
  and `2a7b761859690b66f49b4451fe124e4325053b530373fe4ba641f5b784cd07fd`.

Each revision selected one variant at a time within a single experimental
binary. `base` switched them all off. `order` changed traversal,
`row` cached coefficients, `both` combined these, `fwd` shared the
scalar input and `lin` selected linear specialisations. These were
diagnostic screens. Only separate static comparisons use the suite gate.

For each export, use 4.21 Å cubic MgO, a 0.01 Å rattle (seed 13) and
64 cumulative uniform displacements of ±0.003 Å per coordinate (seed 29).
Warm for 64 calls. Time five synchronised blocks over the last 32 frames.
Run variants once in each order. The reported wall time averages the
two process medians. Atom-steps/s divides atoms by this mean time in
seconds. Memory is peak process RSS and peak Torch allocations in bytes,
excluding native allocations from the Torch figure. Per-op CUDA event
medians in ms come from a separate profiling pass over the last 32 calls.
The receiver is included in backward convolution. `joint_median`
indicates whether the joint receiver was actually selected in profiling.
Maximum differences from the first control were 6.13e-9 eV/atom,
6.00e-7 eV/Å and 4.53e-9 eV/Å³.

The [Lean checks](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/PortableSpline.lean) cover row identity,
scalar sharing, fixed-width traversal and the residual budget. They do
not establish device dispatch, floating-point equivalence or performance.

## Isolated scalar forward trial

**Reject for the default path.** The A100 moving-frame gain did not carry
across models, sizes and GPUs. B200 improved at 512 atoms. Its 1,000- and
4,096-atom moving cases were slightly slower. A passing comparison
can still be slower than the reference.

| GPU | Moving time saved | Suite time saved | Gates passed |
| --- | ---: | ---: | ---: |
| A100 | +0.39% to +1.23% | -0.80% to +1.14% | 8/8 |
| B200 | -0.16% to +1.21% | -0.75% to +1.38% | 8/8 |
| RTX3060 | -0.59% to +1.86% | -2.10% to +1.73% | 4/4 |

Starting from the reference above, only `cpp/src/cuda/cuda_conv.cu`
changed to SHA-256
`d1fae491d6c900951e8be0f33494d1527edf9864f631f007e667913340d99f2e`.
The candidate required the ordinary fp32 spline generator with 128
channels, 16 harmonics, ten instructions and an untuned scalar input
with multiple output components. It left paired and deterministic
evaluation unchanged. It did not change the CUDA table or its checks.

[Moving results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-portable-scalar-native.csv) cover 512, 1,000 and
4,096 atoms on identical frames from the screening procedure. Each
process warmed for 192 calls and timed nine blocks of 32. Run order
was base, trial, trial, base. Compare the two process medians averaged
per variant. Maximum absolute differences from the first reference
were 6.48e-09 eV/atom, 5.68e-07 eV/Å and
3.59e-09 eV/Å³. The two focused tests on each GPU used
a perturbed MgO cell with a vacancy, a list hit and a rebuild against
CPU exact radial. This comparison checks backend and radial parity.

[Static comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-portable-scalar-gate.csv) used
`python -m bench.suite compare` on matched builds with
[the MgO matrix](../configs/cuda_mgo.json), 640 warm-ups on A100
(job 65136378) and 40 on B200 (job 1023811). RTX 3060
(`rtx-scalar6`) used the 512- and 1,000-atom end-to-end cases with
40 warm-ups and 32 calls per sample. All used nine samples.
Peak pre-validation RSS, Torch peak allocation, device snapshots and
CPU exact errors are recorded separately. The native test and the
suite did not time ASE or an external implementation.
