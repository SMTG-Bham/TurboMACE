# Fixed-cell CUDA rebuilds in single-structure compute

Tested on shared Baskerville B200 nodes on 15 December 2026. This isolates
the rebuild changes against 80653e6a with the same automatic padding in
both arms. The measurements exclude subsequent lifetime policy changes.
The [per-pair CSV](b200-rebuild-880.csv) includes throughput, memory,
latency and differences from fresh TurboMACE evaluation.

On eligible fully periodic cells up to 1,024 atoms, the search can reuse
the previous cell's device bin table when the cutoff and cell match. It
uses the existing species and system arrays if the order and labels match.
It still searches all positions and builds a fresh list whenever the
original validity rule expires. Supplying the GPU endpoints and integer
images to the packed engine call avoids separate preparation and staging.
The direct graph uses a unique version. A call that needs a different
output layout can prepare the list through the usual path.

## Results

Jobs 1014766–1014771 used the [four fixed-cell trajectories](b200-trajectory-880.md),
MP-0 medium and MPA-0 in fp32, mixed and fp64. Each arm replayed 40
warmup and 120 measured frames per order, with both orders repeated
three times. The native Symmetrix 0.3.1 evaluator was the middle arm.
Each library returned host energy, forces and stress or virial and managed
its own lists. For each model, precision and system the table uses the
median of three full means over 240 calls. No individual stalls were
discarded. Times below are medians across six such pairs per material.
The final columns use median paired percentage savings across those pairs.

| Material | Builds per 240 | Base rebuild µs | Direct rebuild µs | Step saved vs base | Step saved vs Symmetrix |
|---|---:|---:|---:|---:|---:|
| Crystalline Si | 12 | 1,204 | 889 | 5.23% | 3.33% |
| Melt-quenched Si | 16 | 1,225 | 902 | 6.51% | 15.51% |
| Liquid Al | 24 | 1,248 | 932 | 7.39% | 28.49% |
| CrMnFeCoNi | 18 | 1,315 | 1,115 | 4.47% | 28.61% |

A rebuild time includes inference on the new list. Median paired time
saved for these calls alone was 24.44%. Total replay saved a median
5.77% against the baseline (21/24 wins) and 19.31% against Symmetrix
(20/24 wins). Before aggregating repetitions, the respective win counts
were 61/72 and 58/72. The two TurboMACE arms experienced stalls of up to
92 ms. MPA-0 mixed lost to the baseline on Si and Al, with stalls above
50 ms. MPA-0 fp32 on crystalline Si remained 0.61% slower than Symmetrix.
These shared-node measurements are indicative and cannot establish a
controlled 3% regression gate.

MP-0 fp32 crystalline Si averaged 310.48 µs per direct call, or 1.65
million atom-steps/s. Shared process peak RSS was 1.05 GB at this point.
In the CSV, rss is cumulative process peak memory in bytes, torchpeak
is the PyTorch allocation peak excluding native allocations, and gpu is
a device usage snapshot across arms. Jobs 1014632 and 1014707 profiled
the host stages separately. Job 1014735 used TM_PROFILE=1.

## Correctness

Jobs 1014729–1014734 checked all 160 frames per configuration against
a second instance using skin=0, 3,840 comparisons in total. Largest
absolute component differences across all 24 pairs were 2.66e-8 eV/atom,
8.31e-7 eV/Å for forces and 4.09e-9 eV/Å³ for stress. Both targeted
runs passed 45 tests each (1014728 and 1014772). The tests include
a skew cell, periodic rewrapping, a different stream, layout changes,
skin changes, changed species and flags, coincident atoms and nonfinite
coordinates.
