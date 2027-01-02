# Checked fixed-cell CUDA submission

The [native profile](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-native-reprofile.md) included a diagnostic
that bound the arguments and skipped eligibility checks. The production
candidate keeps those checks. On eligible fixed-cell hits the native
binding tests the displacement bound, copies positions and the matching
cell into the pinned inputs and calls the engine. Reuse still depends
on the graph versions, labels, periodicity, device, pinned buffers,
output layout and environment. The stream is queried for each call.
A failed motion check falls through to the full decision. The per-atom
radius filter and the 0.8 Å trial use their own paths.

## Wall time

[Final gates and paired timings](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-fixed-call.csv) include median
wall time, atom-steps/s, dispersion, peak process RSS before validation,
CUDA event cycles, MPA-0 profiles, binary hashes and numerical errors.
Negative change means a faster public call. Paired savings are the
median baseline time minus candidate time within each block, in µs.

| GPU, job | Model | Atoms | Wall µs | Change | Paired saving | Wins / 30 |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060, rtx-fixed19 | MPA-0 | 64 | 614.1 → 580.5 | -5.47% | 7.76 | 28 |
| RTX 3060, rtx-fixed19 | MPA-0 | 128 | 1034.1 → 1010.5 | -2.28% | 6.46 | 22 |
| RTX 3060, rtx-fixed19 | OMAT-0 | 64 | 581.9 → 585.9 | +0.69% | 10.31 | 24 |
| RTX 3060, rtx-fixed19 | OMAT-0 | 128 | 988.5 → 982.1 | -0.64% | 8.05 | 19 |
| A100, 65150201 | MPA-0 | 64 | 278.4 → 280.0 | +0.56% | 8.97 | 30 |
| A100, 65150201 | MPA-0 | 128 | 382.7 → 370.9 | -3.07% | 7.68 | 30 |
| A100, 65150201 | OMAT-0 | 64 | 277.6 → 278.8 | +0.42% | 7.71 | 30 |
| A100, 65150201 | OMAT-0 | 128 | 380.1 → 370.7 | -2.47% | 7.45 | 30 |
| B200, 1024005 | MPA-0 | 64 | 154.3 → 151.5 | -1.81% | 3.08 | 30 |
| B200, 1024005 | MPA-0 | 128 | 186.5 → 183.9 | -1.40% | 2.96 | 30 |
| B200, 1024005 | OMAT-0 | 64 | 154.9 → 152.4 | -1.64% | 2.72 | 29 |
| B200, 1024005 | OMAT-0 | 128 | 186.9 → 184.0 | -1.55% | 2.85 | 30 |

**Decision.** Retain the checked submission. All 12 final rows passed
the 3% comparison. All 12 paired medians improved and 332 of 360
blocks favoured the new path. Separate processes gave three small
losses of 0.42–0.69% at 64 atoms. The corresponding paired results
favoured the new call in 84 of 90 blocks. At 128 atoms both methods
of timing showed a saving for each export and GPU. The host saving
is small compared with normal variation in isolated RTX runs.
The MPA-0 A100 and B200 128-atom forward and receiver medians were
unchanged at the resolution of the per-op profile.

## Controls and accuracy

All 76 portable CUDA checks passed on each GPU with MP-0, MPA-0
and OMAT-0, including a current-stream change on a native hit.
Baskerville 1024010 passed the expanded 88 checks with the same
binary. These also cover replacing the pinned input allocation,
disabling direct transfers, changing a label and exceeding the
motion bound outside the sample. Lean 4.24 and the Python 3.12
Sphinx build with warnings treated as errors passed.

[Additional B200 MPA-0 controls](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-fixed-limits.csv) in job
1024006 used the unmodified suite and the `cuda_auto_small`,
`cuda_auto_limits`, `cuda_auto_large` and `cuda_density_auto` configs.
All 11 rows passed. The 8-atom median fell 2.24%. At 17,576 and
32,768 atoms the median fell about 0.17%, too small for a general
large-system speed claim. Across these and the final small gates,
maximum errors against CPU exact radial were below 1.17e-7 eV/atom,
2.12e-6 eV/Å and 1.45e-8 eV/Å³.

The bound and its floating-point margin are shared with the previous
fixed-cell check. [Verlet.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) checks the
fixed-cell inequality over exact rationals. The same double inputs
reach the engine, including when returning to a reference cell after
strain. CUDA fp32 atomic sums can still round differently. The full
spline fit and validation, cutoff, feature precision and MD state
are unchanged. The gate checks CPU exact radial parity on the last
frame. The event diagnostic compares the last frame to a fresh
CUDA search. The paired experiment compares the two automatically
reused paths. Device snapshots include other processes, and Torch's
allocation peak excludes native engine buffers.

## Provenance

Use the [small-graph gate](cuda-early.md#reproduction) and the staged
builds from the [previous profile](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-native-reprofile.md) at
`babc792609b31b3aa9eec86b7ccd05aa390ea210`. Recompile the binding,
keep the same CUDA library and replace only the Python reuse policy.
The final candidate is identified by the following SHA-256 hashes.

- `cpp/bindings/module.cpp` `a45ec00570312acd85fdce008ca012fa65e4d4134b4b5fc13ef3a9f433c63bd3`
- `python/turbomace/_auto_skin.py` `5937e9eb3a3e3b1fde5337d4401933f5f93b8b4a92ebbe6ed4bba29523c51e45`

The [initial trial](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-fixed-pilot.csv) loaded the baseline first.
RTX run rtx-call19, A100 65149969 and B200 1024003. Its binding
`f7340124095a1cc01792f742d7aefb00245eb1c2ed5576f50854f6f2cd48c1e1`
duplicated the fixed-cell predicate. Its Python file
`9f57d6d303368fc2e85106a563f31fb1e8775c8d2de824780eeceb081c7f228f`
held the reference record. The final version shares the predicate,
checks both topology versions and avoids retaining the whole record.

For the final gate run the candidate first in separate workers. Use
64 and 128 atoms, both medium exports, one thread, 1,536 warm-up
calls and 31 samples of 64. Run `python -m bench.suite compare` per
export. Use 32 consecutive calls for the separate `TM_PROFILE=1`
medians. For the alternating comparison load the new binding and
swap only the Python submission functions on the same model and
graph. After 40 cycles of 32 frames, collect 30 blocks alternating
ABBA and BAAB. Each letter runs all 32 frames with updated positions.
Average the two times for each implementation in a block before taking
the paired difference. Synchronise before and after each cycle.
