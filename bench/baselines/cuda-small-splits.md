# Forward and receiver splits on dense small graphs

19 December 2026. The [native reprofile](cuda-native-reprofile.md)
found that convolution accounted for most GPU time on the RTX 3060
at 128 atoms. Tested two ways to reduce redundant work per receiver
on the second layer. The [gate data](cuda-small-splits.csv) keep
the arms separate. No hardware-specific selector was added.

**Decision.** Reject both changes for the default path. Nine of
12 forward cases and three of 12 receiver cases failed the 3% gate.
The worst losses were 9.66% for A100 forward and 5.78% for RTX
receiver, both at 64 atoms. On B200
the forward trial regressed by 5.48–8.22%. The receiver trial was
0.47–0.88% faster at 128 atoms but 2.09–2.32% slower at 64.

| GPU, job | Model | Atoms | Base µs | Forward µs | Receiver µs | Forward change | Receiver change |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3060, rtx-split19 | MPA-0 | 64 | 608.6 | 629.7 | 612.0 | +3.46% | +0.55% |
| RTX 3060, rtx-split19 | MPA-0 | 128 | 1014.5 | 1015.4 | 1019.4 | +0.10% | +0.49% |
| RTX 3060, rtx-split19 | OMAT-0 | 64 | 581.9 | 629.2 | 615.5 | +8.13% | +5.78% |
| RTX 3060, rtx-split19 | OMAT-0 | 128 | 979.3 | 1005.5 | 1008.1 | +2.67% | +2.94% |
| A100, 65150089 | MPA-0 | 64 | 279.0 | 306.0 | 289.7 | +9.66% | +3.84% |
| A100, 65150089 | MPA-0 | 128 | 373.0 | 386.6 | 386.8 | +3.66% | +3.70% |
| A100, 65150089 | OMAT-0 | 64 | 289.3 | 304.4 | 289.8 | +5.23% | +0.19% |
| A100, 65150089 | OMAT-0 | 128 | 380.2 | 375.4 | 377.2 | -1.27% | -0.79% |
| B200, 1024004 | MPA-0 | 64 | 154.3 | 167.0 | 157.9 | +8.22% | +2.32% |
| B200, 1024004 | MPA-0 | 128 | 186.4 | 197.0 | 185.6 | +5.67% | -0.47% |
| B200, 1024004 | OMAT-0 | 64 | 154.7 | 166.5 | 158.0 | +7.62% | +2.09% |
| B200, 1024004 | OMAT-0 | 128 | 186.6 | 196.9 | 185.0 | +5.48% | -0.88% |

## Interpretation

On B200 the median profiled MPA-0 forward convolution at 64 atoms
rose from 40 to 52 µs. The receiver stayed at 23 µs. The separate
receiver change raised that pass to 25 µs on the same workload.
The split saves repeated work but leaves fewer warps to cover latency.
Treat the latency explanation as a hypothesis. No hardware counters
were collected. The wall measurements include the complete native
call, updating positions and collecting energy, forces and stress.

## Reproduction

Use the [small-graph gate](cuda-early.md#reproduction) with 1,536 warm-up
calls and 31 samples of 64 for each MgO size, model and implementation.
The same [profile baseline](cuda-native-reprofile.md) at
`babc792609b31b3aa9eec86b7ccd05aa390ea210` was used on each GPU.
In the isolated handoff file `split19.cu` (SHA-256
`3dd0e2e819188869aec745d1e20b6ac5dcea69607301c2e6d2de2248f79f0081`)
replace only the fp32 convolution unit and relink against the same
binding. On dense binary 64–128 atom graphs the forward arm halves
four warps to two for eligible unpaired, non-scalar atomic kernels.
The receiver arm halves eight walks to four on joint receivers
with stage size 32 and 128 threads. Run each alone against the
original binary. Compare separate build records with
`python -m bench.suite compare` per export at the 3% gate.

[DenseSchedule.lean](../../proofs/DenseSchedule.lean) checks the
eight-to-four edge partition and exact interleaving of sums.
The schedule can change floating-point reduction order. Check
CPU exact radial parity and fresh CUDA results separately.
The largest trial differences against CPU exact were 1.59e-7 eV/atom,
2.00e-6 eV/Å and 1.70e-8 eV/Å³.
Event cycles and `TM_PROFILE=1` per-op medians are diagnostics.
RSS is process peak before validation. Device snapshots and Torch
peaks do not measure total peak device allocations.
