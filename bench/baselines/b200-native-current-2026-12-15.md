# B200 native single-call time on the combined branch

Baskerville job 1012154 ran the build from `1f705f1f` on 15 December
2026 with CUDA 13.3. One B200 on a shared node (controlled=false) ran
MP-0 medium, MPA-0 medium, MPA-0 medium and MP-0 medium, in that order.
Every process used the default TurboMACE settings and compared its model
with Symmetrix 0.3.1 through the public MACEFoundation evaluator. The
[process measurements](b200-native-current-2026-12-15.csv) include wall
times, atom-steps/s, peak process RSS, device memory snapshots with both
engines loaded and maximum differences across three preflight frames.

Use the [moving-input protocol](b200-grid-2026-12-15.md#native-moving-inputs)
with a 0.45 s initial warm-up per engine. Each round used 30 further warm
calls and 100 timed calls for 64 and 512 atoms or 40 for larger systems.
Each call returns energy, force and virial to the host. The input coordinates
changed every call. Both models used their original exports, without the
experimental split. The separate first-call experiments do not enter this table.

Each cell gives the percentage of Symmetrix time saved by TurboMACE.
Positive values favour TurboMACE. Take the median of the three round
medians in each process and average each engine's two process results
before calculating the saving. TurboMACE took less time in both orders
in every case.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 21.09% | 16.06% | 15.18% | 9.83% | 12.82% |
| MP-0 | mixed | 18.97% | 19.02% | 10.76% | 13.00% | 12.39% |
| MP-0 | fp64 | 26.00% | 16.00% | 9.78% | 10.03% | 10.46% |
| MPA-0 | fp32 | 16.27% | 13.18% | 12.65% | 7.81% | 11.08% |
| MPA-0 | mixed | 14.76% | 16.78% | 8.86% | 10.21% | 10.52% |
| MPA-0 | fp64 | 18.39% | 13.20% | 7.42% | 7.12% | 8.18% |

TurboMACE used less time in 30/30 cases. Median saving across cases was 12.73%.

## Added time when switching from MP-0 to MPA-0

| System | Precision | TurboMACE µs | Symmetrix µs | Difference µs |
|---|---|---:|---:|---:|
| Si 32,768 | fp32 | +188.6 | -12.7 | +201.2 |
| Si 32,768 | mixed | +245.4 | +0.3 | +245.1 |
| Si 32,768 | fp64 | +705.1 | +212.1 | +493.1 |
| BaTiO₃ 20,480 | fp32 | +172.2 | +11.5 | +160.6 |
| BaTiO₃ 20,480 | mixed | +146.8 | -8.6 | +155.4 |
| BaTiO₃ 20,480 | fp64 | +574.9 | +218.7 | +356.3 |

The final column compares the two model increments within this job.
The smallest Symmetrix increments are close to timer and run variation.
These differences still leave room to improve MPA-0 performance in
TurboMACE, particularly in fp64. This run does not remeasure
[the A100 gap](cuda-single-call-2026-12-15.md).
