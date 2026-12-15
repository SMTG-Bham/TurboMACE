# Native single-call time against Symmetrix 0.3.1, 15 December 2026

Each value is the percentage change in median wall time, `100 × (TurboMACE / Symmetrix − 1)`. A negative value means TurboMACE took less time. The [CSV](cuda-single-call-2026-12-15.csv) contains both times in µs, throughput, memory, output differences and job identifiers.

These are the most recent measurements for each precision. They combine separate runs on shared nodes. Each comparison used both engines on the same GPU. The [earlier full matrix](cuda-integrated-2026-12-15.md) supplies fp32 and fp64 from BlueBEAR 64910723 and Baskerville 1011792. The [latest mixed checks](a100-mixed-linear-2026-12-15.md) supply mixed results from BlueBEAR 64911636 and Baskerville 1011870. The new dispatch applies only to SM80 mixed. The comparison uses changing coordinates, excluding any speedup from repeated perfect environments. Sub-percent gaps can change sign with noise. The mixed rerun covered 20 of the 60 native cases.

## A100

TurboMACE had a lower median in 30 of 30 cases. The median change across cases was -4.21%.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | -10.11% | -4.12% | -6.10% | -4.94% | -5.81% |
| MP-0 | fp64 | -17.49% | -6.66% | -5.88% | -6.56% | -6.77% |
| MP-0 | mixed | -7.25% | -3.21% | -4.82% | -3.90% | -3.88% |
| MPA-0 | fp32 | -8.34% | -0.48% | -4.30% | -1.98% | -3.20% |
| MPA-0 | fp64 | -9.72% | -2.77% | -1.38% | -2.24% | -4.41% |
| MPA-0 | mixed | -1.24% | -0.70% | -0.73% | -1.14% | -1.36% |

## B200

TurboMACE had a lower median in 30 of 30 cases. The median change across cases was -12.57%.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | -19.94% | -16.20% | -14.83% | -9.67% | -12.65% |
| MP-0 | fp64 | -24.20% | -15.64% | -9.62% | -10.33% | -11.12% |
| MP-0 | mixed | -16.30% | -18.92% | -10.42% | -12.81% | -12.48% |
| MPA-0 | fp32 | -14.88% | -12.81% | -12.27% | -7.20% | -10.79% |
| MPA-0 | fp64 | -18.66% | -12.82% | -7.35% | -7.14% | -8.14% |
| MPA-0 | mixed | -12.93% | -16.91% | -7.99% | -10.31% | -10.23% |

## Additional time for MPA-0 relative to MP-0

An absolute win on MPA-0 can coexist with a larger model-to-model cost. Numbers below subtract MP-0 from MPA-0 within each engine, in µs per native call. The difference includes density and repulsion, matrix operations, spline reads, all other model changes and measurement noise. It cannot isolate one kernel.

| GPU | System | Precision | TurboMACE µs | Symmetrix µs |
|---|---|---|---:|---:|
| A100 | Si 4,096 | fp32 | +173.3 | +117.5 |
| A100 | Si 4,096 | fp64 | +409.2 | +131.5 |
| A100 | Si 4,096 | mixed | +177.6 | +66.3 |
| A100 | Si 32,768 | fp32 | +1,595.0 | +870.3 |
| A100 | Si 32,768 | fp64 | +2,989.1 | +955.3 |
| A100 | Si 32,768 | mixed | +1,321.3 | +766.7 |
| A100 | BaTiO₃ 20,480 | fp32 | +1,091.4 | +523.6 |
| A100 | BaTiO₃ 20,480 | fp64 | +1,902.7 | +933.5 |
| A100 | BaTiO₃ 20,480 | mixed | +1,099.0 | +645.6 |
| B200 | Si 4,096 | fp32 | +37.4 | +0.7 |
| B200 | Si 4,096 | fp64 | +55.7 | +2.1 |
| B200 | Si 4,096 | mixed | +33.8 | +4.3 |
| B200 | Si 32,768 | fp32 | +235.2 | -10.7 |
| B200 | Si 32,768 | fp64 | +977.7 | +448.3 |
| B200 | Si 32,768 | mixed | +216.5 | -3.4 |
| B200 | BaTiO₃ 20,480 | fp32 | +195.3 | +23.2 |
| B200 | BaTiO₃ 20,480 | fp64 | +797.0 | +329.0 |
| B200 | BaTiO₃ 20,480 | mixed | +179.7 | -7.3 |

## A100 ASE calculator on BaTiO₃ 20,480

These runs include each calculator’s neighbour handling.

| Model | Precision | TurboMACE µs | Symmetrix µs | Change |
|---|---|---:|---:|---:|
| MP-0 | fp32 | 21,356.94 | 22,611.35 | -5.55% |
| MP-0 | fp64 | 40,221.47 | 42,984.57 | -6.43% |
| MP-0 | mixed | 17,696.61 | 18,507.10 | -4.38% |
| MPA-0 | fp32 | 22,408.05 | 23,169.22 | -3.29% |
| MPA-0 | fp64 | 42,046.61 | 43,876.42 | -4.17% |
| MPA-0 | mixed | 18,766.18 | 19,014.10 | -1.30% |
