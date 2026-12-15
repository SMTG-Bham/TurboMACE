# Decision on guarded spline packing (#779)

**Retire these variants.** Keep ordinary fp32 storage and leave the current mixed dispatch unchanged. On 15 December 2026, one NVIDIA B200 per job on Baskerville, branch snapshot `9c9a3748`, no exclusive-node timing guarantee. No experimental switch ships in the engine.

- A perfect 12-byte replacement for 16-byte coefficients could remove a quarter of their traffic. Even with optimistic scaling this represents only 3.8–5.0% of device time for forward convolution in the measured cases. The existing backward readers require a second copy. In the MPA-0 oxide case this adds 138.86 MiB.
- Requiring entire groups to pass the derivative guard increases total storage once descriptors are counted. Per-column exceptions recover at most 6.12% of logical bytes, but the isolated decoder takes 35–38% longer. Even replacing the full oxide allocation with the masked payload would save only about 8 MiB against a 2,183 MiB measured peak. A workload within those last few MiB of a tiling or fallback threshold could benefit. We did not demonstrate such a transition.
- [Full-call and accuracy results](paired.md) give the storage-only comparison. With fixed forward settings, fp32 forward packing added 0.54% on MPA-0 Si4096, 0.98% on BaTiO₃ and 0.21% on OMAT alloy. The 0.37% shorter OMAT contact time coincided with lower MD throughput. Including receiver packing consistently lost time. The exception-mask decoder was tested separately and never inserted into the engine.
- Earlier [mixed results](measurements.md) also varied scheduling. Here mixed forward packing cost 1.16% on MPA-0 oxide with scheduling pinned. Across precisions the full fp32 to packed mixed time fell from 8,912 to 7,969 µs. The [combined A100 results](../../../bench/baselines/a100-combined-2026-12-15.csv) on 20,480 atoms show 21,777 to 18,572 µs on MPA-0 and 20,711 to 17,501 µs on MP-0. These shared-node observations clear the 10% timing target of #750 for the combined configuration. They cannot attribute the gain to storage.

## Bounds within each interval

The diagnostic patch exports original and midpoint coefficients, physical inverse interval widths and grid starts. Jobs 1011717 and 1011727 cover all intervals. We independently budget additional storage error at max(|δp|, 0.1 Å × |δp′|) ≤ 1e−7. Existing spline approximation error is separate. The sampled fp32 table warnings remain, including 1.26e−7 on oxide and 1.44e−7 on alloy.

For normalised distance t in [0, 1], preserving A and B leaves a cubic error c t² + d t³. Test endpoints and the interior stationary point −2c/(3d) for value and −c/(3d) for derivative when defined and in range. For the actual midpoint layout use s = t − 1/2 and include changes to all four coefficients. Bound the cubic on each half interval [l, r] by its four Bernstein controls p(l), p(l) + p′(l)/6, p(r) − p′(r)/6, p(r). The derivative needs only endpoints and the vertex −c/(3d). Multiply the normalised slope by inverse interval width once.

The float64 calculation adds a margin of 64 machine epsilons times the sum of coefficient magnitudes. This is an engineering screen for coefficient quantisation. It does not certify floating-point evaluation or model-level force errors. Adjacent intervals may introduce a jump even when they individually pass. The jump columns compare the extra left and right endpoint errors at each internal knot, respecting different interval widths and skipping changes of element grid. The first table considers unconditional midpoint packing.

| Table | Pairs | Passing midpoint rows | Max value bound | Max slope bound | Added value jump | Added slope jump |
|---|---:|---:|---:|---:|---:|---:|
| MP-0 Si | 1 | 1 / 7,408 | 0.0008634 | 0.07878 | 0.0009893 | 0.1357 |
| MP-0 oxide | 1 | 1 / 7,408 | 0.0008634 | 0.07878 | 0.0009893 | 0.1357 |
| MPA-0 Si | 1 | 2 / 2,248 | 1.469e-05 | 0.001256 | 2.223e-05 | 0.001426 |
| MPA-0 oxide | 6 | 0 / 6,731 | 6.151e-05 | 0.005285 | 8.664e-05 | 0.006853 |
| OMAT alloy | 6 | 0 / 9,436 | 0.0001264 | 0.01074 | 0.0001528 | 0.01431 |

Here the pair count gives distinct stored grids, including grids shared by multiple element pairs. The left-endpoint design uses a power-of-two scale per group of 32 columns and permits a full-precision fallback. The jumps below apply after this group guard. Underflow counts refer to all trial C,D pairs before fallback.

| Table | Passing groups | Rows with both group types | Zeroed | Subnormal | Added value jump | Added slope jump |
|---|---:|---:|---:|---:|---:|---:|
| MP-0 Si | 127 / 414,848 | 4 | 0 | 35 | 1.24e-08 | 9.884e-07 |
| MP-0 oxide | 127 / 414,848 | 4 | 0 | 35 | 1.24e-08 | 9.884e-07 |
| MPA-0 Si | 1,820 / 125,888 | 342 | 0 | 27 | 1.522e-08 | 9.992e-07 |
| MPA-0 oxide | 1,686 / 376,936 | 403 | 0 | 61 | 2.151e-08 | 9.998e-07 |
| OMAT alloy | 2,597 / 528,416 | 702 | 0 | 42 | 1.78e-08 | 1e-06 |

For a descriptor per group, the table below shows the change in logical bytes. Each complete group costs four bytes for the offset and format, with four more bytes for the scale if all its columns pass. Tail columns stay in fp32. This excludes padding and decoding.

| Table | 32 columns | 16 columns | 8 columns | 4 columns | 1 column |
|---|---:|---:|---:|---:|---:|
| MP-0 Si | +0.774% | +1.554% | +3.115% | +6.233% | +25.000% |
| MP-0 oxide | +0.774% | +1.554% | +3.115% | +6.233% | +25.000% |
| MPA-0 Si | +0.431% | +0.894% | +2.007% | +4.516% | +25.000% |
| MPA-0 oxide | +0.672% | +1.320% | +2.631% | +5.312% | +25.000% |
| OMAT alloy | +0.661% | +1.287% | +2.587% | +5.380% | +25.000% |

## Per-column exceptions

Job 1011745 tested a second layout with a 32-bit exception mask, base index and power-of-two scale per 32 columns. Every group pays 12 bytes. Each passing column saves four bytes. The float2 stream holds A and B. The second stream holds one or two words per column for C and D. Each lane counts compressed predecessors with popcount. A warp with both formats must service both decode paths. GPU decoding matched the chosen C and D values exactly for every complete group. The last two columns on 1,794-column tables stay full and count towards capacity only.

The CUDA microbenchmark reads all 1,792 complete columns of 32,768 synthetic edges. Each edge hashes its index into the available intervals and shares a fractional position across all column groups. Each lane computes the polynomial and its derivative with respect to normalised distance, writing two floats. The reported time averages two medians of 40 CUDA event intervals after 30 warm-ups per arm, full, guarded, guarded, full. CPU preparation is a single NumPy run including reading input arrays and building verification data. The microbenchmark excludes graph and force work.

| Table | Guarded MiB | Storage Δ | Warps with both formats | CPU pack ms | Full µs | Masked µs | Time Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MP-0 Si | 202.83 | +0.13% | 85.33% | 1,492 | 253.95 | 346.14 | +36.30% |
| MP-0 oxide | 202.83 | +0.13% | 85.33% | 1,492 | 253.96 | 346.13 | +36.29% |
| MPA-0 Si | 57.77 | -6.12% | 97.92% | 499 | 202.75 | 280.60 | +38.40% |
| MPA-0 oxide | 176.68 | -4.11% | 96.67% | 1,453 | 253.98 | 344.08 | +35.48% |
| OMAT alloy | 249.26 | -3.50% | 96.05% | 2,038 | 253.96 | 346.07 | +36.27% |

## Profile and capacity

Job 1011737 used separate CUDA profiles in fp32, with 30 warm-ups and 32 changing calls. The device timings below use the median of each operation. The last two columns are optimistic fractions of total device time saved if the entire forward convolution or both convolutions, respectively, scaled with coefficient traffic alone and each cost 25% less. This ignores the basis pass, other memory traffic, cache hits, the scale and exceptions. These are conditional ceilings for that simple bandwidth model.

| Table | Full forward µs | Packed forward µs | Full backward µs | Packed backward µs | Full total µs | Forward ceiling | Both ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|
| mpa0 si8 | 335.0 | 349.0 | 488.0 | 596.0 | 1,828.0 | 4.6% | 11.3% |
| mpa0 oxide | 2,362.0 | 2,452.0 | 3,429.0 | 4,342.0 | 11,764.0 | 5.0% | 12.3% |
| omat alloy | 134.0 | 139.5 | 199.0 | 238.0 | 888.0 | 3.8% | 9.4% |

The forward comparison uses mode 2 and the backward comparison uses mode 1. Both retain the ordinary fp32 table. Device table preparation below is measured with mode 2. Column maximum, search and fill cover the first table preparation, which may include library startup. Compact copy times include allocation, conversion and final stream synchronisation. Buffer sizes count actual native allocations including pitch and alignment.

| Table | Column max ms | Search ms | Fill ms | Compact copy ms | Original MiB | Extra MiB | Both MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| mpa0 si8 | 47.0 | 2.2 | 1.2 | 0.111 | 61.74 | 46.38 | 108.12 |
| mpa0 oxide | 1.4 | 12.4 | 2.5 | 0.142 | 184.87 | 138.86 | 323.73 |
| omat alloy | 50.1 | 16.3 | 3.5 | 0.346 | 259.17 | 194.66 | 453.83 |

## Separate mixed precision warning

Before the [mixed density guard](../../../bench/baselines/mixed-crossover-2026-12-15.md), jobs 1011761 and 1011773 used uninstrumented engines, automatic dispatch and the same Si512 inputs. All numbers are absolute errors against each build's fp64 exact radial result. The final two columns give relative Euclidean norms. Units follow [the paired tables](paired.md). The main comparison uses 40a7e123. Full disables compact storage alone. SIMT sets only `TM_LIN_TC=0`, affecting both mixed linear and basis products.

| Model and setting | Compressed | 1.30 Å pair | E/atom | Site | Force | Stress | Rel force | Rel stress |
|---|---|---|---:|---:|---:|---:|---:|---:|
| mpa0 main | no | no | 4.84e-08 | 7.84e-07 | 6.09e-07 | 1.14e-08 | 6.38e-07 | 9.3e-07 |
| mpa0 main | no | yes | 3.95e-08 | 7.84e-07 | 7.6e-06 | 1.2e-08 | 1.39e-07 | 6.92e-07 |
| mpa0 main | yes | no | 9.74e-07 | 7.35e-06 | 8.92e-06 | 7.57e-07 | 1.3e-06 | 3.1e-07 |
| mpa0 main | yes | yes | 9.53e-07 | 7.35e-06 | 1.18e-05 | 7.5e-07 | 7.82e-07 | 3.08e-07 |
| mpa0 combined | no | no | 1.1e-08 | 7.07e-07 | 4.23e-07 | 1.53e-08 | 4.87e-07 | 1.24e-06 |
| mpa0 combined | no | yes | 3.13e-10 | 4.81e-06 | 2.71e-05 | 1.7e-08 | 4.68e-07 | 1e-06 |
| mpa0 combined | yes | no | 1.87e-06 | 5.31e-06 | 6.9e-06 | 1.39e-06 | 1.08e-06 | 5.7e-07 |
| mpa0 combined | yes | yes | 1.9e-06 | 4.76e-06 | 2.17e-05 | 1.41e-06 | 7.57e-07 | 5.8e-07 |
| mpa0 full | yes | no | 1.88e-06 | 5.86e-06 | 6.75e-06 | 1.4e-06 | 1.07e-06 | 5.72e-07 |
| mpa0 full | yes | yes | 1.9e-06 | 5.03e-06 | 2.53e-05 | 1.38e-06 | 8.03e-07 | 5.67e-07 |
| mpa0 SIMT | yes | no | 1.08e-07 | 5.96e-06 | 8.35e-06 | 7.95e-08 | 1.39e-06 | 3.11e-08 |
| mpa0 SIMT | yes | yes | 5.33e-08 | 5.84e-06 | 1.13e-05 | 1.06e-07 | 8.19e-07 | 4.27e-08 |
| omat main | no | no | 1.1e-07 | 1.56e-06 | 1.04e-06 | 6.73e-10 | 8.83e-07 | 4.53e-07 |
| omat main | no | yes | 1.22e-07 | 1.69e-06 | 1.15e-05 | 1.4e-09 | 2.39e-07 | 3.19e-07 |
| omat main | yes | no | 8.9e-08 | 4.13e-06 | 3.8e-06 | 2.06e-07 | 7.04e-07 | 1.09e-07 |
| omat main | yes | yes | 1.1e-07 | 4.77e-06 | 1.28e-05 | 1.84e-07 | 4.53e-07 | 9.68e-08 |
| omat combined | no | no | 6.11e-08 | 8.59e-07 | 8e-07 | 9.18e-09 | 7.03e-07 | 6.49e-06 |
| omat combined | no | yes | 5.61e-08 | 3.01e-06 | 1.55e-05 | 9.42e-09 | 2.99e-07 | 1.62e-06 |
| omat combined | yes | no | 1.3e-06 | 3.44e-06 | 3.94e-06 | 6.53e-07 | 6.54e-07 | 3.46e-07 |
| omat combined | yes | yes | 1.29e-06 | 3.11e-06 | 4.75e-06 | 6.5e-07 | 3.46e-07 | 3.44e-07 |
| omat full | yes | no | 1.32e-06 | 3.46e-06 | 3.62e-06 | 6.57e-07 | 6.33e-07 | 3.48e-07 |
| omat full | yes | yes | 1.32e-06 | 3.14e-06 | 4.33e-06 | 6.53e-07 | 3.52e-07 | 3.46e-07 |
| omat SIMT | yes | no | 3.74e-08 | 4.38e-06 | 3.71e-06 | 1.16e-07 | 7.11e-07 | 6.13e-08 |
| omat SIMT | yes | yes | 3.08e-08 | 5.79e-06 | 1.23e-05 | 7.95e-08 | 4.41e-07 | 4.12e-08 |

Compression alone suffices for the combined mixed energy discrepancy to exceed 1e−6 eV/atom. The 1.30 Å contact in a compressed cell yields 1.90e−6 for MPA-0 and 1.29e−6 for OMAT. Removing compact storage barely changes that result. Disabling linear and basis Tensor Cores reduces the discrepancies to 5.33e−8 and 3.08e−8. This calls for separate qualification of mixed linear arithmetic on compressed systems. The combined branch cannot claim universal sub-microelectronvolt accuracy per atom.

## Reproduction

Use a disposable checkout at the tested snapshot with this experiment directory overlaid. From the checkout root apply `git apply scripts/experiments/spline_779/inspect.patch` before rebuilding the CUDA extension for SM100. With that build active and the usual CUDA benchmark dependencies installed, run the following with paths to exported model files and a fresh output directory.

```bash
bash scripts/experiments/spline_779/reproduce.sh mp0.tmace mpa0.tmace omat.tmace results
```

The helper pins `TM_FWD_CPT=2 TM_FWD_STAGE=0`, sets the Torch allocator and explicitly enables diagnostic fp32 access to the existing mixed copy. It consolidates the individual jobs. The 11 bound tests passed with warnings treated as errors in job 1011751. The optional patch adds synchronisation and host dumps when requested. Never apply it to a release build. Keep the output directory separate from previous runs.

For the final cross-check use an unmodified engine in a fresh shell and run `PYTHONPATH=. python scripts/experiments/spline_779/contact.py mpa0.tmace` and the equivalent OMAT command. Repeat separately with `TM_MX_H16=0` and `TM_LIN_TC=0`. The rattled cells contain no exact repeated environments.
