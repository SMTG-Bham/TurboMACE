# Wider CPU convolution backward on AVX-512

18 December 2026. Baskerville job 1021982, exclusive ncr-cpu05, Xeon Platinum
8568Y+, GCC 14.4.1, OpenBLAS, Python 3.12.16. Release CPU build with
`-march=x86-64-v4` on the single `_core` module, ISA variants off. Both
runs used the same CMake cache, compiler and libraries. The loader labels
the single module `base`. The standard multi-ISA build was tested separately.

The control was `37ec70192d5f97af315a13550fcff29132b540b9`. The candidate
was that revision with only `cpp/src/cpu/conv_host.hpp` replaced by Git blob
`496bb17145bac693e05a022816ee742e15a57b71`. These source snapshots were
built outside Git. SHA-256 of the two extensions, control first, was
`d6d1d8e809529514f691799a9f1678ee563590ac86034035036162292dd00fb8` and
`8ed134d14502b811a78f54456a80c46de8a109737d41589510950d3e4ba8eec4`.
The same 128-channel r2SCAN program was used throughout, SHA-256
`32ccc23e8156118b5198f9fc5182fefd321e34a80bb3470f3bef6f8522ef5c22`.

## Warm end-to-end calls

Rattled SrTiO₃ cells, energy, forces and stress including neighbour search.
Each pair shows control → candidate. Time is median milliseconds per call,
throughput is atom-steps/s and memory is peak process RSS in MiB before
the oracle, including imports and setup.

| Atoms | Threads | Features | Radial | Time (ms) | Time saved | Atom-steps/s | Peak MiB |
|---:|---:|---|---|---:|---:|---:|---:|
| 135 | 1 | fp64 | exact | 172.89 → 167.13 | 3.33% | 781 → 808 | 681.7 → 681.7 |
| 135 | 1 | fp64 | spline | 78.92 → 74.71 | 5.32% | 1,711 → 1,807 | 1,075.4 → 1,075.6 |
| 135 | 1 | fp32 | exact | 96.77 → 94.70 | 2.13% | 1,395 → 1,425 | 653.1 → 653.6 |
| 135 | 1 | fp32 | spline | 54.91 → 52.82 | 3.82% | 2,458 → 2,556 | 1,184.8 → 1,185.0 |
| 625 | 8 | fp64 | spline | 47.57 → 45.65 | 4.04% | 13,138 → 13,691 | 1,249.3 → 1,252.9 |
| 625 | 8 | fp32 | spline | 33.60 → 32.73 | 2.58% | 18,604 → 19,096 | 1,306.0 → 1,303.8 |

The three post-timing profile calls put the two convolution backward passes
together at 48.99 → 45.01 ms on the one-thread fp64 spline case. All six
cases passed accuracy checks against CPU fp64 exact radials and the controlled
3% gate. The exact fp64 comparison uses the same engine as its reference.
Separate wide synthetic models were checked against mace-torch.

## Reproduction

Use [the six cases](../configs/cpu_conv_backward.json), a single
exclusive allocation, eight pinned cores, `OMP_PROC_BIND=close` and
`OMP_PLACES=cores`. Record each build with `build_tools/record_build.py`.
Run the suite once per build, control first. For a same-build diagnostic
set `TM_CONV_BWD_ZMM=0` in the control process only.

```bash
python -m bench.suite run --config bench/configs/cpu_conv_backward.json --model r2compact.tmace --require-all --output baseline.json
python -m bench.suite run --config bench/configs/cpu_conv_backward.json --model r2compact.tmace --require-all --output candidate.json
python -m bench.suite compare baseline.json candidate.json --require-controlled
```
