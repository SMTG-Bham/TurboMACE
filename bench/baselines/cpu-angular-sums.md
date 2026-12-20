# CPU angular gradient reductions

18 December 2026. The AVX-512DQ fp32 convolution receiver and one-pass
backward kernels add the halves of a 16-lane vector with explicit
intrinsics. GCC emitted many scalar additions and shuffles for the
original lane loop. Lane order stays 8, 4, 2, 1. Other widths and fp64
keep the same source.

Baskerville job 1022154 on exclusive ncr-cpu06, cores 0–7, OpenMP
close binding and core places, GCC 14.4.1, Release x86-64-v4, OpenBLAS,
Python 3.12. The source snapshots were staged outside Git. CPU control
sources correspond to `c60dfe137c6faa6c1b26eb1be90665d4f2cde052`.
The candidate changed only `cpp/src/cpu/conv_host.hpp`, from Git blob
`496bb17145bac693e05a022816ee742e15a57b71` to
`7b362265f6e905cce1d8c61ee236489b296d736e`. Extension SHA-256 values

- Control `8ed134d14502b811a78f54456a80c46de8a109737d41589510950d3e4ba8eec4`
- Candidate `e3acb3d0d341af505f103b41cad09aba5350837be2d7180916a7f1d5ecfc182d`

## Results

End-to-end energy, forces and stress including neighbour search. Both
[Si](../configs/single_element_cpu.json) and [SrTiO₃](../configs/cpu_conv_backward.json)
use five warm-ups and 11 samples of three calls on one thread or five
on eight threads. The last number of each case is the thread count.
Si sizes are 216 and 1,000 atoms. SrTiO₃ sizes are 135 and 625 atoms.
Peak process RSS includes setup and excludes the validation oracle.

| Cell | Case | Median ms | Time change | Atom-steps/s | Peak MiB |
|---|---|---:|---:|---:|---:|
| Si | fp64-exact-1 | 150.288 → 149.738 | -0.37% | 1437 → 1443 | 557.3 → 557.4 |
| Si | fp64-spline-1 | 78.335 → 78.356 | +0.03% | 2757 → 2757 | 668.2 → 667.9 |
| Si | fp32-exact-1 | 81.253 → 80.811 | -0.54% | 2658 → 2673 | 532.7 → 532.8 |
| Si | fp32-spline-1 | 50.791 → 50.593 | -0.39% | 4253 → 4269 | 692.7 → 693.4 |
| Si | fp64-spline-8 | 46.763 → 46.881 | +0.25% | 21384 → 21331 | 811.7 → 812.6 |
| Si | fp32-spline-8 | 31.304 → 30.840 | -1.48% | 31945 → 32425 | 770.7 → 770.9 |
| SrTiO₃ | fp64-exact-1 | 166.537 → 167.049 | +0.31% | 811 → 808 | 681.3 → 681.1 |
| SrTiO₃ | fp64-spline-1 | 74.903 → 74.799 | -0.14% | 1802 → 1805 | 1075.5 → 1075.4 |
| SrTiO₃ | fp32-exact-1 | 95.098 → 94.085 | -1.07% | 1420 → 1435 | 653.4 → 653.6 |
| SrTiO₃ | fp32-spline-1 | 53.056 → 52.011 | -1.97% | 2544 → 2596 | 1184.7 → 1184.9 |
| SrTiO₃ | fp64-spline-8 | 44.895 → 45.044 | +0.33% | 13921 → 13875 | 1250.1 → 1253.4 |
| SrTiO₃ | fp32-spline-8 | 32.735 → 32.235 | -1.53% | 19093 → 19389 | 1307.0 → 1302.1 |

All 12 comparisons passed the controlled 3% gate. The six affected fp32
cases improved by 0.39–1.97%. The fp64 controls varied by up to 0.37%.
A separate 12-call profile of 216 Si atoms after warm-up put fp32
second-convolution backward at 28.092 → 27.933 ms. Energies, forces and
stress matched exactly in both precisions on that cell. Job 1022156
passed eight tests including the native 25-shape sweep on base, v3
and v4 and a bitwise comparison of 1,024 sums against the original tree.
The 64, 68, 80, 96 and 128-channel checks against mace-torch passed.
The existing fp32 sampled spline warnings remain.

## Reproduction

Use the [single-element](single-element-cpu.md) Si and ordinary compact
r2SCAN programs respectively. Their SHA-256 values are
`ee8f6cf5735326efc28f86cd8d081c72ee22573d735cacca31db0fae55f2ca67`
and `32ccc23e8156118b5198f9fc5182fefd321e34a80bb3470f3bef6f8522ef5c22`.
Record each native build using `build_tools/record_build.py`. Set
`tag` to `before` or `after` and run each build on the same idle node.

```sh
export OMP_PROC_BIND=close OMP_PLACES=cores
taskset -c 0-7 python -m bench.suite run --config bench/configs/single_element_cpu.json --model si14.tmace --require-all --output "$tag-si.json"
taskset -c 0-7 python -m bench.suite run --config bench/configs/cpu_conv_backward.json --model r2compact.tmace --require-all --output "$tag-mixed.json"
python -m bench.suite compare before-si.json after-si.json --require-controlled
python -m bench.suite compare before-mixed.json after-mixed.json --require-controlled
```
