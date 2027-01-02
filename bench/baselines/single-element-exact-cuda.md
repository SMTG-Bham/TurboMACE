# Factoring the first convolution for single-element CUDA exact inference

18 December 2026. Both GPUs used the same silicon-only r2SCAN export
(SHA-256 `ee8f6cf5735326efc28f86cd8d081c72ee22573d735cacca31db0fae55f2ca67`).
A constant sender lets all four angular paths share 64 radial activations.
Moving the final projection past the neighbour sum avoids materialising
448 output columns and their derivatives per directed edge. The second
convolution retains its original width. The Python loader does this
without inspecting the GPU architecture.

## Revisions

The control loader was at `d00c32df7289b317ffaf459b494aafbbff3af94d`.
Both builds used the exact CUDA benchmark support in
`7159ea1121af6b589de5ffe63d134a61287d343b`. The candidate changed only
these two Python files at run time, identified by Git blob.

- `python/turbomace/model.py` at `a9026106635f76d816e4e09b291ecd002d8ef22a`
- `python/turbomace/export/_single_element.py` at `c5077ce0c808e910735e16627f537a9e0f7e9d03`

Each pair reused one extension. The RTX 3060 used the
[SM86 candidate build](sm86-short-shell.md) with CUDA 12.3 and SHA-256
`c8c7a282c84af1162787eeebedce26397cbc493b6ff78c9c38061235e129c77c`.
The B200 used the [SM100 candidate build](b200-pair-crossover.md)
with CUDA 13.3 and SHA-256
`8296b36d630536646a21824b32d999f96a81a345cfa3d0635b98f300cde68f6b`.
The shared WSL2 desktop and Baskerville compute hosts do not provide
controlled CPU timings.

## Cached graph calls

The [matrix](../configs/single_element_exact_cuda.json) uses cubic diamond
Si with lattice parameter 5.43 Å, 0.05 Å rattle, seed 13 and no skin.
Each worker timed energy, forces and virial including output allocation
on resident inputs. Timings exclude graph construction and transfers.
These are medians of nine synchronised blocks of 35 calls after 100
warm-ups. RSS is peak host process memory before the accuracy oracle.
Device memory is the device-wide snapshot after timing. PyTorch allocation
peaks matched and exclude native engine allocations. The control ran first.

### GeForce RTX 3060

| Precision-atoms | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|
| fp32-64 | 1.19091 → 1.06868 | -10.26% | 53,741 → 59,887 | 4358.7 → 4362.9 | 1898.5 → 1884.5 |
| fp32-216 | 3.46123 → 3.05582 | -11.71% | 62,406 → 70,685 | 4297.3 → 4295.4 | 2006.5 → 1994.5 |
| fp32-512 | 7.70310 → 6.75031 | -12.37% | 66,467 → 75,848 | 4296.5 → 4299.3 | 2226.5 → 2146.5 |
| fp64-64 | 14.59450 → 11.88723 | -18.55% | 4,385 → 5,384 | 4345.9 → 4310.6 | 1944.5 → 1918.5 |
| fp64-216 | 44.46237 → 36.46334 | -17.99% | 4,858 → 5,924 | 4252.9 → 4252.0 | 2154.5 → 2086.5 |
| fp64-512 | 104.67235 → 84.70250 | -19.08% | 4,891 → 6,045 | 4246.6 → 4247.6 | 2594.5 → 2432.5 |

### Baskerville B200, job 1022246

| Precision-atoms | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|
| fp32-64 | 0.24061 → 0.21278 | -11.57% | 265,990 → 300,787 | 1031.9 → 1037.4 | 763.7 → 749.7 |
| fp32-216 | 0.51344 → 0.42674 | -16.88% | 420,694 → 506,158 | 1035.2 → 1037.1 | 871.7 → 859.7 |
| fp32-512 | 0.91969 → 0.76219 | -17.13% | 556,708 → 671,745 | 1034.5 → 1039.6 | 1091.7 → 1011.7 |
| fp64-64 | 0.33084 → 0.28758 | -13.07% | 193,448 → 222,545 | 907.6 → 910.0 | 823.7 → 797.7 |
| fp64-216 | 0.71485 → 0.60839 | -14.89% | 302,163 → 355,036 | 908.1 → 913.0 | 1033.7 → 965.7 |
| fp64-512 | 1.39236 → 1.17734 | -15.44% | 367,721 → 434,877 | 911.2 → 913.6 | 1473.7 → 1311.7 |

Separate `TM_PROFILE=1` runs at 216 atoms in fp32 measured the median
of 40 calls after discarding the first. Forward radial time on the RTX
3060 fell from 2.162 to 1.979 ms and backward convolution from 0.572 to
0.461 ms. On the B200 these went from 0.254 to 0.213 ms and from 0.147 to
0.106 ms. Convolution times include both layers.

## Host calls on B200, job 1022248

The same fp32 setup with `scope=e2e`, 60 warm-ups and nine blocks of
30 calls included neighbour construction and host transfers. The candidate
ran first. The extra 8- and 1,000-atom cases use repeats 1 and 5.

| Precision-atoms | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|
| fp32-8 | 0.53023 → 0.50868 | -4.06% | 15,088 → 15,727 | 1030.7 → 1033.7 | 709.7 → 707.7 |
| fp32-64 | 0.75008 → 0.70874 | -5.51% | 85,324 → 90,302 | 1031.3 → 1035.5 | 761.7 → 747.7 |
| fp32-216 | 1.09002 → 0.99919 | -8.33% | 198,161 → 216,176 | 1040.6 → 1036.6 | 869.7 → 857.7 |
| fp32-512 | 1.56396 → 1.39473 | -10.82% | 327,374 → 367,097 | 1039.3 → 1039.1 | 1089.7 → 1009.7 |
| fp32-1000 | 2.31175 → 1.99992 | -13.49% | 432,573 → 500,019 | 1042.2 → 1040.6 | 1455.7 → 1295.7 |

## Accuracy and selection

All 17 rows passed the suite's 3% comparison and accuracy checks. Maximum
candidate differences from CPU fp64 exact evaluation across both scopes
and devices are shown below. The CPU loader also factors the first layer.
The independent synthetic model checks in `tests/export/test_single_element.py`
compare directly with mace-torch on two geometries. Both CUDA tests
passed on each device. The B200 also passed with JIT disabled and with
floating-point atomics enabled (job 1022249).

| Precision | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| fp32 | 8.22e-8 | 8.90e-6 | 9.84e-8 |
| fp64 | 1.07e-14 | 2.05e-14 | 9.54e-17 |

The [Lean proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialBasis.lean) covers the first message and
its directional derivative in exact arithmetic. The rewrite applies only
to eligible exports made with `--single-element`. CUDA spline and mixed
precision retain their existing graphs. These measurements compare exact
mode with exact mode. They do not imply that switching from spline to exact
will improve speed.

Record build provenance first. Use the same file on both builds and
set `tag` to `before` or `after`.

```bash
python -m bench.suite run --config bench/configs/single_element_exact_cuda.json --model silicon.tmace --require-all --output "$tag.json"
python -m bench.suite compare before.json after.json
```
