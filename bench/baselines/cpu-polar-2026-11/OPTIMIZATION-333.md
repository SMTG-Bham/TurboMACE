# CPU polar optimization, 13 November 2026 (#333)

The packed double-precision CPU polar products substantially reduce four-thread full-call time.
The existing accuracy tolerances remain unchanged. Serial gains are smaller and depend on BLAS/workload;
this does **not** restore every workload to the speed of the numerically incorrect pre-repair version.
Packed weights trade retained memory for throughput.

Implementation measured: `49944d929c9281b5b2c72091cc67d7180671774d`.
Corrected baseline: `7abe8acfc1a35a0bb850a4086ce78db18abf1a15` (rebuilt from source with matched settings).
The pre-repair timing reference is `2fda4e18dbdcbf1ba15cd20fb5552d6247c943a9`; it has known accuracy
failures and is not an acceptable numerical target. See the [original repair report](REPORT.md).

## Implementation

- Cache compact double weights in both orientations for polar readout/field linears, tensor-product
  mixes and node MLPs. The AVX2 kernel processes three rows and sixteen output channels per tile,
  parallelizing output columns so small systems can use the available threads. Reductions, path sums,
  original weights and adjoints retain double precision; feature buffers remain float32.
- Keep BLAS for portable builds, narrow channels, one-row products and serial products with more than
  nine rows. `TM_POLAR_PACK=0` selects the BLAS fallback for A/B comparisons. FP64 uses its existing BLAS path.
- Reuse tensor-product and MLP backward buffers. Memory reporting includes the new caches and retained
  buffers; `release_workspace()` frees them. Packing occurs during warmup, so these are steady-state timings.
- Preserve the dependency-based selection of wide sensitive linears. Also widen polar maps whose every
  path has at most 64 input/output channels. Fresh baseline OpenBLAS AVX2 qualification reproduced a
  native-batch energy discrepancy of 4.415e-5 against the existing 4e-5 limit. A per-row float32 workaround
  failed another portable case; retaining the original double weights/accumulation for these tiny maps
  passes both. The trained model's expensive 512-channel backbone retains its previous precision policy.

## Accuracy qualification

All checks below used the working mace-torch 0.3.17 / graph_longrange 0.4.4 oracle, including trained
MACE-POLAR-1-S in both precisions. No accuracy limit was relaxed.

- **40 polar checks in each of eight configurations:** MKL/OpenBLAS × portable/AVX2 × one/four threads.
- **156 CPU polar/export/fallback/native-kernel checks pass** on MKL AVX2 at one thread. One unrelated
  optional OMAT/OFF checkpoint-reader test skips; the polar oracle checks run.
- **6 targeted OpenBLAS checks pass with packing disabled.**
- **47 CUDA checks pass** on RTX 4080 SUPER: 24 polar, 15 PIMD and 8 host-I/O checks. Shared lowering
  changes are hints; CUDA numerical kernels are unchanged.

Coverage includes native-neighbour batch reorder/repetition, shared tensor-product input gradients,
65-channel padding/tails, workspace release and cache reuse. The standalone kernel test compares both
orientations and row/channel tails against a long-double reference, checks padded strides and verifies
that beta=0 ignores NaNs in the old output. The existing finite-difference checks remain enabled.

## Measurement conditions and limits

Intel Core i7-14700KF, GCC 15.3, Python 3.12, MKL 2026.0 or OpenBLAS 0.3.34, AVX2 (`v3`). One thread
is pinned to CPU 2; four threads use CPUs 2,6,12,14. BLAS itself has one thread. Explicit `KMP_AFFINITY`
is necessary with the MKL/GNU OpenMP combination: `OMP_PLACES` alone collapsed the workers onto one core.
The worker records the actual per-thread affinity masks. Baseline and candidate use identical builds
except for source changes; build manifests and native-extension hashes are retained.

Each fresh process loads the same exported model, warms up three times, and measures seven samples of
three full `compute(atoms)` calls. Model loading is excluded; native neighbours, energy, forces and stress
are included. Profiles are collected separately after timing and peak RSS. Each result is checked for
finite values and bit-identical repeat calls at the fixed configuration.

Three initial AB/BA/AB pairs were followed by bounded retries, at most ten pairs per configuration.
**C** means three complete pairs passed the unchanged repository load/affinity monitor; their three round
medians are summarized. **D** means that target was not reached; the original three fixed pairs are shown
as diagnostic measurements. Selection uses only the environment monitor, never the timing result.
Every accepted and rejected attempt is retained. The user chose to continue under current workstation
load; no busy-node threshold was relaxed. This is not an idle-workstation 3% performance qualification.

## Full-call fp32 results

Negative changes are shorter calls. Throughput is atom-steps/s. C/D has the meaning above.

| BLAS | Threads | Case | Evidence | Baseline ms | Candidate ms | Change | Baseline atom-steps/s | Candidate atom-steps/s |
|---|---:|---|:---:|---:|---:|---:|---:|---:|
| mkl | 1 | NaCl16 | C | 15.931 | 15.925 | -0.0% | 1004 | 1005 |
| mkl | 1 | NaCl128 | D | 107.711 | 107.896 | +0.2% | 1188 | 1186 |
| mkl | 1 | ethanol_ion | C | 8.337 | 8.614 | +3.3% | 1080 | 1045 |
| mkl | 1 | water_field | C | 4.856 | 4.548 | -6.3% | 618 | 660 |
| mkl | 4 | NaCl16 | D | 11.300 | 7.091 | -37.2% | 1416 | 2256 |
| mkl | 4 | NaCl128 | D | 38.086 | 33.242 | -12.7% | 3361 | 3851 |
| mkl | 4 | ethanol_ion | D | 7.801 | 4.422 | -43.3% | 1154 | 2035 |
| mkl | 4 | water_field | C | 4.572 | 2.350 | -48.6% | 656 | 1276 |
| openblas | 1 | NaCl16 | C | 17.879 | 18.133 | +1.4% | 895 | 882 |
| openblas | 1 | NaCl128 | C | 114.367 | 114.767 | +0.3% | 1119 | 1115 |
| openblas | 1 | ethanol_ion | D | 10.386 | 9.504 | -8.5% | 867 | 947 |
| openblas | 1 | water_field | C | 7.034 | 5.717 | -18.7% | 426 | 525 |
| openblas | 4 | NaCl16 | C | 12.464 | 8.761 | -29.7% | 1284 | 1826 |
| openblas | 4 | NaCl128 | D | 43.861 | 38.082 | -13.2% | 2918 | 3361 |
| openblas | 4 | ethanol_ion | C | 8.559 | 5.620 | -34.3% | 1052 | 1602 |
| openblas | 4 | water_field | C | 6.385 | 3.463 | -45.8% | 470 | 866 |

## Memory

Peak RSS is the fresh process high-water mark, including Python, model and libraries. Retained operator
workspace excludes ordinary model weights and other engine allocations; it includes the derived packed
weights and reusable buffers. These are different scopes. Reported values are medians from the same
records as the timing table, before profiling.

| BLAS | Threads | Case | Baseline RSS MiB | Candidate RSS MiB | Baseline workspace MiB | Candidate workspace MiB |
|---|---:|---|---:|---:|---:|---:|
| mkl | 1 | NaCl16 | 232.9 | 234.8 | 12.631 | 14.303 |
| mkl | 1 | NaCl128 | 338.0 | 349.8 | 101.064 | 114.439 |
| mkl | 1 | ethanol_ion | 223.2 | 272.9 | 3.725 | 53.416 |
| mkl | 1 | water_field | 220.1 | 267.5 | 0.960 | 50.024 |
| mkl | 4 | NaCl16 | 236.1 | 286.3 | 12.631 | 63.053 |
| mkl | 4 | NaCl128 | 341.8 | 402.3 | 101.064 | 163.189 |
| mkl | 4 | ethanol_ion | 225.4 | 275.1 | 3.725 | 53.416 |
| mkl | 4 | water_field | 220.6 | 268.0 | 0.960 | 50.024 |
| openblas | 1 | NaCl16 | 213.6 | 215.1 | 12.631 | 14.303 |
| openblas | 1 | NaCl128 | 318.0 | 330.0 | 101.064 | 114.439 |
| openblas | 1 | ethanol_ion | 207.9 | 253.0 | 3.725 | 53.416 |
| openblas | 1 | water_field | 207.8 | 248.0 | 0.960 | 50.024 |
| openblas | 4 | NaCl16 | 217.4 | 266.9 | 12.631 | 63.053 |
| openblas | 4 | NaCl128 | 323.5 | 382.4 | 101.064 | 163.189 |
| openblas | 4 | ethanol_ion | 208.0 | 255.5 | 3.725 | 53.416 |
| openblas | 4 | water_field | 207.9 | 248.4 | 0.960 | 50.024 |

Four-thread packed caches add roughly 49–62 MiB of retained workspace for these models, depending on
batch size. Serial bulk products avoid that packed-weight cost. The packed layout depends on weights,
not batch size, and is reused across native-neighbour batch changes. A workspace release rebuilds it on
next use. Keeping the original double weights remains necessary for accuracy.

## FP64 and nonpolar controls

FP64 changes only buffer reuse; the packed kernel is confined to CPU fp32 polar products. Its complete
measurement set is below, with the same C/D distinction. The noisy diagnostic rows cannot establish a
3% regression or equivalence under the current workstation load. All available controlled FP64
comparisons are between -1.0% and +2.7%. For the diagnostic MKL serial-water outlier (+9.2%), the
unchanged baseline itself ranges from 6.526 to 9.236 ms across the ten attempts, while the candidate
ranges from 6.497 to 9.696 ms. This run cannot resolve that case at the 3% level.

| BLAS | Threads | Case | Evidence | Baseline ms | Candidate ms | Change |
|---|---:|---|:---:|---:|---:|---:|
| mkl | 1 | NaCl16 | C | 26.659 | 26.518 | -0.5% |
| mkl | 1 | NaCl128 | D | 184.484 | 184.680 | +0.1% |
| mkl | 1 | ethanol_ion | C | 12.448 | 12.789 | +2.7% |
| mkl | 1 | water_field | D | 6.749 | 7.368 | +9.2% |
| mkl | 4 | NaCl16 | C | 15.589 | 15.560 | -0.2% |
| mkl | 4 | NaCl128 | D | 57.696 | 57.116 | -1.0% |
| mkl | 4 | ethanol_ion | D | 9.846 | 9.861 | +0.2% |
| mkl | 4 | water_field | D | 5.967 | 5.867 | -1.7% |
| openblas | 1 | NaCl16 | C | 29.817 | 29.745 | -0.2% |
| openblas | 1 | NaCl128 | D | 203.082 | 201.634 | -0.7% |
| openblas | 1 | ethanol_ion | C | 15.054 | 14.908 | -1.0% |
| openblas | 1 | water_field | C | 9.466 | 9.386 | -0.8% |
| openblas | 4 | NaCl16 | D | 18.405 | 18.497 | +0.5% |
| openblas | 4 | NaCl128 | D | 68.003 | 69.104 | +1.6% |
| openblas | 4 | ethanol_ion | D | 11.346 | 11.240 | -0.9% |
| openblas | 4 | water_field | D | 7.992 | 7.873 | -1.5% |

The eight-case ordinary CPU gate reports **incomparable**, controlled=`False`. The unchanged nonpolar arithmetic covers fp64/fp32 exact/spline calls, one/four threads and an end-to-end
case. Its raw median changes are between -2.0% and +1.3%. The actual gate verdict is preserved in the evidence rather than relabelled as a pass.

| Nonpolar case | Baseline ms | Candidate ms | Change |
|---|---:|---:|---:|
| graph-8-exact | 0.375 | 0.380 | +1.3% |
| graph-64-spline | 2.216 | 2.206 | -0.4% |
| graph-216-spline | 7.427 | 7.512 | +1.1% |
| graph-64-4threads | 0.681 | 0.667 | -2.0% |
| e2e-64 | 2.305 | 2.335 | +1.3% |
| graph-64-spline-fp32 | 2.260 | 2.262 | +0.1% |
| graph-216-spline-fp32 | 7.495 | 7.455 | -0.5% |
| graph-1000-spline-fp32 | 35.134 | 34.776 | -1.0% |

## Remaining overhead and A/B switch

The fresh pre-repair reference and `TM_POLAR_PACK=0` runs are diagnostic under the same current load.
They are not the corrected baseline and do not override its accuracy requirements. The packed-disabled
candidate still has scratch reuse and the tiny-map precision safeguard.

| MKL fp32 threads | Case | Pre-repair ms | Optimized ms | Remaining change vs pre-repair | Packed-disabled candidate ms |
|---:|---|---:|---:|---:|---:|
| 1 | NaCl16 | 13.867 | 15.925 | +14.8% | 16.401 |
| 1 | NaCl128 | 94.482 | 107.896 | +14.2% | 108.418 |
| 1 | ethanol_ion | 6.483 | 8.614 | +32.9% | 8.248 |
| 1 | water_field | 3.086 | 4.548 | +47.4% | 4.929 |
| 4 | NaCl16 | 7.291 | 7.091 | -2.7% | 11.168 |
| 4 | NaCl128 | 29.341 | 33.242 | +13.3% | 40.894 |
| 4 | ethanol_ion | 5.781 | 4.422 | -23.5% | 7.892 |
| 4 | water_field | 2.710 | 2.350 | -13.3% | 4.398 |

The remaining serial cost is a documented tradeoff: accuracy-preserving double products are still more
expensive than the invalid float32 implementation, and MKL can be competitive with the custom kernel
for serial small molecules. The controlled MKL serial-ethanol case is 3.3% slower than the corrected
baseline, exceeding the usual 3% target. This is retained as an explicit tradeoff of the common dispatch:
the same packed path benefits OpenBLAS and gives the larger four-thread gains. `TM_POLAR_PACK=0` permits a workload-specific BLAS comparison. Four-thread
column parallelism provides the strongest improvement; no universal serial speedup is claimed.

## Profiles and reproduction

Separate three-call MKL four-thread NaCl-128 profiles (mean per call, median across the selected rounds):

| Operator group | Baseline ms | Candidate ms |
|---|---:|---:|
| Linears | 15.780 | 13.800 |
| Tensor-product mixes | 6.446 | 4.067 |
| Node MLPs | 1.984 | 1.494 |

The committed worker reproduces one fresh-process measurement; run it with each build's Python and
`TM_BENCH_ENGINE_ROOT` pointing to that build's source checkout. Repeat in AB/BA/AB order for each
case, precision and thread count. For one thread use CPU 2 and `OMP_NUM_THREADS=1`.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OMP_PROC_BIND=close OMP_PLACES=cores \
KMP_AFFINITY='granularity=fine,explicit,proclist=[2,6,12,14],norespect' \
TM_ISA=v3 TM_BENCH_ENGINE_ROOT=/path/to/checkout \
taskset -c 2,6,12,14 /path/to/env/bin/python /path/to/bench/polar_cpu.py \
  --model /path/to/polar.tmace --precision fp32 --threads 4 \
  --case NaCl128 --output result.json
```

The NaCl, ethanol and water fixtures are defined in [the worker](../../polar_cpu.py). The original
report gives the compatible oracle test invocation. Repeat `tests/parity/test_polar.py` with `TM_ISA`
set to `base`/`v3`, OMP threads 1/4, and each BLAS-linked environment; include the native kernel tests
and export/fallback suites as recorded above.

[optimization-333.json](optimization-333.json) contains all timing samples, throughput, RSS, workspace,
profile aggregates, monitor decisions, affinity masks, source/model/binary hashes and the ordinary gate
verdict. Raw reports, build manifests and validation logs are retained locally under ignored
`build/issue333/final/`. Remaining serial overhead, packed-cache memory and the unqualified 3% gate are
explicit limitations of this result.
