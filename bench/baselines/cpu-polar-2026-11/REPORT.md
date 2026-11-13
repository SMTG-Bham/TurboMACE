# CPU polar precision repair, 13 November 2026 (#193)

Follow-up: [CPU polar optimization #333](OPTIMIZATION-333.md) records the subsequent packed-kernel
speedups, full BLAS/ISA accuracy matrix, memory tradeoffs and current-load performance limits.

The CPU fp32 polar accuracy and batch-consistency failures are fixed without changing their limits.
The cost is **15–48% longer full calls** in the four measured MACE-POLAR-1-S exact-mode cases.
This exceeds the usual 3% threshold and is justified by the correctness requirement in
[CONTRIBUTING.md](../../../CONTRIBUTING.md). It is not a passing performance gate.

## Implementation and validation

Baseline `2fda4e18dbdcbf1ba15cd20fb5552d6247c943a9` is the PR merged with main before the precision repair.
Candidate `5feb6fb` keeps float32 feature storage and message-passing backbone linears, while retaining
float64 weights/accumulation in the polar readout/field linears, node MLPs and tensor-product channel/path
sums and adjoints. Graph dependencies select the linears, including for older exported checkpoints.
The CUDA numerical kernels and nonpolar CPU arithmetic are unchanged by this repair.

- 151 CPU polar/export/fallback checks pass; one optional checkpoint-reader test skips for missing
  OMAT/OFF checkpoints. The trained MACE-POLAR-1-S polar checks run and pass in both precisions.
- The expanded 37-check polar suite passes with MKL and OpenBLAS on portable/AVX2 builds and one/four
  threads. The final compiled dependency selection passes the full MKL AVX2 suite at one thread and the
  OpenBLAS portable suite at four threads; equivalent diagnostic selection passed before compilation too.
- 40 RTX 4080 SUPER checks pass: 24 polar, 8 PIMD with PLUMED and 8 packed-I/O checks.
- New regressions cover native-neighbour batch size/order changes, workspace release and both gradient
  contributions when a tensor product reads the same input twice. No tolerances were relaxed.

An initial repair widened every polar model linear and cost 55–90% in the first timing comparison.
Restricting the wider arithmetic to the polar readout/field subgraph preserved accuracy and reduced that cost.
Further optimization must preserve the new checks. The signed charge normalization can amplify otherwise
small float32 GEMM differences between batch shapes.

## Timing and memory

Intel Core i7-14700KF, GCC 15.3, Python 3.12, Torch 2.8.0+cpu, Intel MKL and the AVX2 (`v3`) extension.
One thread, affinity CPU 8, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`; BLAS thread counts are one.
Three fresh baseline/candidate process pairs run in AB/BA/AB order. Each process evaluates both precisions
and all four cases. Each case has three warmups and seven samples of three full `compute(atoms)` calls;
the table reports the median of the three round medians. Model loading is excluded; neighbour work and
energy/force/stress evaluation are included. The shared workstation was not reserved exclusively, so
these are diagnostic measurements rather than an idle-node qualification.

| CPU fp32 case | Atoms | Before ms | After ms | Change | Before atom-steps/s | After atom-steps/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NaCl, periodic | 16 | 13.194 | 15.836 | +20.0% | 1213 | 1010 |
| NaCl, periodic | 128 | 92.939 | 106.636 | +14.7% | 1377 | 1200 |
| Ethanol ion, charge 1 / spin 2 | 9 | 6.175 | 8.089 | +31.0% | 1457 | 1113 |
| Water, external field (0, 0, 0.05) | 3 | 2.874 | 4.248 | +47.8% | 1044 | 706 |

FP64 before/after medians are 26.581/26.277, 185.446/184.245, 12.416/12.217 and 6.743/6.490 ms in the
same order. These small differences, particularly the noisier water case, do not establish a speedup.
The corrected fp32 implementation remains faster than fp64 for all four cases.

Memory is measured in separate fresh processes per build/precision/case, after three warmups and before
profiling. Peak RSS is the process high-water mark, including Python, model and libraries. Retained operator
scratch comes from `engine.memory_report()['op_workspaces']`; it excludes weights, other engine storage and
temporary scratch, and is not a process peak.

| CPU fp32 case | Before peak RSS MiB | After peak RSS MiB | Before retained operator scratch MiB | After retained operator scratch MiB |
| --- | ---: | ---: | ---: | ---: |
| NaCl 16 | 218.3 | 233.3 | 8.902 | 12.631 |
| NaCl 128 | 293.7 | 338.3 | 71.230 | 101.064 |
| Ethanol ion | 218.0 | 222.9 | 1.628 | 3.725 |
| Water with field | 217.9 | 219.7 | 0.261 | 0.960 |

Separate three-call engine profiles attribute the extra work primarily to linears and tensor-product
mixes, with a smaller MLP increase. For NaCl 128, their aggregate forward/backward means change from
36.63 to 42.78 ms (linears), 5.67 to 12.09 ms (dot/scale products) and 2.16 to 3.86 ms (MLPs).
Profiles are excluded from the timing table. FP64 retained operator scratch is unchanged in these cases.

## Other performance evidence and reproduction

The ordinary `bench/cpu_gate.py` comparison against main `007aaee` completed 28 classical CPU cases,
three interleaved rounds, using `cpu.json` and `cpu-fp32.json`. It reports **incomparable**, because the
recorded ISA-variant CMake setting differed (`ON` versus `AUTO`, despite both builds selecting `v3`).
It also detected foreign host work. Its raw median changes range from -1.82% to +3.25%; those are
diagnostics, not a successful 3% gate. The final candidate was rebuilt with an explicit `ON` setting.
The earlier CPU/CUDA timing gates in the PR describe the 11 November branch, not this final integration.

[evidence.json](evidence.json) retains the paired round medians, throughput, memory scopes, separate
profile aggregates and exported-model hash. Raw timing workers/reports, profiles, test logs and the
classical gate reports are retained locally under the ignored `build/pr193-precision/` directory.
The timing workers construct NaCl using `bulk('NaCl', 'rocksalt', a=5.64)` repeated 2×2×2 or 4×4×4,
with `rattle(0.05, seed=1)`; ethanol uses `molecule('CH3CH2OH')` with `rattle(0.05, seed=2)`, charge 1
and spin 2; water uses `molecule('H2O')` with the field above. Both builds load the same float64-exported
MACE-POLAR-1-S `.tmace` with `radial='exact'` and the requested feature precision.

The numerical checks require mace-torch 0.3.17 and graph_longrange 0.4.4. For example:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q -W ignore tests/parity/test_polar.py tests/export \
  tests/backends/test_fallback_warnings.py -m 'not cuda and not hip and not metal'
```

CPU CI now explicitly installs and requires the compatible oracle after the ordinary pinned-dependency
suite, preventing missing polar dependencies from silently passing this qualification.
