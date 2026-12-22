# Native CUDA submission costs

19 December 2026. [Gate results and event cycles](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-host.csv) for
the same native MgO trajectories, warm-ups and reports as the
[first-layer test](cuda-early.md). Baseline
`da39846d0f54501c333b0631ef615964d8234467`. The staged trial keeps its
compiled engine. Python file hashes are

- `_auto_skin.py` `8433937685841cf560fe82aa0f8a87d721bf6eb64bd51906140c4bd016d7c098`
- `model.py` `1dd64c17d50ce90a872140f750d31b354f269057cf0d96436fc29fcd8574aae2`

## First comparison

Runs rtx-host, A100 65146983 and B200 1023951. Each used the same
GPU for both arms. Entries show median wall time, throughput and
process high-water mark before validation. GPU usage in the CSV is
a snapshot only.

| GPU | Export | Case | ms | Atom-steps/s | Peak RSS MiB | Time change |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 64 | 0.6311 → 0.6037 | 101402 → 106005 | 4446 → 4443 | -4.34% |
| RTX 3060 | MPA-0 | 128 | 1.0245 → 1.0441 | 124934 → 122598 | 4455 → 4446 | 1.91% |
| RTX 3060 | OMAT-0 | 64 | 0.5826 → 0.6009 | 109858 → 106506 | 4475 → 4471 | 3.15% |
| RTX 3060 | OMAT-0 | 128 | 1.0090 → 1.0090 | 126855 → 126855 | 4473 → 4473 | -0.00% |
| A100 | MPA-0 | 64 | 0.2963 → 0.2785 | 215976 → 229797 | 1010 → 1013 | -6.01% |
| A100 | MPA-0 | 128 | 0.3763 → 0.3809 | 340154 → 336070 | 1038 → 1032 | 1.22% |
| A100 | OMAT-0 | 64 | 0.2960 → 0.2890 | 216194 → 221469 | 1039 → 1037 | -2.38% |
| A100 | OMAT-0 | 128 | 0.3878 → 0.3800 | 330056 → 336828 | 1057 → 1057 | -2.01% |
| B200 | MPA-0 | 64 | 0.1556 → 0.1538 | 411296 → 416179 | 983 → 982 | -1.17% |
| B200 | MPA-0 | 128 | 0.1878 → 0.1865 | 681443 → 686151 | 983 → 986 | -0.69% |
| B200 | OMAT-0 | 64 | 0.1558 → 0.1546 | 410870 → 413886 | 982 → 984 | -0.73% |
| B200 | OMAT-0 | 128 | 0.1879 → 0.1860 | 681048 → 688053 | 983 → 986 | -1.02% |

## Investigating the RTX gate miss

RTX OMAT-0 at 64 atoms missed the gate with a 3.15% regression.
Retain the first comparison in the record. The corresponding short
cycle measured 0.5844 → 0.5806 ms. On A100 the first MPA-0
128-atom gate was 1.22% slower. The B200 gates saved 0.69–1.17%.

[Follow-up results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-paired.csv) include separate workers in
reverse order, plus a within-process check on one warmed graph and
model. Alternate 30 ABBA and BAAB groups per case with 32 calls in
each block. Compare the two block means per implementation within
each group. Use the full `compute([atoms])` methods including the
reuse checks and result copies. On A100 65147575 all four reverse gates
passed, though two favoured the original. The new path won 120/120
paired groups with median savings of 4.3–6.2 µs per call.
The B200 MPA-0 128-atom Python profile dropped from 2,785 to 2,497
function calls over 32 frames. Device operation timings are independent
`TM_PROFILE=1` diagnostics.

On RTX the reversed OMAT-0 gate saved 0.44% at 64 atoms and cost
2.25% at 128. Neither crossed the gate. The candidate won 76 of
120 paired RTX comparisons with median savings of 3.78–5.13 µs.
The median of paired differences can differ from the difference of
two medians. This is a small host saving, most consistent on A100.
We retained it because the original 3.15% slowdown did not reproduce,
the four per-case paired medians improved on both devices and all
B200 gates improved. A single RTX run can still be slower.

The final application on top of `e543b25931460b845bd1e3b7719d352aa7c6b6fe`
also includes the [checked list filter](cuda-compact.md). The combined
`_auto_skin.py` has SHA-256
`de836f35918dee0310c99100e9eb43826d960d9b3b295059eed356faf2a559c3`.
These small smooth cases do not enter the wide-list filter.

## Validation

Each hit still checks the current positions, labels, cell, stream device,
topology version, output layout, environment switches and pinned slots.
The cache holds the topology tuple and fixed arguments for that record.
A direct submission also requires the same direct version. The current
stream is queried per call. Output arrays are copied before reuse.
No spline or floating-point operations changed.

The two basis checks and 60 portable automatic-reuse checks passed on
RTX and A100. The B200 run passed 61/62. One component on the 216-atom
MPA-0 centred case differed from a fresh CUDA search by 1.035e-5 eV/Å
against 1e-5. Three repeats per build in 1023953 passed on the original,
first-layer and host trial. Keep the tolerance unchanged and the first
miss visible. These repeat measurements cannot establish the cause.
