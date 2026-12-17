# Compact RFO and trust-region Hessians (#961)

Measured 17 December 2026 at `5154ab2aa0461dc8d3f4dc723b45a78e118bf483` on top of `b6dea549`. The Python solver changes use the unchanged engine built from that base. Both clusters used the same fp64 OMAT program (SHA-256 `3a099c99b58620e533abd237e7bac46faba9dcdc68103fde34478ea832582776`).

The [trial data](relax-compact-961.csv) include each wall time and the final step counts and energies for each structure.

## Reproduction

```sh
python bench/relax_subspace_convergence.py cuda rfo compact MODEL.tmace --count 12 --size 4 --trace
```

Use `rfo` and `trust` with mode `0` (dense steps), `1` (default projected steps with dense Hessian storage) or `compact` (projected steps and Hessian storage). Include `lbfgs 1` as an alternative. Sizes 2, 3 and 4 give Si 64, 216 and 512. For CPU use `cpu` and one OpenMP and BLAS thread. Each entry is median wall time in ms for three complete fixed-cell relaxations to 0.01 eV/Å after a model evaluation. The first solve can include solver initialisation. Runs used separate processes and shared nodes, so small differences are inconclusive. Traces and sampled device peaks came from separate runs.

## Results

| Hardware and batch | RFO dense | RFO default | RFO compact | Trust dense | Trust default | Trust compact | L-BFGS | Batched evaluations RFO / trust / L-BFGS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baskerville CPU 4 × 64 | 5516.5 | 5446.6 | 5419.3 | 5548.1 | 5436.9 | 5416.9 | 2809.1 | 24 / 24 / 13 |
| BlueBEAR A100 4 × 64 | 252.1 | 109.8 | 108.6 | 457.6 | 343.6 | 365.5 | 44.5 | 24 / 24 / 13 |
| A100 4 × 64 reversed | — | 113.0 | 107.3 | — | 375.0 | 337.6 | — | 24 / 24 / — |
| A100 12 × 512 | — | 468.7 | 398.6 | — | 763.5 | 690.4 | 175.0 | 34 / 34 / 17 |
| Baskerville B200 4 × 64 | 171.1 | 66.1 | 65.4 | 324.6 | 217.5 | 217.6 | 31.8 | 24 / 24 / 13 |
| B200 8 × 216 | 894.9 | 94.4 | 91.8 | 1042.0 | 277.5 | 281.6 | 55.4 | 31 / 30 / 17 |
| B200 4 × 512 | 2761.6 | 110.6 | 103.2 | 2645.8 | 314.9 | 312.0 | 55.3 | 34 / 34 / 17 |
| B200 8 × 512 | 3081.7 | 151.3 | 137.0 | 2996.5 | 357.8 | 347.0 | 71.6 | 34 / 34 / 17 |
| B200 12 × 512 | — | 192.3 | 169.5 | — | 435.0 | 380.0 | 86.8 | 34 / 34 / 17 |
| B200 12 × 512 reversed | — | 192.3 | 168.2 | — | 398.0 | 378.2 | — | 34 / 34 / — |

A100 12 × 512 RFO saved 15.0% and trust saved 9.6%. B200 12 × 512 RFO saved 11.9% and 12.5% in the two orders. Trust saved 12.6% and 5.0%. The first order processed 197,632 atom-steps per relaxation batch, counting each structure's reported steps. Throughput rose from 1.028 to 1.166 million atom-steps/s for RFO and from 0.454 to 0.520 million for trust. Compact storage remains opt-in. The A100 small trust case was 6.4% slower on the first run and 10.0% faster in reverse order, so there is no consistent winner. The B200 8 × 216 trust case was 1.5% slower. L-BFGS required fewer evaluations and finished first in every comparison where it ran.

## Memory and batch capacity

Peak PyTorch device allocations in MiB include transient tensors. The separate process samples include CUDA model storage and can miss short allocations. The CPU process peak RSS was 1,001–1,003 MiB across the seven options.

| Hardware and batch | RFO dense | RFO default | RFO compact | Trust dense | Trust default | Trust compact | L-BFGS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A100 4 × 64 | 13.9 | 13.3 | 8.7 | 12.8 | 13.3 | 8.8 | 9.6 |
| A100 12 × 512 | — | 982.8 | 30.8 | — | 983.1 | 31.5 | 48.4 |
| B200 4 × 64 | 33.6 | 35.2 | 32.6 | 35.6 | 35.3 | 32.6 | 33.2 |
| B200 8 × 216 | 216.4 | 117.2 | 35.5 | 190.9 | 117.3 | 35.6 | 41.6 |
| B200 4 × 512 | 585.0 | 324.9 | 39.1 | 512.0 | 325.0 | 39.3 | 42.5 |
| B200 8 × 512 | 1168.7 | 649.8 | 46.1 | 1024.1 | 650.0 | 46.6 | 52.9 |
| B200 12 × 512 | — | 974.7 | 53.2 | — | 975.0 | 53.8 | 66.8 |

For the 4 × 64 CPU and A100 runs, the default, compact and dense RFO states peaked at 1,781,796, 241,700 and 1,191,972 bytes respectively. Trust used 1,794,212, 254,116 and 1,204,388 bytes. L-BFGS used 259,444 bytes. At these ranks a **2 MiB persistent optimiser state budget** would hold an estimated 4 default, 34 compact or 7 dense RFO structures, 4 default, 33 compact or 6 dense trust structures, or 32 L-BFGS structures. This linear estimate excludes transient storage and the evaluator. Longer histories may grow beyond these ranks.

On B200, with a **2,200 MiB sampled process footprint** as an illustrative budget, both default solvers fit 4 × 512 (1,870 MiB) and exceeded it at 8 × 512 (2,450 / 2,454 MiB). Both compact solvers fit 12 × 512 (2,078 MiB), as did L-BFGS (2,112 MiB). Dense steps needed 2,276 / 2,130 MiB for four and 3,264 / 2,970 MiB for eight. This compares observed footprints at tested batch sizes. The driver retains the dense admission bound for fallback. At 12 × 512 the default solver peaks were 3,036 / 3,038 MiB. At 12 × 512 on A100 the defaults peaked at 2,618 MiB each, compact at 1,646 / 1,648 MiB and L-BFGS at 1,700 MiB. The A100 4 × 64 sampled peaks were 886 MiB across Hessian runs. L-BFGS completed too quickly for an A100 sample.

For 12 × 512 RFO, all persistent optimiser tensors together used 2,678,892 bytes at rank 0–14 (16 slots), 5,111,916 at ranks 15–30 (32 slots) and 10,125,420 at ranks 31–33 (64 slots). The default used 340,033,644 bytes including its 768 basis slots. Trust peaked at 10,420,716 versus 340,328,940 bytes. No history directions were evicted.

## Checks and provenance

The default and compact results agreed on evaluation counts, per-structure steps and printed energies (eight decimal places) at every matched size. The focused CPU tests passed 30/30 and the CPU relaxation suite passed 235 with 21 deselected. Tests include dense reconstruction, skipped and nearly dependent pairs, rejected trials, retreat, zero gradients, refills, changed padding, fixed atoms with moving cell, and saved state.

Baskerville jobs were 1020392 and 1020416 for tests, 1020393 for CPU and 1020394, 1020413, 1020435, 1020436, 1020423 and 1020426 for B200 in table order. BlueBEAR jobs 64982234, 64982558 and 64982486 used an A100-SXM4-80GB.
