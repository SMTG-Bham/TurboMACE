# Automatic CUDA reuse at 8–63 and 17,577–32,768 atoms

19 December 2026. Native single-structure fp32 spline force calls on
eligible 6 Å MP-0 and MPA-0 layouts can now build a checked list in
both ranges. This includes OMAT-0 medium. No change to ASE, explicit
skins, batches, fitting or validation. The independent bare SM100
rule still begins at 64 atoms. Below 64 the same fp32 spline restrictions
apply everywhere.

## Matched comparisons

These are median synchronous wall times for one-item sequences with
energy, forces and stress. Each arrow goes from the prior default to the
new default. RSS is the process peak before the validation oracle. Use
the [moving-frame data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-limits.csv) for fresh-search errors,
peak RSS, PyTorch allocation peaks and device usage snapshots. Neither
device metric is a peak of all native allocations. The moving RTX MPA-0 processes had very different
initial RSS (957 vs 4,440 MiB). Use the isolated gate below for memory
comparisons. The warm desktop calls used repeat validation at the upper
limit as described below.

| GPU | Model | Case | ms/step | Atom-steps/s | Peak RSS, MiB | Saved |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 8 | 0.746 → 0.227 | 10,724 → 35,245 | 4,449.0 → 4,445.1 | 69.6% |
| RTX 3060 | MPA-0 | 32768 | 233.668 → 177.638 | 140,233 → 184,465 | 4,689.2 → 4,684.9 | 24.0% |
| RTX 3060 | OMAT-0 | 8 | 0.878 → 0.237 | 9,113 → 33,729 | 4,470.4 → 4,473.4 | 73.0% |
| RTX 3060 | OMAT-0 | 32768 | 225.141 → 172.411 | 145,544 → 190,057 | 4,690.9 → 4,684.6 | 23.4% |
| A100 | MPA-0 | 8 | 0.716 → 0.246 | 11,167 → 32,575 | 1,009.8 → 1,014.7 | 65.7% |
| A100 | MPA-0 | 32768 | 43.505 → 38.849 | 753,192 → 843,460 | 1,294.0 → 1,288.3 | 10.7% |
| A100 | OMAT-0 | 8 | 0.714 → 0.233 | 11,207 → 34,382 | 1,036.8 → 1,034.3 | 67.4% |
| A100 | OMAT-0 | 32768 | 43.408 → 38.715 | 754,886 → 846,387 | 1,283.2 → 1,286.4 | 10.8% |
| B200 | MPA-0 | 8 | 0.411 → 0.139 | 19,454 → 57,640 | 976.5 → 984.1 | 66.2% |
| B200 | MPA-0 | 32768 | 17.119 → 12.808 | 1,914,153 → 2,558,442 | 1,231.3 → 1,231.5 | 25.2% |
| B200 | OMAT-0 | 8 | 0.414 → 0.138 | 19,330 → 57,924 | 976.9 → 985.4 | 66.6% |
| B200 | OMAT-0 | 32768 | 17.129 → 12.776 | 1,912,968 → 2,564,878 | 1,233.1 → 1,233.2 | 25.4% |

The 3% comparison passed for each model on each GPU. The
[boundary matrix](../configs/cuda_auto_limits.json) uses cubic MgO,
one host thread, 32 warm-up calls and three samples of 32 steps. Run
`python -m bench.suite run --config bench/configs/cuda_auto_limits.json --model MODEL.tmace --require-all --output REPORT.json`
on both builds then `python -m bench.suite compare BASE.json TRIAL.json`.
On the RTX 3060 the 32,768-atom MPA-0 CPU reference exceeded 300 s.
Both builds used `"validate": "repeat"` at that size on that host for
both models. This checks finiteness and records bitwise repeatability.
It supplies no independent accuracy test. Keep the fresh-list comparisons
below and the cluster CPU oracle checks.

## Moving coordinates and accuracy

Use the [workload fixtures](../cuda_workloads.py) for MgO at 8, 32, 63,
17,577 and 32,768 atoms plus sheared MgO at 32,768. Replay the smooth
32-frame cycle, changing positions on every step. Reset the list and
probe for each case. Discard one cycle then take the median of three
cycles for the small systems or two for large systems. Synchronise at
each boundary. Profiles cover a separate 32 calls at each endpoint.
For example, on the RTX 3060 the 8-atom MPA-0 profile went from 10,753
Python calls through the fresh host graph path to 2,817 with prepared
submission. On the B200 the 32,768-atom baseline rebuilt GPU lists in
`_compute_chunk_cuda_once` on each step.

Maximum absolute errors, in eV/atom, eV/Å and eV/Å³, respectively

- Against a fresh `skin=0` calculation on frames 0, 9, 19 and 31, 2.997e-07 / 1.117e-06 / 3.443e-08.
- Against CPU exact radial on static cases with an oracle, 1.052e-07 / 2.735e-06 / 2.631e-08.

The same sufficient Verlet bounds apply at either size. A sample only
selects a new list. Reuse checks all atoms, labels, periodicity and the
cell. Integer images, stress volume and fallback to a tight list after
a padded allocation fails are unchanged. The rational identities in
[Verlet.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) do not guarantee identical
floating-point sums after the edge order changes.

## Revisions and tests

- Parent `c3693cac251c7e7a4aff524fe5f508aa5b74c1cb`. The candidate applies only the following inference files to the parent. SHA-256 for `python/turbomace/model.py` changed from `2ed5eb3d11ea17740df6e8f6176407fe55b05e90ae96b868224c94bd63509eb6` to `0e2716ee00a2240d7982243125c2e7c952f4f9d8da94020f5b6608d25373f473`. For `python/turbomace/_auto_skin.py` it changed from `072c4828e94446ba6acb460bdb753929c60558d18d834ca1b11c54db6335ce1c` to `571b26b4e3da23e53f865370ab95dc95a2e124de98f47f96d56ca29cc8ce1f17`. The native extension was identical within each pair. These were staged packages, so the Git field alone cannot identify the trial.
- RTX 3060 WSL run `rtx-limits` with `mpa-retry.json`, BlueBEAR A100 job 65140467 and Baskerville B200 job 1023899. The job logs record extension and export hashes. The separate moving driver `limits_calls.py` has SHA-256 `73e753c103baafa40cc6253b3173f2163a1fde15e0d03c70bd05a33416a05e8e`.
- Run [`lean proofs/Verlet.lean`](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) and `python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py -k portable` with `TM_REPEATED_MP0`, `TM_REPEATED_MPA0` and `TM_OMAT_TMACE`. All 45 selected tests passed on each GPU.
