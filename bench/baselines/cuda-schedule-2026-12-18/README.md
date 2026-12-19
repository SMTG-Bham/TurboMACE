# Portable FP32 CUDA scheduling pilot

18 December 2026 · TurboMACE `9e6b18b84eac01199e4b475ec20cc7e925d73f4a`

**Keep the tuned defaults available.** The same ten choices ran on the
RTX 3060, A100 80 GB and B200. Only four B200 cases cleared a 3% throughput
improvement in calibration, both moving checks and the independent suite.
This is an offline experiment in isolated builds. It makes no change to
the production engine, environment options or installed packages.

## Confirmed improvements

The B200 in the suite was on a different node from the B200 used for
calibration. Both used the same binaries. The suite applied the decisions
explicitly to test transfer between physical cards of the same type.

| B200 system | Atoms | Default ms | Trial ms | Default atom-steps/s | Trial atom-steps/s | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Si, MPA-0 | 512 | 0.3233 | 0.3138 | 1,583,647 | 1,631,782 | 3.04% |
| Si, MPA-0 | 1,728 | 0.7252 | 0.6786 | 2,382,842 | 2,546,307 | 6.86% |
| SrTiO3, OMAT-0 | 625 | 0.5217 | 0.4890 | 1,198,078 | 1,278,070 | 6.68% |
| SrTiO3, OMAT-0 | 1,715 | 1.0438 | 0.9669 | 1,643,007 | 1,773,619 | 7.95% |

The paired forward kernel processes two channels per lane. For the
625-atom oxide, four warps also shared the reduction. The other three
winners used the unsplit paired forward kernel. All kept the ordinary
receiver. At 1,715 atoms, separate CUDA event profiles put forward
convolution at 0.286 → 0.204 ms and backward at 0.373 → 0.371 ms.
The two largest B200 systems kept stock settings. Changes of +0.04%
and −0.08% on them measure run-to-run variation.

The RTX 3060 favoured the half-warp forward kernel with ordered receivers
on five systems. On 512 Si atoms an ordinary receiver won the moving
test by 6.36%, but the suite improvement was only 1.37%. Keep the default.
The A100 80 GB preferred 128-row forward tiles in five cases and a linear
grid in one. None improved enough to replace the default. No A100 suite
comparison was necessary because every decision retained stock.

## Setup and checks

- FP32 ASE with energy, forces and stress. MPA-0 medium on diamond Si
  (5.43 Å cubic unit, repeats 4, 6 and 10) and OMAT-0 medium on SrTiO3
  (3.905 Å cubic unit, repeats 5, 7 and 10). Gaussian displacement 0.03 Å,
  seed 0. One GPU per run. All results compare TurboMACE against itself.
- The first screen withheld the current forward and receiver choice and
  combined three forward variants with two receivers. The best of six
  still lost 2.0–9.7% on B200. The second screen added two paired forward
  choices and restored normal indexing for the ordinary receiver. Both
  screens retain other hardware-specific decisions in the engine. They
  test the portability of this scheduling choice only.
- Schedule codes are two digits. The first selects linear (0), 128-row
  tiles (1), 2,048-row half-warp reuse (2), paired (3), or paired with
  a four-warp reduction (4). The second selects ordinary (0) or ordered,
  split receiver (1). The ordered path must use the permutation for
  harmonic loads, including on SM100. A separate debug run confirmed
  dispatch for all 180 combinations in the second screen.
- Each candidate used a fresh calculator, 32 warmups and 32 timed moving
  frames. The search chose the lowest median wall time from the same
  menu without consulting the card name. Seed 13 for calibration and
  seeds 301 and 920 for two independent 96-call moving checks. Each
  coordinate varied by ±0.003 Å. Each matched comparison used the same
  active edge count. The initial screen used seeds 0 and 91 with the
  second pair in reverse build order.
- The winner was cached by hardware including UUID, driver, software and
  binary hashes, model, reference geometry, precision and outputs. We
  reloaded that choice in fresh processes. At least 3% improvement in
  calibration and the first moving check was required for inclusion in
  the suite. The second check independently replayed the candidate even
  if the policy had reverted to stock. The final recommendation requires
  at least 3% in both checks and in the suite. This is a stricter
  promotion rule than the project's regression threshold.
- On three additional frames per check, all first-choice results stayed
  within 3.13e-8 eV/atom in energy, 2.16e-6 eV/Å per force component
  and 3.72e-9 eV/Å³ per stress component of stock FP32. No new
  mace-torch oracle measurement. The sampled OMAT spline warning
  (1.37e-7 with a 1e-7 target) remains.
- `bench.suite` used the same six static structures, one worker per
  case and build, alternating build order, 48 warmups and seven
  synchronised samples of 40 calls. `python -m bench.suite compare`
  passed 6/6 on each of RTX 3060 and B200. The B200 reports were
  compared locally with the matching harness after the remote CLI
  lacked an auxiliary module. Maximum worker peak RSS was 4,427.05 →
  4,427.14 MiB on RTX 3060 and 992.36 → 992.32 MiB on B200. Torch
  allocation peaks were unchanged at 17 MiB per GPU, excluding native
  CUDA allocations. These are not measurements of peak device memory.

## Cost and scope

Searching ten candidates per case took 6.5–31.3 seconds on RTX 3060,
6.7–11.7 seconds on A100 and 1.6–2.9 seconds on B200. These intervals
include candidate setup, warmup and checks. They exclude the separate
debug scan, reference runs, holdouts, profiling and process startup.
The cached JSON read took 0.15–0.36 ms after constructing the key.
This cost should be paid at preparation time only. At the confirmed
B200 rates the search alone would take roughly 27,000 to 164,000
calls to recover on the four winners. Start with offline profiles
for repeated workloads and keep the current policy for short runs.

These are specific measurements for two model exports and a limited
number of shapes. Neither FP64, mixed precision, AMD HIP nor unmeasured
NVIDIA architectures are covered. The binary used here is for controlled
experiments only. Treat the B200 choices as candidates for a production
implementation with further boundary and model coverage.

## Data

- [Six-choice screen](blind.csv) and [individual trials](blind-training.csv)
- [Ten-choice screen](training.csv) and [moving checks](validation.csv)
- [Suite comparison](confirmation.csv) and [build identifiers](builds.csv)

The moving-check CSV reports the candidate even when the decision
is `stock`. The confirmation CSV reports the actual policy, including
stock vs stock controls. Times are milliseconds excluding `train_s`
and `setup_s`, which are seconds. Profile columns in the moving checks
are medians of the final five CUDA event timings in separate runs.
Run `python audit.py` in this directory to check the tables and list
the four retained choices.
