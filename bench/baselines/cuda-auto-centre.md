# Centred automatic neighbour lists on dense CUDA graphs

19 December 2026. Native single-structure fp32 spline force calls
with existing exports. No new option or device-specific dispatch.

## Decision

A wide list removes repeated searches during bounded motion but still
passes many edges outside the physical cutoff through the graph. After
32 qualifying hits, try a single search with 0.48 Å padding around the
per-coordinate midpoint of each atom's observed range. This reduced the
1,000-atom MgO jump list from 144,808 to 122,000 edges and the fast list
from 145,436 to 122,000 in the separate workload replay. Both retained
one list throughout the final 32 frames.

Start tracking only on a portable 0.8 Å list for a fully periodic
system averaging at least 128 stored edges per atom. Require the
fixed-cell half-skin check on every hit during tracking. Discard
the bounds if the ordinary strain-aware test is needed. The extent
of each atom's box must be below 0.48 Å on the diagonal. The midpoint
is a proposed **search reference**. The current positions must pass
the existing all-atom displacement check against that reference before
the new search. Later calls use the normal checks and expiry policy.
The frame evaluated on the transition still uses the input coordinates.

[Verlet.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) proves the interval midpoint
property, the relative-displacement identity and the omitted-pair
bound given the triangle inequality, over exact rationals. The stored
centre and distances are floating point. The measured errors include
reduction-order changes. No fitting, full-grid validation, cutoff,
explicit-skin or multi-structure behaviour changed.

### Rejected wider scope

An unrestricted version reduced a 512-atom Si list from 34,994 edges
to 23,552. On the RTX 3060 that **increased** median wall time by
17.30% for MPA-0 and 10.98% for OMAT-0. Fewer edges can change the
convolution schedule. The experiment did not isolate a single kernel
as the cause. Reject that version even though it passed the MgO gate.
The retained density guard leaves this Si list alone.

## Matched 1,000-atom MgO gate

Run the [motion gate](cuda-auto-motion.md#reproduce-the-motion-gate)
on each GPU with the same runner, frames and configuration in both
arms. For each model use `python -m bench.suite compare base.json trial.json`.
Use 64 warm-ups, then nine synchronised 32-frame samples per worker.
The table gives reference → candidate. Peak RSS is the process peak
before the accuracy oracle. The [data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-centre.csv) also
include the median absolute deviation, device-wide memory snapshots
and separate controls. Neither RSS nor the snapshots measure peak
native CUDA allocations.

| GPU | Model | Case | ms | atom-steps/s | peak RSS MiB | Wall saving |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | jump | 9.01542 → 8.68982 | 110,921 → 115,077 | 4455.4 → 4457.4 | 3.61% |
| RTX 3060 | MPA-0 | fast | 8.04012 → 7.93967 | 124,376 → 125,950 | 4453.8 → 4452.0 | 1.25% |
| RTX 3060 | OMAT-0 | jump | 8.32178 → 8.16800 | 120,167 → 122,429 | 4484.9 → 4475.3 | 1.85% |
| RTX 3060 | OMAT-0 | fast | 7.45071 → 7.36991 | 134,215 → 135,687 | 4475.9 → 4473.2 | 1.08% |
| A100 | MPA-0 | jump | 1.68274 → 1.59626 | 594,267 → 626,466 | 1037.5 → 1039.3 | 5.14% |
| A100 | MPA-0 | fast | 1.68507 → 1.58982 | 593,446 → 629,002 | 1040.4 → 1042.7 | 5.65% |
| A100 | OMAT-0 | jump | 1.67273 → 1.58565 | 597,825 → 630,657 | 1065.0 → 1062.5 | 5.21% |
| A100 | OMAT-0 | fast | 1.67685 → 1.58283 | 596,356 → 631,780 | 1062.1 → 1062.6 | 5.61% |
| B200 | MPA-0 | jump | 0.72051 → 0.67345 | 1,387,907 → 1,484,890 | 987.0 → 986.8 | 6.53% |
| B200 | MPA-0 | fast | 0.72536 → 0.66740 | 1,378,628 → 1,498,356 | 988.8 → 986.8 | 7.99% |
| B200 | OMAT-0 | jump | 0.71814 → 0.66520 | 1,392,489 → 1,503,297 | 987.5 → 988.6 | 7.37% |
| B200 | OMAT-0 | fast | 0.72450 → 0.66177 | 1,380,262 → 1,511,095 | 987.2 → 987.2 | 8.66% |

Maximum candidate errors against CPU exact radial were 1.104e-07 / 2.343e-06 / 8.414e-09 in eV/atom, eV/Å and eV/Å³.

Maximum candidate errors against a fresh CUDA search over all 32 frames were 6.746e-08 / 1.178e-06 / 8.28e-09 in eV/atom, eV/Å and eV/Å³.

All twelve cases passed the 3% gate. Wall savings were 1.08–3.61%
on RTX 3060, 5.14–5.65% on A100 and 6.53–8.66% on B200.
The smaller desktop differences are close to run-to-run variation.
The guarded Si control retained its original list size and showed
no repeat of the earlier desktop regression.

## Checks outside the gate

The additional cycles use [cuda_workloads.py](../cuda_workloads.py)
with a 0.015 Å rattle. Discard two 32-frame cycles and take the median
of five, then check every frame against a fresh search. The CSV also
includes the first 64 and full 224 calls, which include setup costs.
A short trajectory can pay for the new search before it saves time.

In the short A100 smooth control the reference and candidate both
kept 92,000 edges with a 0.04 Å skin. MPA-0 appeared 6.9% faster
and OMAT-0 9.8% slower. The first samples after model loading varied
substantially. Repeat in one process with 640 warm-up calls per case
then four independent 256-step segments in ABBA order. Reset the list
before each segment and use the actual model callback for that arm.
These averages include rebuilding and tracking. The [control
data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-centre-controls.csv) include shared peak RSS, the
last list and errors on the final frame.

| Model | 256 steps | Base ms/step | Trial ms/step | Wall saving |
|---|---|---:|---:|---:|
| OMAT-0 | MgO smooth | 1.54856 | 1.54775 | 0.05% |
| OMAT-0 | Si jump | 0.63275 | 0.63024 | 0.40% |
| OMAT-0 | MgO diffuse | 1.61510 | 1.61546 | -0.02% |
| OMAT-0 | MgO bounded | 1.66950 | 1.63372 | 2.14% |
| MPA-0 | MgO smooth | 1.53341 | 1.53340 | 0.00% |
| MPA-0 | Si jump | 0.63489 | 0.63547 | -0.09% |
| MPA-0 | MgO diffuse | 1.61786 | 1.61850 | -0.04% |
| MPA-0 | MgO bounded | 1.68109 | 1.63936 | 2.48% |

Use 1,000 MgO or 512 Si atoms. The diffuse case is a synthetic Gaussian
walk with a 0.002 Å per-coordinate step. The bounded case draws new
independent uniform offsets within ±0.11 Å per coordinate over all
256 frames. Both use seed 370. These are synthetic tests of the policy,
not a long molecular dynamics trajectory.

## MPA-0 profiling

Mean CUDA event timings for 32 steady calls with `TM_PROFILE=1`.
Graph replay is off during profiling. Receiver time is included in
backward convolution. Use the unprofiled wall medians for decisions.

| GPU | Case | Forward conv ms | Backward conv ms | Receiver ms | Device sum ms |
|---|---|---:|---:|---:|---:|
| RTX 3060 | 1000 jump | 2.7561 → 2.6475 | 4.5565 → 4.5370 | 4.3477 → 4.3418 | 12.8397 → 12.6107 |
| RTX 3060 | 1000 fast | 2.4462 → 2.3534 | 4.0432 → 4.0176 | 3.8354 → 3.8225 | 11.5466 → 11.3207 |
| A100 | 1000 jump | 0.5516 → 0.4791 | 0.6290 → 0.5950 | 0.5321 → 0.5038 | 2.3531 → 2.1972 |
| A100 | 1000 fast | 0.5008 → 0.4408 | 0.5729 → 0.5513 | 0.4844 → 0.4661 | 2.1469 → 2.0319 |
| B200 | 1000 jump | 0.2241 → 0.1907 | 0.2513 → 0.2348 | 0.1933 → 0.1817 | 0.9988 → 0.9364 |
| B200 | 1000 fast | 0.2245 → 0.1869 | 0.2516 → 0.2355 | 0.1938 → 0.1826 | 0.9993 → 0.9339 |

## Revisions and tests

- Both arms use `d46759c10b351c5987fbefbdd305835f2fb24515` with the
  same native binary per pair. The only inference difference is
  `python/turbomace/_auto_skin.py`, SHA-256
  `6ccf76d370fb0566bc5d0ce3aad8e8b5788add811cff62d9944154be2ffc9243`
  → `0dffff7271cd1d6a3746bb1ea5ce3dd4042c958ff363b98856c7e466b64a78c4`.
  This isolates the change from the independent
  [small joint receiver](cuda-small-joint.md).
- Retained runs include RTX 3060 WSL `rtx-box`, BlueBEAR A100 65144131 and
  Baskerville B200 1023933. Additional driver `centre_calls.py` SHA-256
  `c1506e0b6f1066513134e95f8a9390fdb44643827c417b6291a1bfcdc70c76ee`.
  The A100 ABBA job is 65144621. Exclude 65144395 because it changed
  the module function after the model had cached the original callback.
- Rejected runs include `rtx-centrel`, 65143903 and 1023927 with source
  `d4e3f709db27b7aae81cfa28a9fe167492e274e159db0768b6ead27e06c2d804`.
- Run [`lean proofs/Verlet.lean`](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) and
  `python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py -k "portable_centre or portable_bounded_motion or portable_width_after_expiry or portable_current_cell or portable_large_oom"`
  with MP-0, MPA-0 and OMAT-0 medium exports. All 21 selected tests
  passed on each device. Both bare structures and sequences still
  follow their existing admission rules.
