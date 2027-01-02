# Small dense CUDA fp32 joint receiver

19 December 2026. Native single-system calls on existing MPA-0 and
OMAT-0 medium splines, returning energy, forces and stress. Measure
TurboMACE against itself here. No hardware identifier was added.

## Scope

The second convolution can already share angular and radial work on
the supported ten-path coupling. On 128-channel binary graphs with
80–128 stored edges per atom, start using the existing joint contraction
at 64 atoms even below two rows per streaming multiprocessor. Require
the existing automatic dense scheduling checks and a compiled spill-free
kernel. All previous dispatches remain available. Sparse inputs, explicit
overrides, deterministic calls, halos, tiles and checkpointing retain
their previous paths. Neither spline fitting nor validation changes.

The exact algebra is in [AngularReceiver.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/AngularReceiver.lean)
and [ReceiverRadial.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/ReceiverRadial.lean). The joint
contraction distributes common factors over sums. Floating-point sums
and atomic updates can round differently. Check both models with
`python -m pytest -q tests/backends/cuda/test_cuda_sm80_joint.py -k dense`.
This covers a dense 64-atom cell, a sparse cell and return to the dense
cell, replay with changed positions, explicit atomic override and
deterministic replay. Two tests passed on each device.

## Matched gates

Each entry is reference → candidate. The [raw rows](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-small-joint.csv)
give MAD, peak process RSS before CPU validation, device-wide memory
snapshots and max absolute error against CPU exact radial on the last
frame. Snapshots do not measure native CUDA allocation peaks.

| GPU | Model | Case | ms | atom-steps/s | peak RSS MiB | Wall saving |
|---|---|---|---:|---:|---:|---:|
| RTX 3060 | MPA-0 | 64 | 0.72123 → 0.67813 | 88,738 → 94,377 | 4447.3 → 4444.5 | 5.98% |
| RTX 3060 | MPA-0 | 128 | 1.21814 → 1.19796 | 105,078 → 106,849 | 4451.6 → 4453.5 | 1.66% |
| RTX 3060 | OMAT-0 | 64 | 0.68787 → 0.69184 | 93,041 → 92,507 | 4472.2 → 4469.4 | -0.58% |
| RTX 3060 | OMAT-0 | 128 | 1.17716 → 1.16000 | 108,736 → 110,345 | 4471.0 → 4472.9 | 1.46% |
| A100 | MPA-0 | 64 | 0.33948 → 0.33314 | 188,522 → 192,112 | 1015.5 → 1010.3 | 1.87% |
| A100 | MPA-0 | 128 | 0.46553 → 0.46088 | 274,956 → 277,730 | 1037.1 → 1036.3 | 1.00% |
| A100 | OMAT-0 | 64 | 0.33663 → 0.33251 | 190,118 → 192,478 | 1032.6 → 1037.1 | 1.23% |
| A100 | OMAT-0 | 128 | 0.42460 → 0.44868 | 301,459 → 285,280 | 1054.6 → 1055.8 | -5.67% |
| B200 | MPA-0 | 64 | 0.15846 → 0.15706 | 403,879 → 407,476 | 981.5 → 982.9 | 0.88% |
| B200 | MPA-0 | 128 | 0.19454 → 0.19147 | 657,976 → 668,502 | 982.0 → 986.6 | 1.57% |
| B200 | OMAT-0 | 64 | 0.15836 → 0.15536 | 404,130 → 411,938 | 981.5 → 983.7 | 1.90% |
| B200 | OMAT-0 | 128 | 0.19395 → 0.19089 | 659,956 → 670,556 | 982.6 → 984.7 | 1.58% |

Maximum candidate errors against CPU exact radial were 1.911e-07 / 2.066e-06 / 3.235e-08 in eV/atom, eV/Å and eV/Å³.

The 28-SM RTX 3060 already used the same kernel at both sizes. Its spread
illustrates timing variation. Do not count its apparent wins as gains.
On the B200 all four medians improved, by 0.88–1.90%.

### A100 repeat

The first recorded OMAT-0 comparison at 128 atoms failed the 3% gate.
The two series had a visible timing change during sampling. Reference
calls moved from 464 to 424 µs, candidate calls from 460 to 420 µs.
The drop occurred one block earlier for the reference, so the medians
compared different regimes. The 5.67% regression above remains part
of the record. No clock cause is assumed.

For [the repeats](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-small-joint-warm.csv) increase warm-up from 64
to 1,536 calls, then measure 31 blocks of 64 calls. Run the reference
first (AB), then the candidate first (BA). Keep every result.

| GPU | Model | Case | ms | atom-steps/s | peak RSS MiB | Wall saving |
|---|---|---|---:|---:|---:|---:|
| A100 | MPA-0 AB | 64 | 0.31091 → 0.30744 | 205,846 → 208,170 | 1012.9 → 1014.3 | 1.12% |
| A100 | MPA-0 AB | 128 | 0.41553 → 0.42147 | 308,043 → 303,702 | 1037.2 → 1034.7 | -1.43% |
| A100 | MPA-0 BA | 64 | 0.31174 → 0.29494 | 205,301 → 216,995 | 1014.8 → 1014.5 | 5.39% |
| A100 | MPA-0 BA | 128 | 0.41515 → 0.41010 | 308,323 → 312,122 | 1034.6 → 1034.2 | 1.22% |
| A100 | OMAT-0 AB | 64 | 0.30849 → 0.30741 | 207,460 → 208,192 | 1038.4 → 1037.2 | 0.35% |
| A100 | OMAT-0 AB | 128 | 0.41220 → 0.40799 | 310,531 → 313,737 | 1059.3 → 1055.6 | 1.02% |
| A100 | OMAT-0 BA | 64 | 0.30822 → 0.30536 | 207,647 → 209,590 | 1037.6 → 1039.8 | 0.93% |
| A100 | OMAT-0 BA | 128 | 0.41169 → 0.40779 | 310,912 → 313,884 | 1056.4 → 1057.6 | 0.95% |

Maximum candidate errors against CPU exact radial were 1.911e-07 / 1.982e-06 / 2.63e-08 in eV/atom, eV/Å and eV/Å³.

All eight warm comparisons passed. The failed OMAT-0 case improved
by 1.02% and 0.95% in the two orders. At 128 atoms on MPA-0 the result
is inconclusive, with one repeat 1.43% slower and the other 1.22%
faster. Retain the extension for the consistent B200 improvements,
the lower receiver time on both cluster GPUs and seven of eight
positive A100 warm comparisons. Do not infer a win for every row.

## Profile

`TM_PROFILE=1` disables normal graph replay. These are means over
32 MPA-0 calls after the first cycle. Receiver is part of backward
convolution. Use the gates for end-to-end wall time.

| GPU | Case | Forward conv ms | Backward conv ms | Receiver ms | Device sum ms |
|---|---|---:|---:|---:|---:|
| RTX 3060 | 64 smooth | 0.2214 → 0.2401 | 0.2346 → 0.2326 | 0.2282 → 0.2272 | 1.0425 → 1.0286 |
| RTX 3060 | 128 smooth | 0.4350 → 0.4370 | 0.4402 → 0.4401 | 0.4337 → 0.4344 | 1.6803 → 1.6746 |
| A100 | 64 smooth | 0.0790 → 0.0790 | 0.0981 → 0.0951 | 0.0872 → 0.0844 | 0.5088 → 0.5024 |
| A100 | 128 smooth | 0.1201 → 0.1202 | 0.1489 → 0.1427 | 0.1378 → 0.1320 | 0.6682 → 0.6560 |
| B200 | 64 smooth | 0.0469 → 0.0469 | 0.0529 → 0.0506 | 0.0419 → 0.0397 | 0.3269 → 0.3232 |
| B200 | 128 smooth | 0.0552 → 0.0553 | 0.0709 → 0.0672 | 0.0599 → 0.0563 | 0.3700 → 0.3633 |

## Provenance

- Base `d46759c10b351c5987fbefbdd305835f2fb24515`. The staged candidate changes only
  `cpp/src/cuda/cuda_conv.cu`, SHA-256
  `9bd3532a39d951b0398b9ed36ec7db2d6bc0d286dd0c07ded28a99035e043eeb` →
  `e2770e3835f640665d21e8c0bf243d040ededc33c61c656ab9a2f72cec164278`.
  Recompile the fp32 translation unit and relink with the same build.
- RTX 3060 WSL `rtx-cross`, BlueBEAR A100 65144099 and Baskerville B200
  1023932. A100 warm repeats 65144322. First A100/B200 jobs 65143983
  and 1023929 supplied profiles, binaries and tests. Their suite runs
  lacked the candidate build record and are excluded. Repeat with
  `build_tools/record_build.py` for **each** binary before the runs.
- Use the [motion runner](cuda-auto-motion.md#reproduce-the-motion-gate)
  with smooth MgO, seed 13, 0.015 Å rattle, repeats (2,2,2) and (4,2,2)
  for cases `mgo-64-smooth` and `mgo-128-smooth`. The second overrides
  the integer repeat in the staged fixture. Runner SHA-256
  `671d6f4a57afe6606e8c698d21cd8457cf9be185bb50cab31f3b8f91295106b7`.
  Use 13 samples of 32 calls after 64 warm-ups for the first gate,
  one CPU thread and separate workers. Synchronise at sample boundaries.
  Run `python -m bench.suite compare base.json trial.json` per model and GPU.
