# CUDA submission on changing cells and rebuilt lists

19 December 2026. Keep the common submission path. No GPU-specific
condition was added. The strongest evidence is on B200, where every
replay with a changing cell or an expired list took less time. Savings
ranged from 0.75% to 2.20%. At 1,728 atoms both fixed-cell runs moved
from just behind Symmetrix to just ahead in this sample. A100 still
trailed Symmetrix on fixed cells. Do not infer a uniform speedup on
RTX 3060 or for a 1,000-atom fixed cell where the list never expired
during timing.

At 8,000 atoms all four A100 medians fell by 0.29–1.03%. The A100
4,096-atom result was mixed. MPA-0 took 0.17–0.21% longer and OMAT-0
took 1.70–1.71% less time. We report both. No per-model rule was
introduced. All runs had matching list hit counts and skin widths
between builds.

The [A100 follow-up](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-recheck.csv) in BlueBEAR job 65130377
reversed worker startup and used 24 timed blocks per build at 4,096
atoms. All four wall-time changes reversed sign. For NVE and NPT
respectively MPA-0 saved 0.36% and 0.77%, while OMAT-0 took 1.07%
and 0.98% longer. Treat the 4,096-atom result as inconclusive. Each
pair shared frames, but regenerated frame hashes differ between jobs.
The comparison cannot isolate the effect of worker startup order.

Both jobs used the same extensions, exports and Python sources from
`616ff757eafff8385164417afc508d6612a46c21` and the change committed as
`0af132ecb8d9d13212236b693b9a78e444e456bf`. The repeat used
`repeat4096.py` and `largerframes.py` on `bear-pg0102u31a`. See the
hashes below and the [manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-runs.csv). The original
eight-block measurements supply the tables and aggregates below.

At 8,000 atoms all four RTX 3060 medians also fell, by 0.06–0.43%.
Across all 16 cases on each GPU, the median of the wall-time changes
was −0.50% on A100, −1.20% on B200 and effectively zero on RTX 3060.
The number of faster cases was 13, 14 and 8 respectively. The maximum
worker RSS in MiB went from 1,144.2 to 1,144.1 on A100, stayed at
1,289.8 on B200 and stayed at 4,425.2 on RTX 3060.

The table shows the percentage change in median wall time for the
native sequence API. Negative entries mean faster. See the
[per-frame costs and rates](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-replay.csv) for all 48 cases.


| GPU | Model | Cell | 1,000 | 1,728 | 4,096 | 8,000 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A100 | MPA-0 | NVE | -0.02% | -0.53% | +0.17% | -0.45% |
| A100 | MPA-0 | NPT | -1.22% | -0.21% | +0.21% | -0.29% |
| A100 | OMAT-0 | NVE | +0.07% | -0.46% | -1.70% | -1.03% |
| A100 | OMAT-0 | NPT | -1.16% | -1.24% | -1.71% | -0.80% |
| B200 | MPA-0 | NVE | +0.05% | -1.36% | -1.57% | -0.89% |
| B200 | MPA-0 | NPT | -2.20% | -1.76% | -0.78% | -1.26% |
| B200 | OMAT-0 | NVE | +0.41% | -1.60% | -0.93% | -1.01% |
| B200 | OMAT-0 | NPT | -1.89% | -1.87% | -1.14% | -0.75% |
| RTX3060 | MPA-0 | NVE | -1.14% | -0.90% | +0.24% | -0.06% |
| RTX3060 | MPA-0 | NPT | -0.31% | +0.07% | -0.08% | -0.09% |
| RTX3060 | OMAT-0 | NVE | +0.34% | +0.16% | +0.09% | -0.38% |
| RTX3060 | OMAT-0 | NPT | +0.22% | +0.33% | +0.07% | -0.43% |

## Native comparison with Symmetrix

The ratio divides the Symmetrix median by the trial median. The large
moving-cell ratios were already present in the baseline. Use the
preceding table for the incremental improvement.

| GPU | Model | Cell | Atoms | Base ms | Trial ms | Symmetrix ms | Ratio |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A100 | MPA-0 | NVE | 1,000 | 1.6151 | 1.6147 | 1.5677 | 0.971× |
| A100 | MPA-0 | NVE | 1,728 | 2.6876 | 2.6733 | 2.5130 | 0.940× |
| A100 | MPA-0 | NPT | 1,000 | 1.9187 | 1.8952 | 12.4991 | 6.595× |
| A100 | MPA-0 | NPT | 1,728 | 2.8397 | 2.8336 | 30.3717 | 10.718× |
| A100 | OMAT-0 | NVE | 1,000 | 1.6080 | 1.6091 | 1.5689 | 0.975× |
| A100 | OMAT-0 | NVE | 1,728 | 2.6527 | 2.6405 | 2.5143 | 0.952× |
| A100 | OMAT-0 | NPT | 1,000 | 1.8833 | 1.8615 | 12.3418 | 6.630× |
| A100 | OMAT-0 | NPT | 1,728 | 2.8066 | 2.7717 | 30.0881 | 10.855× |
| B200 | MPA-0 | NVE | 1,000 | 0.6802 | 0.6805 | 0.6962 | 1.023× |
| B200 | MPA-0 | NVE | 1,728 | 1.0877 | 1.0729 | 1.0829 | 1.009× |
| B200 | MPA-0 | NPT | 1,000 | 0.8438 | 0.8253 | 9.4394 | 11.438× |
| B200 | MPA-0 | NPT | 1,728 | 1.1499 | 1.1296 | 22.1307 | 19.592× |
| B200 | OMAT-0 | NVE | 1,000 | 0.6745 | 0.6772 | 0.6967 | 1.029× |
| B200 | OMAT-0 | NVE | 1,728 | 1.0859 | 1.0685 | 1.0828 | 1.013× |
| B200 | OMAT-0 | NPT | 1,000 | 0.8409 | 0.8250 | 9.3132 | 11.289× |
| B200 | OMAT-0 | NPT | 1,728 | 1.1467 | 1.1253 | 22.1260 | 19.663× |

## Accuracy and timing controls

Maximum absolute differences across each comparison follow. Native
comparisons cover all timed frames. The static comparison uses the
CPU exact radial engine as its reference. All 24 static comparisons passed the 3%
gate. The final column gives the largest static peak RSS before
validation across four cases per model and build.

| Reference | Energy (eV/atom) | Forces (eV/Å) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: |
| Native baseline | 0 | 5.23e-07 | 2.95e-09 |
| Fresh search | 4.02e-08 | 1.21e-06 | 5.65e-09 |
| Static suite oracle | 1.23e-07 | 2.59e-06 | 7.74e-09 |

| GPU | Model | 512 | 1,000 | 1,000 graph | 1,728 | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A100 | MPA-0 | -0.44% | -0.70% | -0.15% | -0.06% | 1040.4 → 1041.8 |
| A100 | OMAT-0 | +0.11% | +0.80% | +0.15% | -0.26% | 1063.7 → 1062.6 |
| B200 | MPA-0 | -0.10% | -0.03% | -0.03% | -0.02% | 988.1 → 987.9 |
| B200 | OMAT-0 | +0.09% | -0.02% | +0.04% | -0.03% | 988.9 → 986.8 |
| RTX3060 | MPA-0 | +2.13% | +0.12% | +0.40% | -0.16% | 4457.5 → 4458.9 |
| RTX3060 | OMAT-0 | -0.16% | +1.41% | +0.37% | +0.52% | 4483.3 → 4485.1 |

## What changed

On an RTX 3060 a 32-call changing-cell profile took the general submission
path 32 times even though only four lists expired. The trial used the
shorter submission path 32 times with four fresh searches. On a valid hit the
integer image offsets remain valid under the same strain check. Submit
the current cell and positions using the existing pinned slots and
normalise the current virial by the current volume. Retain the volume
of the reference cell for a subsequent return to that cell.

On expiry, run the full search. When every atomic number and periodic
flag still matches, the device and graph version agree and the new list
is on the device, submit the new indices and images with the existing
species and system arrays. Check the pinned buffers and output layout
again. Use a distinct version for a later engine-owned graph. A change
of cell always discards search metadata at rebuild. This also saves
staging for larger fixed cells. No change to admission, list width,
cutoff, kernel selection, model files, spline fitting or validation.

[Verlet.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) checks the exact image gather
and endpoint identities. They do not establish floating-point parity
or validate a particular cached graph. The [focused tests](../../tests/backends/cuda/test_cuda_auto_compute.py)
exercise wraps, shear, volume changes, a return to the reference cell
and changes outside the sample. BlueBEAR passed 57 tests and skipped
three SM100 cases. Baskerville passed all 60. The RTX 3060 ran the 15
portable tests. Lean 4.24.0 checked the file.

## Native measurement

[Frame results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-replay.csv) include each block's mean wall
time per call, median, atom-steps/s, process peak RSS, torch peak,
device usage snapshot, frame hash and maximum absolute errors. Each
TurboMACE build runs in a separate persistent process. The parent
creates the frames using the baseline with `skin=0`. Both workers verify
the same frame bytes before measurement. Include assignment of the
positions and cell and `compute([atoms], forces=True, stress=True)`.
Exclude simulation and list instrumentation. Synchronise before and
after the timed calls. Check the hit counts and set of widths in a
separate pass. Compare each timed frame with the baseline and a fresh
baseline search.

Use cubic rocksalt MgO at 4.21 Å, repeated 5, 6, 8 or 10 times per axis,
0.01 Å rattle with seed 13. Initialise at 300 K with seed 31 and remove
centre-of-mass velocity. Use ASE velocity Verlet or NPT Berendsen with
1 fs steps, zero pressure, 100 fs temperature coupling, 500 fs pressure
coupling and bulk modulus 160 GPa. NVE keeps the cell fixed. NPT
updates it. Replay 30 warm-up frames per block, then 64, 48, 40 or 40
timed frames respectively. Each worker has first evaluated the entire
sequence and two untimed blocks.

For 1,000 and 1,728 atoms on the clusters, include Symmetrix 0.3.1
through its public experimental float32 evaluator in the parent
process. Pass precomputed numbers and periodic flags. Repeat all six
process orders twice. A ratio above one means TurboMACE was quicker.
These ratios compare native evaluators on the recorded frames. They
do not measure the new optimisation in isolation or full MD throughput.
For both larger sizes and all RTX runs, repeat the two TurboMACE orders
four times without a competitor. The wins column counts paired blocks
with a shorter candidate time. The headline change compares medians.

## Static controls and provenance

Run [cuda_mgo.json](../configs/cuda_mgo.json) on both builds with the same
medium export on each host. Use one thread, CUDA fp32 splines, energy,
forces and stress. Take nine samples of 40 calls after 40 warm-up calls
on RTX 3060 and B200 or 640 on A100. Use `python -m bench.suite compare`
with the standard 3% threshold. The [static data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-static.csv)
include prebuilt graphs and end-to-end calls. Static controls exercise
little or none of the new work. Profile separately with `TM_PROFILE=1`.
The [manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-runs.csv) includes device timings, software and
model hashes. Profile timings are medians over the last 32 of 64 calls,
with cumulative uniform ±0.003 Å displacements from seed 29 and a
changing first lattice vector. They include profiling overhead.

The baseline is `616ff757eafff8385164417afc508d6612a46c21`. The only
runtime change is `python/turbomace/_auto_skin.py`, Git blob
`f504e3632ca968a00c6e7fa0bd07cf28f7d0074f`, SHA-256
`01f8ea69f45dfc16b89a030e40529b9b4ad4389fe2a8b5edc55bea01de3eab97`.
Check both extensions against the [previous run](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-runs.csv).
The extension and exported file match within each pair. Compare hosts
separately because file hashes, software and machines can differ.
The build directories are staged copies. BlueBEAR used jobs 65130038
and 65130143, Baskerville 1023650 and 1023652 and the desktop used WSL2.
Shared hosts and the desktop can introduce variation. Process peaks
cover the worker lifetime for replays and stop before validation for
static tests. Torch excludes native allocations. The device snapshot
is not peak CUDA memory, which was unavailable.

| Driver | SHA-256 |
| --- | --- |
| bench/suite.py | `33b049a893947cd9e9da4750592fccb4bde52751701e5f3dd6a42e17429b06fa` |
| portable_replay.py | `73ce67330dad533aa34d7dafb581c72f3591e911c06782402d0ea12f1c520284` |
| larger_replay.py | `e3fd2cbe8e2aba7939b5e11097870d164c0791eb43e88492754e081bf608b876` |
| denseframes.py | `1594b4ad1b2c8932e822bb7b056e1f2f3a9d827d08524cd1ab488bcde00de8a7` |
| localframes.py | `62f635affbbff62abeb18d3e6f99dea7da59905b6d3db9c585d7c8f3f3f56616` |
| largerframes.py | `41fb0c6c760007b19aef4857d7e6428a44d8bc0b7c4bdcb3b0cf47342f067475` |
| strainpilot.py | `267b7bc92dc015addd36bf8aa23e30d44b0d6a37f9d5cada1edf6e2f9d5eb95a` |
| repeat4096.py | `7a4d0feb0961b125663484c01dbb3bf357b8b4fd22fb68c9477ca46e300a5d54` |
