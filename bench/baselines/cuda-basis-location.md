# Sharing CUDA spline locations with the compact basis

19 December 2026. **Reject all three variants.** Reusing the interval,
local coordinate and inverse spacing sped up some OMAT-0 trajectories,
but MPA-0 results changed sign across sizes or repeats. The default
engine remains at `0af132ecb8d9d13212236b693b9a78e444e456bf`.

The [earlier backward trial](cuda-convolution-trials.md) also found
little benefit. This experiment includes the first forward pass and
checks whether getting the location earlier disrupts an existing
combined kernel. It targets existing binary fp32 spline exports on
the native sequence API. There was no new GPU model selection.

## Native fixed-cell results

Values are percent changes in median wall time against a contemporaneous
baseline. Negative means faster. Each pair gives 1,000 then 1,728 atoms.
Use the [initial runs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-basis-location-replay.csv) and
[repeats and final trial](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-basis-location-repeat.csv) for all samples,
wall times, atom-steps/s, memory and maximum absolute errors.

| Trial | Device | MPA-0 | OMAT-0 |
| --- | --- | ---: | ---: |
| Reverse only | RTX 3060 | +0.28 / +0.46 | −0.27 / −0.48 |
| Reverse only | B200 | +0.39 / −0.38 | −0.27 / −0.52 |
| Both passes | RTX 3060 | −0.99 / −0.82 | −0.97 / −0.39 |
| Both passes | B200 | +0.38 / −0.14 | −0.41 / −0.19 |
| Both passes, repeat | B200 | −0.28 / +0.27 | −0.92 / −0.69 |
| Guarded | RTX 3060 | −0.11 / +0.14 | −0.49 / −0.58 |
| Guarded | B200 | −0.21 / +0.12 | −0.19 / −0.05 |

The last B200 row is a control. The guarded variant leaves a planned
density producer alone. On the 1,000-atom profile it preserved all 64
combined writes on B200. Neither basis pass selected the new code.
The unguarded variant displaced all 64 combined writes. Forward
convolution rose from 159 to 167 µs for MPA-0 and from 159 to
164.5 µs for OMAT-0. All eight B200 static controls took longer
(+0.03% to +0.82%) even though they passed the comparison gate.
The guarded version narrowed that range to −0.22% through +0.06%.

On the RTX 3060 both guarded basis passes reused locations on all
64 profiled calls per model. 5 of eight static medians fell.
Changes ranged from -1.92% to +0.46%. All 32 static comparisons
across the two variants and two GPUs passed the 3% gate.

### Guarded native results

| GPU | Model | Atoms | Base ms | Trial ms | Base atom-steps/s | Trial atom-steps/s | Peak RSS MiB, base / trial |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 1,000 | 0.68007 | 0.67865 | 1,470,433 | 1,473,503 | 1100.5 / 1103.9 |
| B200 | MPA-0 | 1,728 | 1.07428 | 1.07562 | 1,608,521 | 1,606,521 | 1100.5 / 1103.9 |
| B200 | OMAT-0 | 1,000 | 0.67617 | 0.67491 | 1,478,910 | 1,481,676 | 1099.9 / 1098.9 |
| B200 | OMAT-0 | 1,728 | 1.07142 | 1.07085 | 1,612,812 | 1,613,666 | 1099.9 / 1098.9 |
| RTX3060 | MPA-0 | 1,000 | 7.03680 | 7.02934 | 142,110 | 142,261 | 4414.8 / 4414.8 |
| RTX3060 | MPA-0 | 1,728 | 12.29328 | 12.31088 | 140,565 | 140,364 | 4414.8 / 4414.8 |
| RTX3060 | OMAT-0 | 1,000 | 6.45848 | 6.42660 | 154,835 | 155,603 | 4422.4 / 4422.4 |
| RTX3060 | OMAT-0 | 1,728 | 11.41014 | 11.34365 | 151,444 | 152,332 | 4422.4 / 4422.4 |

The experiment only used the ungrouped basis with 16 harmonics and
64 padded columns. From 2,000 atoms the default binary path normally
groups edges by species, so this gives no evidence of an improvement at
4,096 or 8,000 atoms. BlueBEAR GPU quota was occupied. There are no
A100 results for this trial and no new Symmetrix or ASE timings.

## What changed

The NVRTC convolution already caches a spline interval index, local
coordinate and inverse spacing per original edge. Its full-view key
includes the current evaluation, radial provider, sender and species
arrays and row buffer. The first compact basis looks up the same
interval independently. The reverse trial reads the existing records.
The second variant also moves a later matching lookup ahead of the first
forward pass. The guarded trial leaves that work in place when a paired
density launch can supply the records. All variants retain full table
fitting, validation and coefficient construction. None allocates an
additional location buffer.

[The Lean check](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/BasisLocation.lean) covers the negative
cutoff sentinel, original-edge gather, species filter, compact row
address and exact cubic derivative. It assumes an identical lookup for
the current geometry. The row number is reusable across pitches, but
the byte offset into the full table is not. The proof does not certify
device state, floating-point rounding or reduction order.

Maximum absolute differences across all measured variants follow.
The first two rows use every timed trajectory frame replayed outside
timing. The third compares each build with the suite's CPU exact radial
oracle. All passed their accuracy checks.

| Comparison | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: |
| Trial vs baseline | 0 | 6.285e-07 | 3.426e-09 |
| Trial vs fresh search (`skin=0`) | 3.541e-08 | 1.171e-06 | 4.509e-09 |
| Static vs CPU exact | 1.226e-07 | 2.53e-06 | 8.188e-09 |

Four focused tests passed on each host for the guarded variant.
Alongside `tests/backends/cuda/test_cuda_dense_schedule.py`, the trial
compared graph replay after position and graph changes with independent
lookup, deterministic execution and separate repulsion. The first
two-pass RTX test harness inherited deterministic settings and failed
two dispatch assertions. Explicit process settings isolated these
modes. The revised harness passed on B200 (1023683), then the final
four-mode harness passed on both hosts. The experimental dispatch
tests are archived with the trial, outside the runtime test suite.

## Reproduction and limits

Use the same medium exports as the [submission baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-runs.csv).
Generate fixed-cell MgO from cubic rocksalt at 4.21 Å with a 0.01 Å
rattle (seed 13). Initialise velocities at 300 K (seed 31), remove
centre-of-mass motion and integrate with a 1 fs velocity Verlet step
and fresh lists. Replay identical positions and cells in separate
warm processes. Time the assignments and
`compute([atoms], forces=True, stress=True)` with GPU synchronisation
at block boundaries. Discard the initial replay and two untimed blocks.
Use 30 warm frames per block and both process orders four times for
48 timed frames per block. For the B200 repeat and guarded B200 case,
reverse worker startup and use both orders twelve times with 64 timed
frames. List hits and skin widths agreed in every pair.

Run [cuda_mgo.json](../configs/cuda_mgo.json) separately for each
model and build with one thread and fp32 CUDA splines. Use 40 warm calls
then nine samples of 40. Compare each pair with
`python -m bench.suite compare base.json trial.json`. See the
[static results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-basis-location-static.csv) for the 3% gate,
including the 1,000-atom graph control. Profile separately with
`TM_PROFILE=1 TM_DEBUG=1` on 64 calls with cumulative uniform ±0.003 Å
displacements (seed 29). Report the last 32 event medians in the
[gate manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-basis-location-gates.csv). Profiling changes
launch behaviour. Initial RTX profiles cover MPA-0 only.

Memory columns are bytes. Process peak RSS covers each replay worker
through validation and static runs through timing. Torch peaks exclude
native allocations. Device use is a snapshot across processes. Peak
native GPU allocation was unavailable. These are local WSL2 and Slurm
measurements with no other GPU compute processes observed at launch.
Small differences can include clock, system load and process-order effects.

## Source and build provenance

Baskerville jobs 1023666 and 1023675 ran the reverse and two-pass
screens. Job 1023681 repeated the two-pass comparison and ran the
static suite. Job 1023695 ran the guarded variant. The RTX 3060
counterparts were `rtx-loc`, `rtx-loc2`, `rtx-locgate` and `rtx-loc3`.

The [initial manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-basis-location-runs.csv) gives compiled
extension, export, source and patch SHA-256 values. The gate manifest
includes compiler and runtime versions. All trials are uncommitted
patches to the baseline above. The first two replace the fp32
convolution translation unit. The third also rebuilds fp32 radial.
The B200 repeat and the RTX two-pass gate reuse the original two-pass
binaries. The staged build tree alone does not identify a revision.
Baskerville jobs 1023688 and 1023692 failed during build or import and
supply no measurements.

| Guarded trial file or driver | SHA-256 |
| --- | --- |
| `cuda_conv.cu` | `63ca277536c2ee3fcf79dd21a3c103a441d4607a3d2c07d73e3d77953d76f000` |
| `cuda_engine_impl.cuh` | `879ea4e24f803107c989afdc44557ec8be5453b588a2e2bdfd4e19cce4a10263` |
| `cuda_radial.cu` | `f6fe477dbc5a87881a5422ad97466047346489534316f4499b5bb82265ba1dac` |
| `loc3.patch` | `9b14de96f48ded02d073b60fec0b491aa7827ab969e14c57b2ff7853e50db516` |
| `locframes.py` | `99fba698dc8d3291232dfb4344bdcf5d854ec0ec26a17300e42be1857b351df4` |
| `loc_replay.py` | `3e58d226239cd50b4356b6ee2c8c118745912ae98e3c54233556984946b1ebd7` |
| `loc_repeat.py` | `10b184d316c75ea34b468740d7d55b9f2bc8946f5ba81b7fdd28886f352bf9bd` |
| `locpilot.py` | `8e0a46a3825292464a48c89368ca7bb07484b9c6c924bdf2c5c4b8e5abe0bd00` |
| `test_loc3.py` | `f58200546a3191716ab9b319fc240ad72ebd2f758fd431e16bfa11030b081ef1` |
| `suite.py` | `33b049a893947cd9e9da4750592fccb4bde52751701e5f3dd6a42e17429b06fa` |
