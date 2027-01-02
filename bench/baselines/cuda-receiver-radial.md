# CUDA fp32 joint receiver radial derivatives

19 December 2026. Retain the joint receiver change. On a B200 the
default native API took 0.81–1.67% less time on both medium models
from 1,000 through 8,000 atoms. On A100 it took 0.12–0.71% less time.
On an RTX 3060 the 4,096-atom
replays changed by less than 0.3% in either direction. No general
speedup is established for that GPU.

## Scope and revisions

Base `f5a4646a2c2e3f0c4693e4750e5ffb5aa12a933b`, with the runtime
of `0af132ecb8d9d13212236b693b9a78e444e456bf`. The intervening
`5afaf16a5826d7fd8bda5d523e951c96f6dcb762` only records the earlier
cell submission follow-up. The retained candidate replaces
`cpp/src/cuda/cuda_conv.cu` with Git blob
`00624d4a199c7dbb4b290c2c33e2c6cbd6193098` on that base.
Recompile the fp32 CUDA convolution and relink. The baseline extensions
match [the previous run](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-cell-runs.csv). The [run manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-radial-runs.csv)
identifies each exact trial by source, patch and extension SHA-256, with
model and program hashes, host, compiler, packages and driver. The
export file hashes can differ across sites. Compare each build to its
own same-host control with the same file.

The fp32 joint receiver already shares the projection `hp = dot(h, p)`
across paths 1, 4 and 7. Each path contributes a term of the form
`(k * hp + dot(h, v)) * dw`. Accumulate `k * dw` and `v * dw`
separately and multiply by the sender features once per channel. For
the scalar sender accumulate `v * dw` before multiplying by its feature.
[ReceiverRadial.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/ReceiverRadial.lean) checks the
scalar and vector identities over rationals. Inverse spacing and the warp
reduction keep their order. The products and sums within a channel round
differently in fp32. No new buffers, table changes or dispatch thresholds.
Fitting and validation cover all columns as before. Use `TM_RECV_RADIAL=0`
before loading to recover the previous sum.

## Native fixed-cell replay

Wall change is trial / base − 1. Negative is faster. Time is the median
block mean in ms per call. Rates are atom-steps/s and peak host RSS is
in MiB. Wins count shorter trial blocks in the paired order.

| GPU | Model | Atoms | ms base → trial | Change | Rate base → trial | RSS base → trial | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A100 | MPA-0 | 1,000 | 1.61447 → 1.61125 | -0.20% | 619,400 → 620,637 | 1002.1 → 1033.7 | 24/24 |
| A100 | MPA-0 | 1,728 | 2.66212 → 2.65694 | -0.19% | 649,107 → 650,373 | 1002.1 → 1033.7 | 20/24 |
| A100 | MPA-0 | 4,096 | 5.59070 → 5.58396 | -0.12% | 732,646 → 733,529 | 1007.5 → 1012.3 | 4/8 |
| A100 | MPA-0 | 8,000 | 10.58758 → 10.54461 | -0.41% | 755,603 → 758,682 | 1104.4 → 1098.3 | 6/8 |
| A100 | OMAT-0 | 1,000 | 1.60836 → 1.60329 | -0.32% | 621,753 → 623,718 | 1026.7 → 1024.5 | 24/24 |
| A100 | OMAT-0 | 1,728 | 2.63599 → 2.62269 | -0.50% | 655,541 → 658,865 | 1026.7 → 1024.5 | 23/24 |
| A100 | OMAT-0 | 4,096 | 5.58013 → 5.54037 | -0.71% | 734,034 → 739,301 | 1030.0 → 1030.9 | 7/8 |
| A100 | OMAT-0 | 8,000 | 10.55775 → 10.54131 | -0.16% | 757,737 → 758,919 | 1090.1 → 1091.8 | 5/8 |
| B200 | MPA-0 | 1,000 | 0.68401 → 0.67848 | -0.81% | 1,461,971 → 1,473,877 | 1099.7 → 1101.2 | 23/24 |
| B200 | MPA-0 | 1,728 | 1.07710 → 1.06641 | -0.99% | 1,604,303 → 1,620,389 | 1099.7 → 1101.2 | 23/24 |
| B200 | MPA-0 | 4,096 | 2.06622 → 2.03173 | -1.67% | 1,982,363 → 2,016,019 | 1100.4 → 1101.0 | 8/8 |
| B200 | MPA-0 | 8,000 | 3.93430 → 3.87949 | -1.39% | 2,033,397 → 2,062,128 | 1100.4 → 1101.0 | 8/8 |
| B200 | OMAT-0 | 1,000 | 0.67882 → 0.66990 | -1.31% | 1,473,153 → 1,492,765 | 1100.4 → 1098.9 | 22/24 |
| B200 | OMAT-0 | 1,728 | 1.07031 → 1.05985 | -0.98% | 1,614,479 → 1,630,425 | 1100.4 → 1098.9 | 24/24 |
| B200 | OMAT-0 | 4,096 | 2.05106 → 2.02944 | -1.05% | 1,997,015 → 2,018,289 | 1100.5 → 1100.5 | 8/8 |
| B200 | OMAT-0 | 8,000 | 3.92572 → 3.88348 | -1.08% | 2,037,843 → 2,060,007 | 1100.5 → 1100.5 | 8/8 |
| RTX3060 | MPA-0 | 4,096 | 29.97376 → 29.99146 | +0.06% | 136,653 → 136,572 | 981.9 → 1042.3 | 6/8 |
| RTX3060 | MPA-0 | 4,096 | 30.18220 → 30.17699 | -0.02% | 135,709 → 135,733 | 4417.7 → 4417.7 | 19/24 |
| RTX3060 | OMAT-0 | 4,096 | 27.46295 → 27.41279 | -0.18% | 149,146 → 149,419 | 4420.1 → 4420.1 | 8/8 |
| RTX3060 | OMAT-0 | 4,096 | 27.69019 → 27.76844 | +0.28% | 147,922 → 147,506 | 4422.9 → 4422.9 | 6/24 |

The B200 trial won 92 of 96 small and 32 of 32 large paired blocks.
The A100 trial won 91 of 96 small and 22 of 32 large paired blocks.
At 4,096 atoms on A100, MPA-0 won only four of eight paired blocks.
Its 0.12% change alone is weak evidence.
The RTX 3060 uses the ordinary receiver at 1,000 and 1,728 atoms on
these fixtures. The larger test exercises the changed path directly.
Both RTX changes reversed sign in the 24-block repeat. MPA-0 changed
from +0.06% to −0.02%, OMAT-0 from −0.18% to +0.28%. That spread
makes a sub-percent gain or loss uncertain.
See [individual block times and frame hashes](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-radial-replay.csv).

In separate `TM_PROFILE=1 TM_DEBUG=1` runs the B200 receiver fell from
193 to 187 µs at 1,000 atoms and about 323 to 312 µs at 1,728 on both
models. At those sizes the A100 receiver measured
520 → 515 µs and 865.5 → 780 µs for MPA-0,
531 → 527 µs and 869 → 873 µs for OMAT-0.
At 4,096 atoms the RTX 3060 receiver measured
9.171 → 9.198 ms for MPA-0 and 9.147 → 9.094 ms for OMAT-0.
Both builds used the same joint schedule. All
64 candidate calls per profile reported the factored launch.
These are medians of the last 32 CUDA event timings in a 64-call
sequence of cumulative displacements, uniform ±0.003 Å with seed 29.
The register counts in the manifest describe the ordinary receiver only.

## Controls and numerical checks

The [static suite](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-radial-static.csv) covers graph and
end-to-end timings with energy, forces and stress. All eight B200 cases
improved by 0.79–1.27%. A100 changes ranged from -0.56% to +0.91%.
On RTX 3060 the 4,096-atom changes were
+0.55% for MPA-0 and -0.58% for OMAT-0. All 18 comparisons passed
the 3% gate. Three static cases were slower, including OMAT-0 at 512
and 1,000 atoms on A100 and MPA-0 at 4,096 atoms on RTX 3060. We keep
the joint change for the consistent two-model native results on both
cluster GPUs. The largest static slowdown was 0.91%.

BlueBEAR 65133023 supplied the native replays, public comparisons
and tests. A second profile command lacked Python isolation and failed
on import. Job 65133758 repeated both profiles and ran the static suite
with the same verified binaries under isolated Python. The unfinished
profiles from the first allocation are excluded.

Run on an idle GPU in each build and compare separately per model.
Use [cuda_mgo.json](../configs/cuda_mgo.json) on B200 and A100 and
[cuda_mgo_joint.json](../configs/cuda_mgo_joint.json) on RTX 3060.
Use nine samples of 40 calls, with 640 warm-up calls on A100 and 40
on the other GPUs. On A100 change the warmup field in a copy of the
configuration for both builds. GPU process checks were clear at launch.
The suite does not certify whole-host isolation for these CUDA runs.

```sh
python -m bench.suite run --config "$CONFIG" --model "$MODEL" --require-all --output "$TAG.json"
python -m bench.suite compare base.json trial.json --output comparison.json
git show 1d37e3a67:proofs/ReceiverRadial.lean | lean --stdin
python -m pytest -q tests/backends/cuda/test_cuda_sm80_joint.py tests/backends/cuda/test_cuda_dense_schedule.py
```

With `TM_REPEATED_MPA0` and `TM_OMAT_TMACE` set, the A100 passed
all seven focused tests. B200 and RTX 3060 passed five each and
skipped the two SM80 cases. The new tests exercise
small → joint → small graphs and compare with the original sum.
The static suite recorded identical spline errors for each pair.

Maximum absolute errors for the retained version across both models
and all three GPUs are below. The fresh reference rebuilds neighbours with
`skin=0` on the baseline. The suite compares to TurboMACE CPU exact radial evaluation,
which checks backend parity with the same model. Replay errors include the separate public timing run.

| Comparison | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
| --- | ---: | ---: | ---: |
| Trial vs base | 0 | 6.324e-07 | 3.833e-09 |
| Trial vs fresh search | 3.338e-08 | 1.225e-06 | 4.359e-09 |
| Base vs CPU exact | 1.226e-07 | 2.512e-06 | 5.097e-09 |
| Trial vs CPU exact | 1.226e-07 | 2.527e-06 | 8.558e-09 |

Memory columns in the CSVs are bytes. RSS is the process high-water
mark, through the replay checks or before validation in the static suite.
The PyTorch allocator peak excludes native allocations. Whole-device
usage is a snapshot that can include other workers. A whole-device peak
was unavailable. Torch peaks matched in all 18 static comparisons.
In the first RTX MPA-0 replay, peak host RSS increased by 60.4 MiB.
In the repeat the two peaks differed by 16 KiB. A process peak includes
model loading and JIT compilation.

## Replay protocol and public comparison

Use periodic cubic rocksalt MgO at 4.21 Å with 0.01 Å rattle (seed 13).
Generate fixed-cell NVE frames with the base model, fresh searches,
300 K Maxwell–Boltzmann velocities (seed 31), zero centre-of-mass
momentum and 1 fs Velocity Verlet. Give both warmed workers the same
frames. Each step assigns positions and cell and calls
`compute([atoms], forces=True, stress=True)` with default reuse.
Synchronise around timed blocks. Exclude trajectory generation, model
load, fitting, profiling and validation. This measures native Python
inference on moving frames, excluding ASE integration.

Replay once and warm up two full blocks, then discard the first 30 frames
of each block. On A100 and B200 at 1,000 and 1,728 atoms time 64 frames in 24
blocks per build, alternating AB and BA, baseline worker started first.
For 4,096 and 8,000 atoms use 40 frames in eight blocks, trial worker
started first. The smaller RTX screens use 48 frames in eight blocks,
trial worker started first. On RTX repeat the 4,096-atom replays with
24 blocks and start the baseline worker first. The denominator in the
wins column distinguishes these repeats from the eight-block runs.
Compare within each run because regenerated trajectories can differ.
Neighbour hits and skin widths matched within each pair.

Baskerville 1023738 and BlueBEAR 65133023 also timed Symmetrix 0.3.1 via its public
experimental fp32 evaluator with precomputed numbers and periodicity. Use all six
orders twice with 64 timed frames. [Public comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-receiver-radial-public.csv)
reports Symmetrix time divided by trial time. At 1,000 and 1,728 atoms
respectively B200 gave **1.034× and 1.022×** for MPA-0 and **1.038× and
1.034×** for OMAT-0. On A100 the ratios were
**0.987× and 0.967×** for MPA-0 and **0.983× and 0.973×** for OMAT-0.
Those ratios compare complete implementations. The public run includes
a third evaluator, different worker startup order and regenerated frames.
Its A100 baseline-to-trial changes (1.23–2.20% faster) are larger than
in the two-worker replay. Do not pool the two protocols.
Numerical checks here compare TurboMACE builds and the stated oracles.
Symmetrix peak memory was not measured.

## Candidate selection

- Scalar only, B200 jobs 1023726 and 1023728 and local
  `rtx-radfactor`. All eight B200 static medians rose by 0.02–0.40%.
  The 4,096-atom gain disappeared at 8,000 atoms.
- Scalar and vector in both ordinary and joint kernels, jobs 1023732,
  1023733 and 1023735 and local `rtx-radvector`. B200 small replays
  improved by 0.55–0.96%. On RTX 3060 the ordinary receiver improved
  MPA-0 but OMAT-0 took 1.06% and 0.66% longer. The RTX static screen
  reused the scalar control reports. Both screens passed the 3% gate.
- Joint only, jobs 1023738, 65133023 and 65133758, local `rtx-radjoint` and
  `rtx-radjoint-repeat`, is the retained version.
  Ordinary, ordered, deterministic, mixed and fp64 paths keep
  their previous sums. No GPU identifier enters the new condition.
