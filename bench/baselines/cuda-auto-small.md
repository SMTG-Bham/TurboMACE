# Automatic CUDA neighbour reuse at 64–215 atoms

19 December 2026. Keep the portable fp32 spline admission change for existing 6 Å MP-0 and MPA-0 layouts. Timings below cover MPA-0 and OMAT-0 medium. MP-0 also ran in the focused tests. The native API received one structure in a list, with energy, forces and stress requested. These results do not measure ASE, multi-structure batches, loaded-model startup or a comparison with another engine.

## Moving positions

On the paired 300 K trajectories, the median elapsed time fell by **34.35% to 74.03%**. Each row compares identical frames. Rate is atom-steps/s.

| GPU | Model | Atoms | ms per step | Rate | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 64 | 0.8876 → 0.2305 | 72,105 → 277,627 | 74.03% |
| B200 | MPA-0 | 128 | 0.7567 → 0.2555 | 169,153 → 500,990 | 66.24% |
| B200 | MPA-0 | 192 | 0.8063 → 0.3096 | 238,130 → 620,214 | 61.60% |
| B200 | OMAT-0 | 64 | 0.9016 → 0.2450 | 70,985 → 261,205 | 72.82% |
| B200 | OMAT-0 | 128 | 0.7546 → 0.2544 | 169,618 → 503,092 | 66.28% |
| B200 | OMAT-0 | 192 | 0.8084 → 0.3099 | 237,515 → 619,571 | 61.66% |
| A100 | MPA-0 | 64 | 1.4620 → 0.4554 | 43,777 → 140,541 | 68.85% |
| A100 | MPA-0 | 128 | 1.1874 → 0.5191 | 107,800 → 246,558 | 56.28% |
| A100 | MPA-0 | 192 | 1.2671 → 0.6111 | 151,523 → 314,194 | 51.77% |
| A100 | OMAT-0 | 64 | 1.3095 → 0.4206 | 48,875 → 152,148 | 67.88% |
| A100 | OMAT-0 | 128 | 1.1749 → 0.5051 | 108,949 → 253,400 | 57.01% |
| A100 | OMAT-0 | 192 | 1.2636 → 0.6016 | 151,942 → 319,157 | 52.39% |
| RTX3060 | MPA-0 | 64 | 1.4954 → 0.8098 | 42,799 → 79,032 | 45.85% |
| RTX3060 | MPA-0 | 128 | 2.3450 → 1.3417 | 54,584 → 95,399 | 42.78% |
| RTX3060 | MPA-0 | 192 | 2.7663 → 1.8107 | 69,406 → 106,036 | 34.55% |
| RTX3060 | OMAT-0 | 64 | 1.4699 → 0.8268 | 43,539 → 77,403 | 43.75% |
| RTX3060 | OMAT-0 | 128 | 2.3716 → 1.3297 | 53,972 → 96,260 | 43.93% |
| RTX3060 | OMAT-0 | 192 | 2.7164 → 1.7833 | 70,683 → 107,668 | 34.35% |

The [native measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-small-native.csv) include both arms, block samples, paired wins, timing profiles, list hits, memory, frame and model digests and the independent-frame control. On that control savings ranged from -2.33% to 30.05%. Negative savings indicate slower calls. No independent frame reused a list. Use `skin=0` when the inputs are known to be unrelated. At 64 atoms a miss can use the existing packed tight-list submission. It accounts for some of the gains even when there are no hits. At 128 and above, a failed initial probe falls back to the ordinary GPU search.

The motion sample only chooses whether and how widely to pad the next list. Newly admitted calls require less than 0.04 Å of motion per sampled component before the initial padded build. An existing list still needs the checks on all coordinates, atomic numbers, periodic flags and cell. The [Verlet proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) covers the exact distance argument. It makes no claim about fp32 reductions. The spline grid, fitting, validation, stored coefficients and CUDA binary are unchanged.

## Static comparison at 64 atoms

| GPU | Model | Peak RSS MiB | ms per step | Rate | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 976.1 → 982.5 | 0.7948 → 0.1565 | 80,528 → 408,829 | 80.30% |
| B200 | OMAT-0 | 977.7 → 980.2 | 0.7773 → 0.1584 | 82,340 → 403,982 | 79.62% |
| A100 | MPA-0 | 1,012.2 → 1,017.2 | 1.3617 → 0.3392 | 46,999 → 188,696 | 75.09% |
| A100 | OMAT-0 | 1,039.4 → 1,039.8 | 1.3756 → 0.3361 | 46,526 → 190,413 | 75.57% |
| RTX3060 | MPA-0 | 4,445.9 → 4,450.7 | 1.4401 → 0.6859 | 44,443 → 93,306 | 52.37% |
| RTX3060 | OMAT-0 | 4,473.1 → 4,470.1 | 1.3637 → 0.6574 | 46,931 → 97,346 | 51.79% |

All six `python -m bench.suite compare` runs passed the 3% threshold with the [matched configuration](../configs/cuda_auto_small.json). Both arms passed CPU exact-radial parity. The [gate results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-small-gate.csv) include sample times, fixture, program and extension digests, per-output errors and memory. RSS is the worker high-water mark through timing, before the CPU oracle. The moving-frame process shares a peak across arms. Torch allocator peaks exclude native allocations. Device-wide snapshots are not peaks.

Maximum absolute differences in eV/atom, eV/Å and eV/Å³, respectively

- Moving and independent frames against the prior default, 1.527e-07 / 1.753e-06 / 1.932e-08.
- The same frames against a fresh `skin=0` evaluation, 1.527e-07 / 1.805e-06 / 1.971e-08.
- Static trial against CPU exact radial, 1.552e-07 / 1.423e-06 / 1.954e-08.

## Reproduction and provenance

- Parent `1c68ae5ee445e50594f53dca63309fa5618ccc3e`. The benchmark tree starts at `1c68ae5ee445e50594f53dca63309fa5618ccc3e` with only the measured `python/turbomace/_auto_skin.py` replacements. Source SHA-256 goes from `01f8ea69f45dfc16b89a030e40529b9b4ad4389fe2a8b5edc55bea01de3eab97` to `6508334c18a4bfe15e357592c72d2aaacd01313b16e834f9503aedb97634da94`. The parent may also include docs and tests. Cluster runs used isolated packages. The commit field alone does not identify a staged variant.
- Jobs 65135839 on BlueBEAR A100 and 1023801 on Baskerville B200. RTX 3060 used WSL and runs `rtx-six` and `rtx-final6` on the same host. The desktop moving-frame screen predates the bare-call guard and records its exact source hashes. A one-item sequence takes the same decisions in both screens. The final static comparison and 33 focused CUDA cases per device cover the guarded policy. The guard preserves the earlier bare SM100 policy.
- The native driver uses cubic MgO at 4.21 Å with 0.01 Å rattle (seed 13), 64, 128 and 192 atoms. Velocity Verlet at 1 fs starts with Maxwell–Boltzmann velocities (seed 31), removing centre-of-mass momentum. A fresh search generates each frame. Control frames use independent uniform offsets up to 0.12 Å per coordinate (seed 29). Reset the list and probe per block, warm on 32 frames, then time the next 32 with synchronisation. Discard a preliminary block per arm. Alternate AB/BA for 8 blocks per arm. Profile 32 calls separately with cProfile.
- Run `python -m bench.suite run --config bench/configs/cuda_auto_small.json --model MODEL.tmace --require-all --output REPORT.json` on each build with the same export and one thread. Use 32 warm-ups and 9 samples of 32 calls. Run [`lean proofs/Verlet.lean`](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) and `python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py -k portable` with all three checkpoint variables set.
