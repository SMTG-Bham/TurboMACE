# Automatic CUDA neighbour reuse at 13,825–17,576 atoms

19 December 2026. Keep the portable fp32 spline admission change for existing 6 Å MP-0 and MPA-0 layouts. Timings below cover MPA-0 and OMAT-0 medium. MP-0 also ran in the focused tests. The native API received one structure in a list, with energy, forces and stress requested. These results do not measure ASE, multi-structure batches, loaded-model startup or a comparison with another engine.

## Moving positions

On the paired 300 K trajectories, the median elapsed time fell by **13.36% to 26.83%**. Each row compares identical frames. Rate is atom-steps/s.

| GPU | Model | Atoms | ms per step | Rate | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 14976 | 9.1219 → 6.6790 | 1,641,772 → 2,242,240 | 26.78% |
| B200 | OMAT-0 | 14976 | 9.1154 → 6.6695 | 1,642,933 → 2,245,436 | 26.83% |
| A100 | MPA-0 | 14976 | 21.8089 → 18.8948 | 686,693 → 792,600 | 13.36% |
| A100 | OMAT-0 | 14976 | 21.8181 → 18.8099 | 686,404 → 796,178 | 13.79% |
| RTX3060 | MPA-0 | 14976 | 135.4253 → 112.3495 | 110,585 → 133,298 | 17.04% |
| RTX3060 | OMAT-0 | 14976 | 125.9065 → 103.1561 | 118,945 → 145,178 | 18.07% |

The [native measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-large-native.csv) include both arms, block samples, paired wins, timing profiles, list hits, memory, frame and model digests and the independent-frame control. On that control savings ranged from -0.31% to 0.03%. Negative savings indicate slower calls. No independent frame reused a list. Use `skin=0` when the inputs are known to be unrelated. The upper limit corresponds to the largest repeated cell in this trial. It is a measured bound, not a device-memory guarantee. A failed padded allocation clears the automatic list and probe before the tight retry. The test injects a CUDA OOM. It does not exhaust device memory.

The motion sample only chooses whether and how widely to pad the next list. Newly admitted calls require less than 0.04 Å of motion per sampled component before the initial padded build. An existing list still needs the checks on all coordinates, atomic numbers, periodic flags and cell. The [Verlet proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) covers the exact distance argument. It makes no claim about fp32 reductions. The spline grid, fitting, validation, stored coefficients and CUDA binary are unchanged.

## Static comparison at 17,576 atoms

| GPU | Model | Peak RSS MiB | ms per step | Rate | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 1,070.7 → 1,071.8 | 10.2293 → 7.0577 | 1,718,193 → 2,490,336 | 31.01% |
| B200 | OMAT-0 | 1,068.5 → 1,067.9 | 10.1849 → 7.0310 | 1,725,692 → 2,499,771 | 30.97% |
| A100 | MPA-0 | 1,249.2 → 1,245.6 | 24.7477 → 20.8856 | 710,206 → 841,537 | 15.61% |
| A100 | OMAT-0 | 1,245.1 → 1,248.6 | 25.6375 → 21.1079 | 685,559 → 832,675 | 17.67% |
| RTX3060 | MPA-0 | 4,534.1 → 4,531.3 | 125.4023 → 93.9741 | 140,157 → 187,030 | 25.06% |
| RTX3060 | OMAT-0 | 4,555.9 → 4,555.2 | 122.3061 → 89.8811 | 143,705 → 195,547 | 26.51% |

All six `python -m bench.suite compare` runs passed the 3% threshold with the [matched configuration](../configs/cuda_auto_large.json). Both arms passed CPU exact-radial parity. The [gate results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-auto-large-gate.csv) include sample times, fixture, program and extension digests, per-output errors and memory. RSS is the worker high-water mark through timing, before the CPU oracle. The moving-frame process shares a peak across arms. Torch allocator peaks exclude native allocations. Device-wide snapshots are not peaks.

Maximum absolute differences in eV/atom, eV/Å and eV/Å³, respectively

- Moving and independent frames against the prior default, 9.274e-09 / 1.135e-06 / 1.02e-09.
- The same frames against a fresh `skin=0` evaluation, 9.274e-09 / 1.179e-06 / 9.871e-10.
- Static trial against CPU exact radial, 1.071e-07 / 2.723e-06 / 3.233e-09.

## Reproduction and provenance

- Parent `e1ace51f4c617e6e9c2422322b6f4a255f1ea5fe`. The benchmark tree starts at `1c68ae5ee445e50594f53dca63309fa5618ccc3e` with only the measured `python/turbomace/_auto_skin.py` replacements. Source SHA-256 goes from `6508334c18a4bfe15e357592c72d2aaacd01313b16e834f9503aedb97634da94` to `072c4828e94446ba6acb460bdb753929c60558d18d834ca1b11c54db6335ce1c`. The parent may also include docs and tests. Cluster runs used isolated packages. The commit field alone does not identify a staged variant.
- Jobs 65135839 on BlueBEAR A100 and 1023801 on Baskerville B200. RTX 3060 used WSL and runs `rtx-six` and `rtx-final6` on the same host. The desktop moving-frame screen predates the bare-call guard and records its exact source hashes. A one-item sequence takes the same decisions in both screens. The final static comparison and 36 focused CUDA cases per device cover the guarded policy. The guard preserves the earlier bare SM100 policy.
- The native driver uses cubic MgO at 4.21 Å with 0.01 Å rattle (seed 13), 14,976 atoms. Velocity Verlet at 1 fs starts with Maxwell–Boltzmann velocities (seed 31), removing centre-of-mass momentum. A fresh search generates each frame. Control frames use independent uniform offsets up to 0.12 Å per coordinate (seed 29). Reset the list and probe per block, warm on 32 frames, then time the next 32 with synchronisation. Discard a preliminary block per arm. Alternate AB/BA for 4 blocks per arm. Profile 32 calls separately with cProfile.
- Run `python -m bench.suite run --config bench/configs/cuda_auto_large.json --model MODEL.tmace --require-all --output REPORT.json` on each build with the same export and one thread. Use 32 warm-ups and 5 samples of 32 calls. Run [`lean proofs/Verlet.lean`](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) and `python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py -k portable` with all three checkpoint variables set.
