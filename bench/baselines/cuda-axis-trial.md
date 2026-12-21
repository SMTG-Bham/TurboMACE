# Axis bounds on dense centred lists

19 December 2026. Rejected for the default path. Compare the
[previous endpoint filter](cuda-compact.md) and the
[public profile](cuda-native-reprofile.md). The [paired data](cuda-axis-trial.csv)
cover native CUDA fp32 splines with forces and stress. Negative change
means a lower wall time.

| GPU, run | MPA-0 jump, µs | OMAT-0 jump, µs | First 64 calls, MPA-0 µs | First 64 calls, OMAT-0 µs |
|---|---:|---:|---:|---:|
| RTX 3060, rtx-box19 | 8856.6 → 8855.5 | 8182.9 → 8133.5 | 9069.8 → 9182.9 | 8566.8 → 8384.5 |
| A100, 65149896 | 1587.7 → 1576.3 | 1566.5 → 1557.5 | 1704.6 → 1752.2 | 1677.7 → 1744.3 |
| B200, 1024001 | 676.4 → 673.7 | 666.4 → 663.9 | 757.3 → 787.9 | 759.1 → 787.5 |

The jump trajectory kept 116,048 of 122,000 directed edges. The
steady-state median fell by 0.01–0.72%. Building and checking the
additional bounds cost more than the saving in five of six 64-call
and 224-call runs. These are separate, single trajectory means and
include the change of list on hit 32. The two B200 224-call means
rose by 5.1 and 3.0 µs. Leave the current radius filter in place.

## Experiment

At the existing centred search, when mean ball radius was at least
0.15 Å, try an axis limit b of half the largest component span plus
0.01 Å, requiring b below 0.15 Å. For fixed orthorhombic cells with
512–1,024 atoms, bound each new component magnitude from below by
`max(abs(v) - 2*b, 0)` for reference component v including its image.
Only drop rows if the sum of squared bounds exceeds the squared
cutoff with an extra 1e-6 Å. Check every component on every frame
as well as the original half-skin rule. Expire on any violation.
Lean 4.24 verified the component inequality and addition of squares
over exact rationals in the trial file `box19.lean`. Floating-point
rounding and the reduction order still require tests. All 79 focused
tests passed on each GPU, including an unsampled atom leaving the box.

## Provenance

Baseline `babc792609b31b3aa9eec86b7ccd05aa390ea210` using the same
staged binaries as the profile. Rebuild just the binding against
the existing CUDA library. The isolated candidate files in the
project handoff have SHA-256 hashes

- `box19.cpp` for `cpp/bindings/module.cpp` `a7f1f1af79652ae95ae4ad831578645ab8a6f329ec936e8be480677b9e657bfa`
- `box19.py` for `python/turbomace/_auto_skin.py` `61a0a956d2673d1b90811d27cf501b28a70b2b89f23540adc3d0df05158e21bb`

Use the [motion gate](cuda-auto-motion.md#reproduce-the-motion-gate)
with seed 13 and 1,000-atom MgO, 64 warm-up calls and nine samples
of 32. All 12 rows passed `python -m bench.suite compare` at 3%.
The gate checks the final frame against CPU exact radial. Separate
32-frame cycles check all frames against fresh CUDA searches.
The CSV reports median wall time, atom-steps/s, peak process RSS
before validation and device-wide snapshots. Torch peaks exclude
native allocations. There is no whole-engine GPU peak measurement.
Separate CUDA event timings use the last five 32-call blocks.
The MPA-0 convolution medians use 32 calls with `TM_PROFILE=1`,
without graph replay. No fitting or validation settings changed.
