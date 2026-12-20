# Native CUDA inference on moving silicon and oxides

19 December 2026. MP-0 medium, fp32 splines, one periodic structure per
call with energy, forces and stress. These are controlled displacement
sequences. They measure warm native calls and exclude integration,
calculator wrappers, model loading and export.

On fixed cells TurboMACE was 1.63–3.31× as fast as Symmetrix 0.3.1.
At 4,095 atoms the silicon vacancy still took 35–44% less time than
the previous TurboMACE revision. The much larger speedups on strained
MgO depend on the moving cell.

## Wall time

Each time is the median of six block means in milliseconds per call.
Savings use the previous TurboMACE time as the denominator. Speedup is
Symmetrix time divided by current TurboMACE time. Reuses count how often
the same automatic neighbour list survived consecutive calls in the last
32 frames of a separate validation pass.

Across both sweeps the current build had the lowest mean time in all
108 matched blocks. Input hashes matched across all three GPUs.

| GPU | System | Atoms | Previous ms | Current ms | Saved | Symmetrix ms | Speedup | Reuses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | Si | 512 | 2.0276 | 0.7616 | 62.4% | 1.9889 | 2.61× | 32/32 |
| RTX 3060 | Si vacancy | 4,095 | 8.5290 | 5.4172 | 36.5% | 17.9117 | 3.31× | 28/32 |
| RTX 3060 | MgO, strained | 1,000 | 4.6336 | 2.2423 | 51.6% | 13.0429 | 5.82× | 32/32 |
| RTX 3060 | SrTiO₃ | 1,080 | 4.2144 | 2.3995 | 43.1% | 7.0093 | 2.92× | 31/32 |
| A100 | Si | 512 | 1.1506 | 0.3385 | 70.6% | 0.5973 | 1.76× | 32/32 |
| A100 | Si vacancy | 4,095 | 2.6027 | 1.6913 | 35.0% | 3.3429 | 1.98× | 28/32 |
| A100 | MgO, strained | 1,000 | 1.9748 | 0.8744 | 55.7% | 12.4050 | 14.19× | 32/32 |
| A100 | SrTiO₃ | 1,080 | 1.6866 | 0.8912 | 47.2% | 1.4524 | 1.63× | 31/32 |
| B200 | Si | 512 | 0.6935 | 0.1485 | 78.6% | 0.2974 | 2.00× | 32/32 |
| B200 | Si vacancy | 4,095 | 1.4030 | 0.7803 | 44.4% | 1.4145 | 1.81× | 28/32 |
| B200 | MgO, strained | 1,000 | 1.0666 | 0.3400 | 68.1% | 9.0942 | 26.75× | 32/32 |
| B200 | SrTiO₃ | 1,080 | 0.9360 | 0.4064 | 56.6% | 0.6713 | 1.65× | 31/32 |

## How much does changing the cell matter?

A second run paired fixed and strained 1,000-atom MgO with the same
random displacements and cell assignment in both cases. Strain scales
both the lattice and the underlying sites. The last two columns show
the change in each implementation's own time.

| GPU | Current ms fixed → strained | Symmetrix ms fixed → strained | Speedup fixed → strained | Current strained / fixed | Symmetrix strained / fixed |
|---|---:|---:|---:|---:|---:|
| RTX 3060 | 2.1554 → 2.2739 | 6.3114 → 13.1780 | 2.93× → 5.80× | 1.05× | 2.09× |
| A100 | 0.7897 → 0.8603 | 1.5617 → 12.3706 | 1.98× → 14.38× | 1.09× | 7.92× |
| B200 | 0.3081 → 0.3406 | 0.6940 → 9.0919 | 2.25× → 26.69× | 1.11× | 13.10× |

The B200 strained result repeated within 1% of the original speedup.
Most of the extra gap came from the increase in Symmetrix call time.
This black-box test cannot identify the internal cause. Use the fixed
column for fixed-cell workloads. Count the repeated strained case once
when summarising across workloads.

## Numerical checks

Maximum absolute component differences across all 62 frames of each
validation pass, both sweeps and all three GPUs. The reference is current
TurboMACE with a fresh search on every frame (`skin=0`). The public
Symmetrix virial was converted to stress using the instantaneous volume.
Forces changed on the first displacement in every run.

| Compared with fresh search | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| Previous TurboMACE | 0 | 8.677e-07 | 2.317e-09 |
| Current TurboMACE | 0 | 8.435e-07 | 2.387e-09 |
| Symmetrix | 1.777e-07 | 6.716e-06 | 4.298e-08 |

These measure fp32 agreement. No independent fp64 oracle ran here.
Both TurboMACE revisions retained the usual full fit and validation.
The stored fp32 table diagnostic reported 1.1e-7 against a requested
1e-7 tolerance. No spline setting was adjusted for timing.

## Reproduction

- Previous (`old`) is `c1b029562f6ca4c048212cc5255846891fa133b4`.
  Current (`new`) is `90ed56034ca841276e27dd110f3661c213f6c67b`.
  The two changed Python files were checked by SHA-256. Each pair used
  the [same extension, MP-0 checkpoint and existing export](cuda-mp0-native-symmetrix.md#reproduction).
  This follow-up adds measurements only. The [3% suite comparison](cuda-mp0-auto.md)
  covers the original engine change on its own matrix.
- Use `model.compute([atoms], forces=True, stress=True)` with default
  skin on CUDA. Copy positions into the structure each step and assign
  the cell for changing cells and both MgO controls. Symmetrix 0.3.1
  (`sym`) used the public experimental float32 `MACEFoundation` evaluator
  with NumPy positions, numbers, cell and periodic flags via
  [compare_native](../compare_native.py). For each host run
  `symmetrix_extract_mace --model mp0.model --atomic-numbers 14 --num-spline-points 1024 --output si.json`.
  Use `8 12` for MgO and `8 22 38` for SrTiO₃. Time the evaluator through
  its host return. Convert the virial only during validation.
- Use one process per arm and one thread per OpenMP and BLAS pool.
  Warm each arm over all 62 frames. Run the six permutations of
  `(old, new, sym)` in Python itertools order, one arm active at a time.
  Each block replays frames 0–29 as warm-ups and times 30–61 with
  `perf_counter_ns` and CUDA synchronization at both boundaries.
  Retain every sample. The RTX 3060 also served the desktop and its
  first previous-build Si block took 8.49 ms per call.
- RTX 3060 ran under WSL2. BlueBEAR A100 jobs were 65123636 and 65123644.
  Baskerville B200 jobs were 1023316 and 1023317. The second job in
  each pair ran the MgO control. Compare arms within each run only.

### Input generation

Use ASE cubic cells, full periodicity and a 0.02 Å rattle with seed 13.
For each case restart NumPy `default_rng(29)`. Each random component
is independent and uniform within the stated bounds. Use
`phase = np.arange(62) * 2 * np.pi / 62`.

- Si uses diamond with a = 5.43 Å repeated 4³ and adds ±0.003 Å per
  frame to the initial positions.
- The vacancy uses 8³ Si cells. Delete atom zero before rattling, draw
  one ±0.10 Å amplitude per coordinate and multiply by sin(phase).
- MgO uses rocksalt with a = 4.21 Å repeated 5³. Multiply the initial
  positions and cell by 1 + 0.002 sin(phase) for strain or 1 for the
  fixed cell. Then add ±0.003 Å to each position component per frame.
- SrTiO₃ uses `bench.suite.perovskite(6, seed=13, rattle=.02)`. Add
  the cumulative sum of ±0.006 Å steps, restarting on each replay.

The [CSV](cuda-mp0-materials.csv) contains the block means, atom-steps/s,
input and binary or JSON SHA-256 values, PyTorch versions and numerical
checks. Each input hash covers int32 atomic numbers, positions and cells
in C order. Peak RSS and PyTorch peak allocation are cumulative within
each process through the timing blocks for that case. PyTorch excludes
direct native allocations. The device snapshot includes the other
resident processes. Isolated peak GPU memory was unavailable.
