# Omitted-pair reuse on liquids: other melts, a molten salt, water, sizes and image crossings (#1019)

**Verdict: a no-go for automatic dispatch, and no case for an opt-in.** On unwrapped liquid trajectories, the
#796 sparse check beats the best fixed width by more than the round-to-round noise only for liquid Al at
864 atoms (1.4% fp32, 1.2% fp64), Al 500 in fp64 (1.4%), water (0.4% in both precisions) and Cu 500 in fp64
(0.3%). It loses to the best fixed width for Al 256 (1.9–2.8%), molten NaCl (2.8–4.0%) and Al 500 in fp32 (9.3%). The result depends on
size and precision with no rule that the six systems support. Every replayed frame matched a fresh build.
Positions wrapped into the cell on every frame defeat the check entirely; the automatic width then runs 14–31%
slower than the best fixed width.

## Trajectories

`bench omitted-pairs --liquids` (`bench/omitted_pairs/liquids.py`) writes fixed-cell NVT trajectories.
- **Integration:** ASE Langevin, 1 fs, friction 0.01/fs, seed 64219, fresh MPA-0 medium fp64 forces on CUDA
  (`TurboMACECalculator(skin=0)`).
- **Melting:** each system is melted, then held at its target temperature:
  - Al (fcc at 2.38 g/cm³, 256, 500 and 864 atoms): 3 ps at 2,500 K, then 2 ps at 1,700 K;
  - Cu: 2,800 K, then 1,600 K;
  - NaCl (rocksalt expanded to 1.55 g/cm³): 2,000 K, then 1,150 K;
  - water (125 molecules with random orientations): 400 K, then 300 K.
- **Recorded frames:** 1,064 consecutive frames per system.

The unwrapped set keeps positions as ASE integrates them, which is the default. `--wrap` folds every frame into the
cell, which gives the wrapped set.

| System | Atoms | Target K | Mean K | Density g/cm³ | MSD over 1.063 ps, Å² | Max displacement, Å | Generation, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| al500 | 500 | 1700 | 1704 | 2.378 | 4.61 | 4.96 | 12 |
| al256 | 256 | 1700 | 1697 | 2.378 | 4.50 | 5.99 | 10 |
| al864 | 864 | 1700 | 1710 | 2.378 | 4.71 | 5.34 | 15 |
| cu500 | 500 | 1600 | 1567 | 7.878 | 1.27 | 3.04 | 13 |
| nacl512 | 512 | 1150 | 1147 | 1.549 | 3.09 | 4.88 | 11 |
| water375 | 375 | 300 | 301 | 1.000 | 0.47 | 2.61 | 13 |

## Unwrapped replays (the main result)

Baskerville NCR, Slurm job 1024000, one B200, 8 pinned cores. The engine is main `d18b9766`; the model is MPA-0
medium. The protocol is that of [#796 round 2](b200-sparse-796.md):
- **Replay:** `bench/omitted_pairs/replay.py` replays each trajectory through `TurboMACE.compute` with 40 warm-up
  frames.
- **Timing:** it times the remaining 1,024 frames, including rebuilds, as mean µs per frame. Each round runs every
  arm in a shuffled order and then in reverse, three times. The tables give the median of the six round means.
- **Arms:**
  - `auto`: the automatic width;
  - `trial`: the automatic width with the `Sparse` builder, the omitted-pair check;
  - ten fixed widths from 0.48 to 1.0 Å. The best of these in hindsight is the "tuned" reference.
- **Round noise:** the spread of the six round means relative to their median.
- **Validation:** a separate trial pass compares every frame with `compute(skin=0)`.

| System | Atoms | Precision | Auto µs | Trial µs | Best fixed (Å) µs | Rebuilds auto → trial | Saved vs auto | Saved vs tuned | Round noise (auto, trial) | Frames | Max error E eV/atom, F eV/Å, S eV/Å³ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| al256 | 256 | fp32 | 257.3 | 263.9 | 1. 256.8 | 49 → 51 | -2.53% | -2.76% | 0.4%, 0.6% | 1064 | 4.0e-08, 8.9e-07, 2.1e-09 |
| al256 | 256 | fp64 | 363.1 | 369.4 | 1. 362.6 | 49 → 51 | -1.73% | -1.87% | 0.3%, 0.3% | 1064 | 8.9e-16, 2.2e-15, 1.4e-17 |
| al500 | 500 | fp32 | 374.4 | 407.5 | 1. 372.9 | 52 → 58 | -8.84% | -9.28% | 0.4%, 0.2% | 1064 | 2.1e-08, 8.5e-07, 2.0e-09 |
| al500 | 500 | fp64 | 546.6 | 537.0 | .64 544.4 | 52 → 58 | 1.76% | 1.36% | 0.2%, 0.1% | 1064 | 9.1e-16, 2.7e-15, 6.9e-18 |
| al864 | 864 | fp32 | 560.3 | 516.6 | .64 524.2 | 56 → 63 | 7.80% | 1.44% | 0.2%, 0.1% | 1064 | 1.6e-08, 8.9e-07, 1.4e-09 |
| al864 | 864 | fp64 | 786.5 | 763.7 | .64 772.7 | 56 → 63 | 2.89% | 1.15% | 0.2%, 0.1% | 1064 | 1.1e-15, 2.7e-15, 1.0e-17 |
| cu500 | 500 | fp32 | 431.1 | 428.3 | .8 426.9 | 52 → 36 | 0.65% | -0.32% | 0.3%, 0.2% | 1064 | 2.0e-08, 1.3e-06, 3.2e-09 |
| cu500 | 500 | fp64 | 636.8 | 634.4 | .76 636.6 | 52 → 36 | 0.38% | 0.34% | 0.1%, 0.1% | 1064 | 9.1e-16, 3.6e-15, 6.9e-18 |
| nacl512 | 512 | fp32 | 333.9 | 338.9 | 1. 326.0 | 58 → 52 | -1.50% | -3.95% | 0.3%, 0.4% | 1064 | 2.3e-08, 5.3e-07, 6.2e-10 |
| nacl512 | 512 | fp64 | 451.1 | 455.8 | 1. 443.5 | 58 → 52 | -1.06% | -2.79% | 0.2%, 0.1% | 1064 | 8.9e-16, 1.8e-15, 1.8e-18 |
| water375 | 375 | fp32 | 495.9 | 490.8 | 1. 492.8 | 89 → 79 | 1.03% | 0.42% | 0.2%, 0.3% | 1064 | 2.7e-08, 1.5e-06, 3.2e-09 |
| water375 | 375 | fp64 | 710.2 | 704.5 | 1. 707.5 | 89 → 79 | 0.80% | 0.43% | 0.3%, 0.2% | 1064 | 1.2e-15, 3.1e-15, 6.5e-18 |

- **Beating the tuned width.** By more than the noise, the trial beats it only for Al 864 in both precisions, Al 500
  in fp64, and water (0.4%) and Cu 500 in fp64 (0.3%). The largest gain is 1.44%. #1019's "done when" asks for a
  gain on at least two liquids. Al and water pass narrowly, but the losses elsewhere are larger and depend on size
  and precision.
- **Why it can lose.** With the `Sparse` builder the automatic width stays narrower. The fast motion check fails
  325–430 times per 1,064 frames, against 49–89 rebuilds for auto. The coverage check rescues 246–379 of those
  frames (`saved` in the CSV), and it runs on the host every time.
  - In fp32, a frame is cheap enough that the check costs more than the pairs it saves. Al 500 fp32: auto picks
    1.0 Å, 52 rebuilds and 374 µs; the trial has 58 rebuilds and 408 µs.
  - In fp64 the same replay gains 1.8%.
- **Sizes.** Al 256 loses in both precisions. Al 500 wins only in fp64. Al 864 wins in both.
- **The automatic width** is within 0.4% of the best fixed width for Al 256 and 500, water and Cu 500 in fp64.
  It's 1.0–2.4% slower for Cu 500 in fp32 and NaCl, and 1.8% (fp64) and 6.9% (fp32) slower for Al 864, where
  0.64 Å would be better. The Al 864 gap is a lead for the auto-width schedule. It isn't the omitted-pair check.
- **Correctness.** Over all 12 replays the trial agrees with fresh builds to 4.0e-8 eV/atom, 1.5e-6 eV/Å and
  3.2e-9 eV/Å³ in fp32, and to 1.2e-15 eV/atom, 3.6e-15 eV/Å and 1.4e-17 eV/Å³ in fp64.

## Image crossings: positions wrapped every frame

The same systems, regenerated with `--wrap`. Every atom that crosses a face of the cell jumps by a lattice vector.

| System | Atoms | Precision | Auto µs | Trial µs | Best fixed (Å) µs | Rebuilds auto → trial | Saved vs auto | Saved vs tuned | Round noise (auto, trial) | Frames | Max error E eV/atom, F eV/Å, S eV/Å³ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| al256 | 256 | fp32 | 495.2 | 497.2 | .56 386.1 | 360 → 360 | -0.41% | -28.76% | 0.2%, 0.3% | 1063 | 2.7e-08, 7.7e-07, 2.3e-09 |
| al256 | 256 | fp64 | 601.3 | 603.2 | .56 492.8 | 360 → 360 | -0.33% | -22.42% | 0.2%, 0.3% | 1063 | 8.9e-16, 2.7e-15, 1.0e-17 |
| al500 | 500 | fp32 | 715.9 | 717.7 | .68 549.8 | 452 → 452 | -0.25% | -30.53% | 0.3%, 0.5% | 1063 | 2.5e-08, 8.6e-07, 1.8e-09 |
| al500 | 500 | fp64 | 862.0 | 863.9 | .48 703.2 | 452 → 452 | -0.22% | -22.85% | 0.2%, 0.4% | 1063 | 9.1e-16, 2.2e-15, 6.9e-18 |
| al864 | 864 | fp32 | 957.6 | 959.7 | .48 759.1 | 597 → 597 | -0.21% | -26.42% | 0.2%, 0.2% | 1063 | 2.0e-08, 1.1e-06, 1.1e-09 |
| al864 | 864 | fp64 | 1212.8 | 1215.4 | .48 1013.4 | 597 → 597 | -0.21% | -19.93% | 0.2%, 0.2% | 1063 | 5.3e-16, 3.1e-15, 6.9e-18 |
| cu500 | 500 | fp32 | 657.6 | 660.0 | .48 556.9 | 322 → 322 | -0.37% | -18.52% | 0.1%, 0.4% | 1063 | 2.5e-08, 1.3e-06, 2.5e-09 |
| cu500 | 500 | fp64 | 866.7 | 868.3 | .48 761.4 | 322 → 322 | -0.19% | -14.04% | 0.8%, 0.6% | 1063 | 9.1e-16, 3.6e-15, 6.9e-18 |
| nacl512 | 512 | fp32 | 537.4 | 537.5 | .8 436.5 | 294 → 293 | -0.02% | -23.16% | 0.5%, 0.1% | 1063 | 2.1e-08, 6.1e-07, 6.3e-10 |
| nacl512 | 512 | fp64 | 662.5 | 663.9 | .8 556.6 | 294 → 293 | -0.22% | -19.28% | 0.2%, 0.3% | 1063 | 8.9e-16, 1.8e-15, 1.5e-18 |
| water375 | 375 | fp32 | 903.3 | 903.1 | .60 709.9 | 606 → 603 | 0.03% | -27.22% | 0.2%, 0.3% | 1063 | 2.7e-08, 1.1e-06, 2.7e-09 |
| water375 | 375 | fp64 | 1128.7 | 1128.3 | .60 932.3 | 606 → 603 | 0.03% | -21.03% | 0.2%, 0.2% | 1063 | 1.2e-15, 2.7e-15, 7.4e-18 |

- **Rebuilds.** Every crossing fails the fast motion check and the coverage check alike, so the trial rebuilds as
  often as auto: 294–606 rebuilds per 1,023 timed frames, against 49–89 unwrapped. It saves nothing, and its
  overhead costs up to 0.4%.
- **The automatic width.** It still chooses the width it uses for unwrapped inputs, but almost every rebuild is now
  caused by wrapping, not motion. It runs 14–31% slower than the best fixed width (0.48–0.8 Å). Inputs that a
  caller wraps every step fall outside both the check and the width model. ASE dynamics doesn't wrap by default.
- **Correctness under crossings.** Results agree with fresh builds to 2.7e-8 eV/atom, 1.3e-6 eV/Å (fp32) and
  1.2e-15 eV/atom (fp64). `validate.py` (complete directed image tuples on bounded cells) passed: 1,946 accepted
  and 54 rejected, all matching.

## Can the rebuild rate tell a liquid from a crystal?

Not reliably on its own.
- **Liquids:** at the automatic width the unwrapped liquids rebuild on 4.8–5.7% of frames (Al, Cu, NaCl) and 8.7%
  (water).
- **Crystal:** #796's Si 512 at 300 K rebuilt on 3.0% (31 of 1,024).
- **Overlap:** a factor of 1.6–1.9 between the metals and Si leaves no margin for a hot crystal or a cold liquid.
  The rate also depends on the width and the temperature. Wrapped inputs raise it to 29–59% without any change in
  the physics.

A detector would need a displacement measure that is unbounded for liquids, such as the mean-squared displacement
since the first reference. It would also need to unwrap. Since the check doesn't pay on liquids either, this isn't
worth building.

## Not covered

- **Live MD.** The open question asks about live MD rather than replayed frames. The replays already include
  rebuild costs on real trajectories, and the losses above make a live-MD opt-in unattractive, so this wasn't run.
- **mixed precision and MP-0.** #796 covered both on Al and Si.
- **A100.**

## Reproduction

```sh
python -m bench.omitted_pairs.liquids mpa-0-medium.tmace traj                  # add --wrap for the wrapped set
python bench/omitted_pairs/replay.py mpa-0-medium.tmace fp32 traj/al500.npz     # needs the _omitted extension
```

Data: [b200-liquid-omitted-1019.csv](b200-liquid-omitted-1019.csv). It has one row per trajectory set, system and
precision, with the median time of every arm (µs per frame), rebuilds, saved frames, maximum errors and round noise.
