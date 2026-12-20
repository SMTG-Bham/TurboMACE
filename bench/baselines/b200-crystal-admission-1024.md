# Which decimal-lattice crystals and workflow frames the exact CUDA crystal path accepts (#1024, from #788)

The #1024 entry is: "Measure compression on decimal lattice constants with unequal floating-point edge vectors.
Check how often real workflows satisfy the unchanged-geometry rule." The path is `_crystal.try_crystal`, from
[b200-crystal-788](b200-crystal-788-2026-12-15.md).

**Results.**
- **Decimal lattice constants are not the problem.** Every direct ASE repeat was accepted:
  - five Si and three Al constants with up to six decimals;
  - unequal repeat counts;
  - an orthorhombic cell with three different decimal edges;
  - a skew Si primitive cell;
  - a unit cell read from POSCAR and then repeated.
  A warm 4,096-atom call then takes 0.33 ms instead of 2.2 ms (fp64).
- **What defeats it is how the supercell was made.**
  - The same supercell written and read back (extxyz, POSCAR or CIF) is rejected. So are `set_cell(...,
    scale_atoms=True)`, `make_supercell` and an fcc primitive cell. Positions differ from the repeat by at most
    7e-15 Å.
  - An fcc primitive cell has unit vectors below the 2.5 Å floor (Al: 2.02 Å).
- **Workflows rarely reach it.**
  - Through `model.compute`, an EOS scan, homogeneous strains, finite-displacement phonons and rattled frames
    are never accepted. A cell relaxation is accepted only on its first, perfect frame.
  - EOS and strain frames are accepted (7/8 and 13/13) only when the exact unscaled repeat is evaluated first.
  - **Through the ASE calculator the check never runs.** The calculator calls `compute` only above 262,144
    atoms, and the crystal path stops at 131,072.
- **Rejections are not free.**
  - A static structure that is rejected only at full verification (a file round trip, a scaled cell) costs
    +0.73 ms per warm call at 4,096 atoms (+34% fp64, +64% mixed). At 32,768 atoms it is +2.5 ms (+16%, +33%).
  - Rattled inputs are rejected by the early probe for 0.03–0.05 ms.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200, 8 pinned cores and no other GPU work.
- **Software and model:** engine main `d18b9766`, MPA-0 medium in fp64 and mixed.
- **Driver:** `python -m bench.crystal_admission`. It wraps `_crystal.try_crystal` to count attempts and
  acceptances. "Check on" and "off" mean `TM_CRYSTAL_AUTO` unset and `0`.
- **Build study:** a fresh model per arm, the first call, then the median of five warm calls on the same structure.
- **Workflow study:** two resident models, one per arm, see the frames in order. The totals include each model's
  first call.
- **Reject study:** two rounds in AB/BA order, six warm-up calls, the median of 40.
- **Accuracy:** every accepted call matched the check-off result. In fp64 the largest differences were
  3.6e-15 eV/atom and 1.3e-13 eV/Å. In mixed they were 3.8e-07 eV/atom and 4.9e-07 eV/Å, from summation
  order. Data: [b200-crystal-admission-1024.json](b200-crystal-admission-1024.json).

## Construction routes

| Construction | Atoms | Accepted | First call ms, check on → off (fp64) | Warm call ms, on → off (fp64) | Warm call ms, on → off (mixed) |
|---|---:|---|---:|---:|---:|
| Si a=5.43 cubic×8 | 4,096 | yes | 38.6 → 37.0 | 0.35 → 2.19 | 0.31 → 1.15 |
| Si a=5.431 cubic×8 | 4,096 | yes | 32.7 → 36.6 | 0.32 → 2.18 | 0.31 → 1.14 |
| Si a=5.4307 cubic×8 | 4,096 | yes | 32.5 → 36.3 | 0.33 → 2.17 | 0.30 → 1.15 |
| Si a=5.43095 cubic×8 | 4,096 | yes | 31.9 → 36.8 | 0.33 → 2.19 | 0.30 → 1.15 |
| Si a=5.468728 cubic×8 | 4,096 | yes | 31.8 → 36.2 | 0.34 → 2.18 | 0.31 → 1.15 |
| Al a=4.05 cubic×11 | 5,324 | yes | 32.1 → 37.6 | 0.33 → 3.08 | 0.31 → 1.58 |
| Al a=4.0496 cubic×11 | 5,324 | yes | 33.1 → 36.5 | 0.33 → 3.07 | 0.30 → 1.58 |
| Al a=4.04958 cubic×11 | 5,324 | yes | 32.5 → 36.5 | 0.34 → 3.05 | 0.32 → 1.58 |
| Si a=5.431 cubic×(8,8,10) | 5,120 | yes | 32.0 → 36.3 | 0.33 → 2.70 | 0.31 → 1.40 |
| Si a=5.431 cubic×(8,10,12) | 7,680 | yes | 32.2 → 37.3 | 0.36 → 3.91 | 0.31 → 1.99 |
| Si orthorhombic 5.431/5.4311/5.4313 ×8 | 4,096 | yes | 31.8 → 35.6 | 0.33 → 2.17 | 0.30 → 1.15 |
| Si primitive a=5.431 ×16 | 8,192 | yes | 32.3 → 37.7 | 0.36 → 4.12 | 0.33 → 2.11 |
| Al primitive a=4.0496 ×16 | 4,096 | **no** | 37.3 → 35.4 | 3.07 → 2.36 | 1.99 → 1.25 |
| Si make_supercell(conventional×8) | 4,096 | **no** | 34.5 → 36.6 | 2.23 → 2.18 | 1.21 → 1.15 |
| Si a=5.431 cubic×8 via extxyz | 4,096 | **no** | 36.6 → 36.1 | 2.95 → 2.17 | 1.94 → 1.15 |
| Si a=5.431 cubic×8 via vasp | 4,096 | **no** | 37.8 → 36.0 | 2.97 → 2.17 | 1.94 → 1.15 |
| Si a=5.431 cubic×8 via cif | 4,096 | **no** | 36.5 → 36.2 | 2.93 → 2.17 | 1.93 → 1.14 |
| Si unit via vasp, then ×8 | 4,096 | yes | 32.5 → 35.9 | 0.35 → 2.18 | 0.31 → 1.15 |
| Si a=5.431 cubic×8, set_cell(x1.01, scale_atoms) | 4,096 | **no** | 36.2 → 37.7 | 2.93 → 2.18 | 1.95 → 1.14 |

- **Accepted cases.** Decimal constants (5.43, 5.431, 5.4307, 5.43095, 5.468728; Al 4.05, 4.0496, 4.04958),
  unequal edges and unequal repeat counts all pass. The ASE repeat is exact by construction:
  `positions + (m0, m1, m2) @ cell`.
- **The one-ulp rescue doesn't apply.** It covers a cell edge divided by the repeat count. In the rejected round
  trips the cell is bitwise unchanged and only positions differ.
- **Rejected cases:**
  - *File round trips* rebuild positions as fractional coordinates times the cell. They agree with the repeat to
    7e-15 Å but not bitwise.
  - *`set_cell(scale_atoms=True)`* does the same. So the 1.01 scan and every EOS or strain frame built this way
    miss, even at a scale of exactly 1.
  - *`make_supercell`* orders atoms differently from `atoms * reps`. The layout test rejects it cheaply
    (+0.05 ms).
  - *The fcc primitive cell* fails the 2.5 Å floor on the smallest singular value of the unit cell, a/2 = 2.02 Å.
    The Si primitive cell (2.72 Å) passes.

## Workflows

| Workflow (Si 4,096 atoms) | Calls | Accepted (fp64 and mixed) | Total ms, check on → off (fp64) | Total ms, on → off (mixed) | Checks reached through the ASE calculator |
|---|---:|---|---:|---:|---:|
| eos (7 volumes) | 7 | 0 (`.......`) | 61.6 → 54.8 | 63.6 → 55.8 | 0 |
| eos after the unscaled repeat (1 + 7) | 8 | 7 (`xxxx.xxx`) | 51.8 → 60.0 | 51.7 → 56.3 | 0 |
| strain (12 frames) | 12 | 0 (`............`) | 82.4 → 72.6 | 76.2 → 65.7 | 0 |
| strain after the unstrained repeat (1 + 12) | 13 | 13 (`xxxxxxxxxxxxx`) | 39.8 → 75.6 | 46.6 → 68.1 | 0 |
| relax | 13 | 1 (`x............`) | 77.0 → 64.5 | 58.7 → 57.1 | 0 |
| phonon (6 displacements) | 6 | 0 (`......`) | 49.1 → 48.5 | 50.7 → 49.5 | 0 |
| rattled frame | 3 | 0 (`...`) | 42.2 → 42.4 | 45.9 → 45.6 | 0 |
| static repeat (8 calls) | 8 | 8 (`xxxxxxxx`) | 35.9 → 51.9 | 42.2 → 51.8 | 0 |
| unit-cell relax then ×8 | 3 | 3 (`xxx`) | 34.1 → 40.9 | 40.6 → 46.0 | 0 |

- **EOS and strain frames on their own.** They come from `set_cell(..., scale_atoms=True)` and are never accepted,
  even though each is an exact repeat up to rounding. No frame is bitwise exact, not even the scale-1.00 one, so
  no reference is certified and the affine rescue (`_affine`) has nothing to map from.
- **After the exact repeat.** Once the unscaled repeat has been evaluated, the affine rescue accepts 7 of 8 EOS
  frames and all 13 strain frames, saving 14% and 47% of the fp64 total. The miss is the scale-1.00 frame. Its
  cell equals the reference, so `_motif` skips `_affine` and the rebuilt positions fail the exact repeat test.
- **A one-off.** In one fp64 run the first EOS-after-base pass took 196.5 ms against 60.3, a one-off (likely a
  first-use compile). Two reruns and the recorded one give 51.3–51.8 ms.
- **Relaxation.** A FIRE `FrechetCellFilter` relaxation of the perfect crystal under 1.6 GPa is accepted on the
  first frame only.
- **Phonon displacements and rattled frames** are rejected, as designed.
- **Accepted workflows** are the static repeat and a unit cell relaxed through ASE and then repeated. They save
  31% and 17% of the total in fp64.
- **The ASE calculator.** Every frame was also evaluated through `TurboMACECalculator`, and the check ran 0
  times. The calculator takes its skin path, or `_compute_built`, unless `len(atoms)` exceeds 262,144
  (`_PACKED_IO_MAX_ATOMS`). The crystal path admits at most 131,072 atoms, so ASE users never reach it.

## Cost of a rejection on static structures

| Static structure | Atoms | Precision | Check off ms | Check on ms | Extra per call |
|---|---:|---|---:|---:|---:|
| extxyz round trip | 4,096 | fp64 | 2.153 | 2.882 | +0.729 ms (+33.8%) |
| set_cell(x1.01, scale_atoms) | 4,096 | fp64 | 2.165 | 2.900 | +0.735 ms (+33.9%) |
| rattled 0.01 | 4,096 | fp64 | 2.322 | 2.352 | +0.030 ms (+1.3%) |
| extxyz round trip | 32,768 | fp64 | 15.830 | 18.343 | +2.513 ms (+15.9%) |
| set_cell(x1.01, scale_atoms) | 32,768 | fp64 | 15.906 | 18.541 | +2.635 ms (+16.6%) |
| rattled 0.01 | 32,768 | fp64 | 17.099 | 17.140 | +0.041 ms (+0.2%) |
| extxyz round trip | 4,096 | mixed | 1.128 | 1.852 | +0.724 ms (+64.1%) |
| set_cell(x1.01, scale_atoms) | 4,096 | mixed | 1.129 | 1.856 | +0.727 ms (+64.3%) |
| rattled 0.01 | 4,096 | mixed | 1.179 | 1.207 | +0.028 ms (+2.4%) |
| extxyz round trip | 32,768 | mixed | 7.624 | 10.171 | +2.548 ms (+33.4%) |
| set_cell(x1.01, scale_atoms) | 32,768 | mixed | 7.624 | 10.207 | +2.583 ms (+33.9%) |
| rattled 0.01 | 32,768 | mixed | 8.058 | 8.113 | +0.054 ms (+0.7%) |

`cProfile` on the 4,096-atom round trip puts 0.6 ms per call in `_motif`:
- The stored mismatch site deviates by under 1e-12 Å, so the probe (`> 1e-12`) doesn't reject it.
- The full verification then runs again for three candidate layouts on every call.

This affects only repeated calls on the same near-exact structure: single points, benchmarks, or a static cell
evaluated many times. Moving inputs are unaffected.

A remembered rejection would remove it. It would hold a copy of positions, cell, numbers and pbc, keyed on the
current reference, taken only when full verification ran. A bitwise match would then return at once.
`TM_CRYSTAL_AUTO=0` is the workaround today.

PR #1037 implements that remembered rejection. With it, the same study gives:
- +0.9% to +2.0% in fp64 and +1.6% to +3.2% in mixed;
- unchanged rattled rows;
- identical acceptance in every build and workflow case.

## What would raise the hit rate

- **Making the crystal path reachable from `TurboMACECalculator`** for 4,096–131,072 atoms. This is the largest
  lever, since ASE is the common entry point.
- **Accepting fractional-coordinate rebuilds** (file I/O, `scale_atoms`). This would need a tolerance on positions,
  which the path deliberately refuses ("Never round or apply a tolerance to a position"). Rebuilding the reference
  from a certified unit is the exact alternative.
- **Evaluating the exact, unstrained repeat first.** EOS and strain scans then hit. Treating an unchanged cell
  like any other affine image (identity F) would also catch the scale-1.00 frame.

## Reproduction

```sh
python -m bench.crystal_admission $TM_REPEATED_MPA0 --precision fp64 mixed --output admission.json
python -m bench.crystal_admission $TM_REPEATED_MPA0 --precision fp64 mixed --study reject --output reject.json
```
