# Crystal-path verification on long sequences of internal and homogeneous motion (#1025, from #877)

The #1025 entry is: "Measure verification overhead on longer sequences of combined internal and homogeneous motion,
including transitions between motifs (#877)." The crystal path is the one in
[b200-crystal-admission-1024](b200-crystal-admission-1024.md).

**Results.**
- **Every frame of every sequence is accepted**, and the path stays 1.6–12× faster per frame than `TM_CRYSTAL_AUTO=0`.
  The smallest gain is mixed precision under strain: 1.26 → 0.77 ms.
- **Internal motion alone** is cheap. The prepared plan matches each frame in 0.10 ms and never rebuilds the
  topology: 0.42 ms per frame against 2.37 ms (fp64).
- **Homogeneous strain, alone or with internal motion, loses the prepared plan after the first frame.** Every
  frame then re-runs the full `_motif` test (0.36 ms) and a cached topology check (0.04 ms). Verification becomes
  about half of each 0.80 ms frame.
- **Alternating between two motifs every frame** rebuilds the basis graph on each switch (0.31 ms), because
  `_basis_graph` keeps one basis. Alternating every 8 frames costs 0.06 ms per frame on average.

## Protocol

- **Hardware:** Baskerville NCR, Slurm job 1024000: one NVIDIA B200, 8 pinned cores and no other GPU work.
- **Software and model:** engine main `d18b9766`, MPA-0 medium in fp64 and mixed.
- **Driver:** `python -m bench.crystal_admission --study sequence`.
- **Frames:** each is an exact ASE repeat `unit_t * (8, 8, 8)` of an 8-atom Si unit (a = 5.431 Å):
  - *internal:* every site moves by 0.05 Å · sin(2πt/50 + site) along a fixed random direction;
  - *strain:* `set_cell(..., scale_atoms=True)` by diag(1 + e, 1 − e/2, 1 + e/3), e = 0.5% · sin(2πt/70);
  - *both:* the two combined.
- **Motif transitions:** alternate between that 4,096-atom diamond repeat and an 8,192-atom repeat of the
  primitive cell (16³), switching every frame or every 8 frames.
- **Timing:** each arm uses one warmed model. The host time inside `_PreparedCell.match`, `_motif` and
  `_basis_graph` is accumulated per frame. Data: [b200-crystal-sequences-1025.json](b200-crystal-sequences-1025.json).

## Per-frame cost

| Sequence (200 frames) | Precision | Accepted | Median frame ms, check off → on | Total ms, off → on | `match` ms/frame | `_motif` ms/frame (calls) | `_basis_graph` ms/frame (calls) | Verification share of an accepted frame |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| internal motion (4,096 atoms) | fp64 | 200 | 2.37 → 0.42 | 519 → 85 | 0.097 | 0.000 (0) | 0.000 (0) | 23% |
| homogeneous strain (4,096 atoms) | fp64 | 200 | 2.39 → 0.80 | 476 → 160 | 0.010 | 0.364 (199) | 0.040 (199) | 52% |
| internal + strain (4,096 atoms) | fp64 | 200 | 2.46 → 0.80 | 528 → 160 | 0.002 | 0.370 (199) | 0.040 (199) | 51% |
| alternate two motifs every 1 (4,096 ↔ 8,192 atoms) | fp64 | 200 | 5.96 → 1.30 | 1009 → 257 | 0.002 | 0.194 (199) | 0.312 (199) | 39% |
| alternate two motifs every 8 (4,096 ↔ 8,192 atoms) | fp64 | 200 | 4.06 → 0.34 | 703 → 97 | 0.029 | 0.024 (24) | 0.038 (24) | 27% |
| internal motion (4,096 atoms) | mixed | 200 | 1.25 → 0.38 | 287 → 77 | 0.090 | 0.000 (0) | 0.000 (0) | 24% |
| homogeneous strain (4,096 atoms) | mixed | 200 | 1.26 → 0.77 | 252 → 155 | 0.010 | 0.362 (199) | 0.043 (199) | 54% |
| internal + strain (4,096 atoms) | mixed | 200 | 1.34 → 0.77 | 301 → 153 | 0.002 | 0.365 (199) | 0.040 (199) | 53% |
| alternate two motifs every 1 (4,096 ↔ 8,192 atoms) | mixed | 200 | 3.52 → 1.24 | 696 → 247 | 0.002 | 0.195 (199) | 0.309 (199) | 41% |
| alternate two motifs every 8 (4,096 ↔ 8,192 atoms) | mixed | 200 | 2.09 → 0.31 | 398 → 88 | 0.029 | 0.023 (24) | 0.038 (24) | 29% |

"Verification share" is the sum of the three host columns divided by the median accepted frame. It is an upper
bound, since the columns are means.

## Where the time goes

- **Internal motion.** `_PreparedCell.match` checks the frame against the reference offsets with the cell
  unchanged, and certifies a topology reuse from the motion bound. One exact comparison of the 4,096 × 3 array
  per frame is all it costs.
- **Strain.** `match` tries `_affine` against the reference and fails on these frames, which are rebuilt through
  fractional coordinates. `_motif` then certifies the frame as a new exact repeat. Its `_affine` attempt fails
  first, then `_verified_unit` succeeds.
  - `try_crystal` keeps a prepared plan only when the frame equals the basis build geometry. So after a
    re-certification no plan is kept, and the next frame repeats the full test.
  - `_basis_graph` reuses the cached topology, after a 0.04 ms bound check.
- **Two motifs.** Each switch changes the atom count and basis. `_basis_graph` holds one entry, so every switch
  rebuilds and uploads the 8-atom or 2-atom topology (0.31 ms). `_motif` re-certifies the frame (0.19 ms).

## What would reduce it

- **Let `match` accept a changed cell when the frame is an exact repeat of its own basis** under the new unit cell,
  instead of requiring an exact affine image of the reference. The unchanged-cell branch already makes the same
  check against the reference offsets. The prepared plan would then also need to survive re-certification. Strain
  sequences would pay about the internal-motion cost (0.1 ms) instead of 0.40 ms, and frames would drop towards
  0.42 ms.
- **A two-entry basis cache** for alternating motifs would remove the 0.31 ms rebuild per switch.
- Both are library changes that this study only motivates. Neither affects results, because every path
  re-certifies geometry exactly.

## Moving defects and alternating surfaces

This is the companion entry: "Measure symmetry overhead when the defect moves from site to site and when a
trajectory alternates between different surface structures (#877)."

- **Vacancy:** a vacancy in Si 16³ (32,767 atoms) hops to a new random site every k calls, over 64 calls. This
  exercises the static-defect path (`try_subset`, 24,576–131,072 atoms).
- **Slabs:** two Si slabs, (12, 8, 8) and (12, 8, 6) conventional cells with z non-periodic, alternate every 1 or 8
  frames, over 128 frames. These go through the exact crystal path.
- **Timing:** one warmed model per arm, with `TM_CRYSTAL_AUTO=0` as the control. `--study defect`.

| Sequence | Atoms | Precision | Calls accepted | Median call ms, check off → on | Total ms, off → on | Change in total |
|---|---:|---|---:|---:|---:|---:|
| vacancy hopping every 1 calls (64 calls) | 32,767 | fp64 | 0 / 64 | 19.81 → 19.54 | 1290 → 1274 | -1.3% |
| vacancy hopping every 4 calls (64 calls) | 32,767 | fp64 | 5 / 64 | 16.08 → 16.17 | 1153 → 1127 | -2.3% |
| vacancy hopping every 16 calls (64 calls) | 32,767 | fp64 | 50 / 64 | 15.93 → 3.96 | 1047 → 469 | -55.2% |
| vacancy hopping every 64 calls (64 calls) | 32,767 | fp64 | 61 / 64 | 15.96 → 3.94 | 1026 → 298 | -71.0% |
| alternate two slabs every 1 (128 frames) | 6,144 / 4,608 | fp64 | 64 / 128 | 4.60 → 3.49 | 632 → 360 | -43.0% |
| alternate two slabs every 8 (128 frames) | 6,144 / 4,608 | fp64 | 64 / 128 | 3.08 → 3.35 | 401 → 312 | -22.3% |
| vacancy hopping every 1 calls (64 calls) | 32,767 | mixed | 0 / 64 | 11.12 → 11.13 | 736 → 735 | -0.1% |
| vacancy hopping every 4 calls (64 calls) | 32,767 | mixed | 5 / 64 | 7.70 → 7.87 | 613 → 626 | +2.1% |
| vacancy hopping every 16 calls (64 calls) | 32,767 | mixed | 50 / 64 | 7.67 → 2.35 | 517 → 277 | -46.5% |
| vacancy hopping every 64 calls (64 calls) | 32,767 | mixed | 61 / 64 | 7.66 → 2.32 | 494 → 175 | -64.6% |
| alternate two slabs every 1 (128 frames) | 6,144 / 4,608 | mixed | 64 / 128 | 3.41 → 2.62 | 462 → 261 | -43.5% |
| alternate two slabs every 8 (128 frames) | 6,144 / 4,608 | mixed | 64 / 128 | 1.57 → 1.84 | 233 → 158 | -32.4% |

- **A moving vacancy costs nothing extra and gains only when it stays put.**
  - After each hop the automatic list is rebuilt and the path waits for repeated identical calls. Four calls run
    at the ordinary cost (21.7, 19.6, 16.2 and 16.1 ms in fp64).
  - The fifth call classifies, at 8.4–8.8 ms, already cheaper than an ordinary call. Later calls take 3.9–4.0 ms.
  - So hopping every call, or every 4 calls, is neutral (±2%). Every 16 calls saves 55% (fp64) or 46% (mixed). A
    vacancy that stays 64 calls saves 71% / 65%.
- **The deeper slab is never accepted.** Its 64-site basis spans 42.1 Å in z, over the `|x[:b]| < 32 Å` guard in
  `_motif`. The 6-layer slab's basis reaches 31.2 Å and is accepted on every frame, including in strict
  alternation.
  - Rejecting the deep slab costs about 0.28 ms per call in `_motif`.
  - The accepted slab's basis stays cached, because the rejected slab never builds one.
  - Totals still fall by 22–44%, depending on precision and alternation period. The median rises when the
    rejected frames dominate it.
- **No surface structure pays a classification cost.** Only the exact repeat test runs, and switching costs one
  `_motif` call per frame.

## Reproduction

```sh
python -m bench.crystal_admission $TM_REPEATED_MPA0 --precision fp64 mixed --study sequence --output sequence.json
python -m bench.crystal_admission $TM_REPEATED_MPA0 --precision fp64 mixed --study defect --output defect.json
```
