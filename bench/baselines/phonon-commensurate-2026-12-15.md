# Phonons at selected q-points in the smallest supercells (15 December 2026, #782)

`python -m bench.phonon_commensurate ~/models/omat-0-medium.tmace --threads 6 --repeats 4 --path-denominator D --mesh D`
for D = 4 and 8, on 6 threads of a shared Baskerville `ncr-gpu06` CPU node (Xeon), MACE-OMAT-0 medium, fp64,
`spline_tol=1e-8`, silicon (diamond, 5.43 A, 2-atom primitive cell), `delta=0.001` A, forces batched up to 3,000 atoms.
Raw rows: [`phonon-commensurate-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/phonon-commensurate-2026-12-15.json).

Each plan displaces both atoms of one primitive cell by +-delta along x, y and z (12 structures per supercell). The
times are medians of 4 alternating repeats after a warm-up and include building the cells, the force calls and the
Fourier transform. "Atoms" counts displaced-structure atoms evaluated. `diagonal` is one diagonal cell commensurate with
every point (what `Phonons` needs); `smallest` groups the points into the smallest cells without symmetry; `+symmetry`
computes one point per set related by the 48 operations of the diamond structure and time reversal; `auto` is the
default (`smallest+symmetry`, or the diagonal cell if that has fewer atoms).

| Case | Points | diagonal | smallest | smallest+symmetry | auto |
|---|---:|---:|---:|---:|---:|
| 4 points of the 5³ grid (one point and its multiples) | 4 | 9 ms, 120 atoms in 1 cell | 10 ms, 120 atoms in 1 cell | 30 ms, 120 atoms in 1 cell | 30 ms, 120 atoms in 1 cell |
| 16 points of the 5³ grid | 16 | 40 ms, 600 atoms in 1 cell | 36 ms, 480 atoms in 4 cells | 52 ms, 360 atoms in 3 cells | 51 ms, 360 atoms in 3 cells |
| 48 points of the 5³ grid | 48 | 197 ms, 3,000 atoms in 1 cell | 104 ms, 1,440 atoms in 12 cells | 68 ms, 480 atoms in 4 cells | 67 ms, 480 atoms in 4 cells |
| all 124 nonzero points of the 5³ grid | 124 | 199 ms, 3,000 atoms in 1 cell | 279 ms, 3,720 atoms in 31 cells | 98 ms, 600 atoms in 5 cells | 98 ms, 600 atoms in 5 cells |
| band path Γ-X-W-K-Γ-L, points with denominator 4 | 7 | 103 ms, 1,536 atoms in 1 cell | 31 ms, 384 atoms in 4 cells | 52 ms, 384 atoms in 4 cells | 51 ms, 384 atoms in 4 cells |
| band path, denominator 8 | 14 | 810 ms, 12,288 atoms in 1 cell | 60 ms, 864 atoms in 5 cells | 83 ms, 864 atoms in 5 cells | 82 ms, 864 atoms in 5 cells |
| 4³ mesh (every point) | 64 | 104 ms, 1,536 atoms in 1 cell | 125 ms, 1,536 atoms in 1 cell | 74 ms, 480 atoms in 4 cells | 73 ms, 480 atoms in 4 cells |
| 8³ mesh (every point) | 512 | 838 ms, 12,288 atoms in 1 cell | 1,470 ms, 21,504 atoms in 112 cells | 388 ms, 3,264 atoms in 12 cells | 386 ms, 3,264 atoms in 12 cells |

## Findings

- **Selected points:** the smallest cells win while the points share few cells. Without symmetry the crossover of #782
  is reproduced: all 124 nonzero points of the 5³ grid need 31 five-cell supercells and 3,720 atom evaluations,
  against 3,000 in one 5 × 5 × 5 cell (279 against 199 ms). `auto` picks the diagonal cell there when symmetry is off.
- **Symmetry** leaves 9 irreducible points of that grid, in 5 cells: 600 atoms, 98 ms, 2× faster than the diagonal
  cell. Finding the operations costs about 20 ms, which shows on small requests (4 points: 30 against 10 ms).
- **Band path:** only the commensurate points of the path are computed. At denominator 8 that is 14 points in five
  cells of at most 16 atoms, against a 1,024-atom diagonal cell: 13× fewer atoms evaluated and 10× faster.
  A smooth band structure (interpolation between those points) still needs `Phonons`'s force constants.
- **Mesh:** energies at the points of an 8³ mesh take 386 ms against 838 ms with symmetry, and lose without it
  (1,470 ms, 112 cells). These are the energies at the mesh points only; a DOS from `Phonons` interpolates its force
  constants on any denser mesh, which this does not. Do not read the selected-point savings as savings for a
  converged DOS.
- **Memory:** the largest structure is at most 64 atoms for every `auto` row here, against 250 (5³) or 1,024 (8³) atoms
  for the diagonal cell. Peak memory follows the force batch (`max_atoms`, 3,000 here) rather than the cell. Peak RSS
  in a fresh process (`resource.getrusage` after one run, above the loaded model):
  - all 124 points of the 5³ grid: 580 MiB diagonal, 367 MiB `auto` (600 atoms in all);
  - every point of the 8³ mesh: 497 MiB diagonal, 571 MiB `auto` (both fill 2,000–3,000-atom batches).
- **Accuracy:** every plan agrees with the diagonal cell to 1.3e-5 meV in every energy (the finite-displacement
  differences between cells). The largest anti-Hermitian part of a dynamical matrix before symmetrisation was 1.4e-7
  of its largest element.

The node was shared, so single rows vary by up to about 20% between runs (the 48-point diagonal row read 243 ms in a
first run).
