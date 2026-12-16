# Bloch force constants on a low-symmetry crystal (16 December 2026, #783)

`python -m bench.phonon_bloch MODEL --device cuda --structures srtio3-triclinic ...` on one NVIDIA B200 (Baskerville
`ncr-gpu08`, shared; PyTorch 2.9.1+cu130), with MACE-OMAT-0 medium (`radial="exact"` on both sides). The structure is
SrTiO₃ with no symmetry: a sheared cell with unequal axes (a, b, c = 3.93, 3.89, 3.98 Å; α, β, γ = 88.4°, 92.5°,
86.9°) and every atom moved 0.1–0.2 Å off its cubic site. It is not relaxed (the lowest mode is −17.15 meV, the same
in every method): both methods differentiate the same energy at the same geometry. Three runs, merged in
[`phonon-bloch-triclinic-2026-12-16-b200.json`](phonon-bloch-triclinic-2026-12-16-b200.json):

- `--points 60 --supercells 2 3 4 5 6`, then `--supercells 7 8 9`: the cell's 60-point band path plus Γ, (1/N, 0, 0)
  and (1/N, 1/N, 1/N) for each N (71 and 67 q-points);
- `--mesh 8 --chunk 16 --supercells 4 8 9`: a Γ-centred 8×8×8 mesh (512 points) plus the same extra points.

Columns as in the [15 December baseline](phonon-bloch-2026-12-15.md): wall time includes setup; the Bloch peak is the
CUDA high-water mark; the errors are the largest phonon-energy difference from the Bloch result (meV) over the path or
mesh, and at the q-points the supercell contains exactly.

| q-points | method | atoms evaluated | q-points | seconds | Bloch peak MiB | max \|ΔE\| on path or mesh, meV | max \|ΔE\| at commensurate q, meV |
|---|---|---:|---:|---:|---:|---:|---:|
| path | Bloch, 8 q per call | 5 | 71 | 7.20 | 9165 | reference | reference |
| path | `Phonons` 2×2×2 | 40 | 71 | 0.17 | – | 18.043 | 0.353 |
| path | `Phonons` 3×3×3 | 135 | 71 | 0.27 | – | 22.635 | 0.040 |
| path | `Phonons` 4×4×4 | 320 | 71 | 0.60 | – | 25.252 | 0.142 |
| path | `Phonons` 5×5×5 | 625 | 71 | 1.14 | – | 13.340 | 0.039 |
| path | `Phonons` 6×6×6 | 1080 | 71 | 2.08 | – | 7.791 | 0.064 |
| path | `Phonons` 7×7×7 | 1715 | 67 | 3.12 | – | 3.895 | 0.039 |
| path | `Phonons` 8×8×8 | 2560 | 67 | 4.53 | – | 0.168 | 0.039 |
| path | `Phonons` 9×9×9 | 3645 | 67 | 6.45 | – | 0.039 | 0.039 |
| 8×8×8 mesh | Bloch, 16 q per call | 5 | 519 | 30.38 | 18185 | reference | reference |
| 8×8×8 mesh | `Phonons` 4×4×4 | 320 | 519 | 3.89 | – | 24.875 | 0.142 |
| 8×8×8 mesh | `Phonons` 8×8×8 | 2560 | 519 | 30.29 | – | 0.425 | 0.039 |
| 8×8×8 mesh | `Phonons` 9×9×9 | 3645 | 519 | 43.05 | – | 0.416 | 0.039 |

## Findings

- **Low symmetry, five atoms of three elements, many periodic images per pair:** the supercell phonons converge to
  the Bloch result as N grows, and at their own commensurate q-points they agree with it to 0.04–0.35 meV for every
  N. The residual is 0.04 meV for odd N ≥ 3 and higher for even N (0.35, 0.14 and 0.06 meV at N = 2, 4 and 6;
  0.04 meV at N = 8). This run does not establish the cause.
- **Interpolation error falls slowly without symmetry:** 18–25 meV on the path up to N = 4, 13 meV at N = 5, 3.9 meV
  at N = 7, 0.17 meV at N = 8. The cubic cell has 2.5 meV at N = 5 (15 December). The Bloch path needs one
  five-atom graph and no choice of N.
- **Mesh:** on an 8×8×8 mesh (512 points), the Bloch path takes 30 s with an 18 GB peak at 16 q per call.
  `Phonons` 8×8×8 (2,560 atoms) also takes 30 s and contains every mesh point. It matches to 0.43 meV, and N = 9 gives
  the same 0.43 meV. A rerun that printed the argmax places it on band 1 at q = (3/8, 5/8, 1/2) and (5/8, 3/8, 1/2),
  a mode near zero (Bloch −0.085 meV, supercell +0.340 meV). There `sign·sqrt|λ|` turns a tiny eigenvalue
  difference into a visible energy difference. Over modes above 5 meV the largest difference is 0.039 meV for both
  N, the same as at the commensurate points.
- **Most of `Phonons`' mesh time is interpolation:** 8×8×8 takes 4.5 s for the 67-point path and 30 s for the 519
  mesh points, with the same force evaluations. The extra 26 s is `band_structure`, not the supercell.
- **Cost:** the Bloch path costs 0.06–0.1 s per q-point on the reference executor, so it is not faster here. On the
  band path, 7.2 s compares with 3.1 s (N = 7, 3.9 meV error) and 4.5 s (N = 8, 0.17 meV). On the mesh, both take
  30 s, but `Phonons` spends most of that in its interpolation (above), which a faster `band_structure` would remove.
  What the Bloch path buys is exactness at every q without choosing or converging N: on this low-symmetry cell that
  takes N = 8 (2,560 atoms). The time is set by the reference executor (setup and memory, 9–18 GB), not by the number
  of atoms. That is the regime box 1's batched second-order path would change.
- Not covered here: non-analytic corrections (polar crystals, LO–TO splitting) and the batched second-order path
  (box 1).
