# Phonons at any wave vector from the primitive cell (15 December 2026, #783)

`python -m bench.phonon_bloch ~/models/omat-0-medium.tmace --device cuda --supercells 2 3 4 5 6 --points 60` on one
NVIDIA B200, and `--device cpu --supercells 2 3 4 5` with 12 threads of a Xeon Platinum 8568Y+ (Baskerville
`ncr-gpu06`, PyTorch 2.9.1+cu130). MACE-OMAT-0 medium (6 Å cutoff, two interactions), fp64, the exact
radial MLP throughout. The structures are diamond Si (a = 5.43 Å, 2 atoms) and cubic SrTiO3 (a = 3.905 Å, 5 atoms),
unrelaxed.

For each structure the bench evaluates `turbomace.bloch.dynamical_matrices` on the cell's 60-point band path plus Γ
and (1/N, 0, 0) and (1/N, 1/N, 1/N) for every supercell N, eight q-points per call. It then runs
`Phonons(model, supercell=(N, N, N), use_mean_minimum_images=True).run(...).band_structure(...)` (finite
displacements on the engine, 0.01 Å, ASE's corrections) on the same q-points. "ΔE" is the largest difference in
sorted phonon energy from the Bloch result. Seconds are wall time and include the supercell displacements. The engine's
own memory is not counted; on the CPU the peak is the process high-water mark (RSS). Raw rows: [`phonon-bloch-2026-12-15.json`](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/phonon-bloch-2026-12-15.json).

## B200

| structure | method | atoms evaluated | q-points | seconds | Bloch peak MiB | max \|ΔE\| on path, meV | max \|ΔE\| at commensurate q, meV |
|---|---|---:|---:|---:|---:|---:|---:|
| si | Bloch, 8 q per call | 2 | 71 | 2.83 | 2632 | reference | reference |
| si | `Phonons` 2×2×2 | 16 | 71 | 0.13 | – | 3.849 | 0.002 |
| si | `Phonons` 3×3×3 | 54 | 71 | 0.05 | – | 0.965 | 0.001 |
| si | `Phonons` 4×4×4 | 128 | 71 | 0.10 | – | 0.376 | 0.001 |
| si | `Phonons` 5×5×5 | 250 | 71 | 0.18 | – | 0.163 | 0.001 |
| si | `Phonons` 6×6×6 | 432 | 71 | 0.32 | – | 0.049 | 0.001 |
| srtio3 | Bloch, 8 q per call | 5 | 71 | 3.85 | 9280 | reference | reference |
| srtio3 | `Phonons` 2×2×2 | 40 | 71 | 0.08 | – | 20.722 | 0.311 |
| srtio3 | `Phonons` 3×3×3 | 135 | 71 | 0.28 | – | 15.744 | 0.105 |
| srtio3 | `Phonons` 4×4×4 | 320 | 71 | 0.59 | – | 6.906 | 0.165 |
| srtio3 | `Phonons` 5×5×5 | 625 | 71 | 1.14 | – | 2.481 | 0.104 |
| srtio3 | `Phonons` 6×6×6 | 1080 | 71 | 2.59 | – | 0.687 | 0.104 |

## B200, ASE's legacy single minimum image (`--legacy-images`)

| structure | method | atoms evaluated | q-points | seconds | Bloch peak MiB | max \|ΔE\| on path, meV | max \|ΔE\| at commensurate q, meV |
|---|---|---:|---:|---:|---:|---:|---:|
| si | Bloch, 8 q per call | 2 | 71 | 3.70 | 2632 | reference | reference |
| si | `Phonons` 2×2×2 | 16 | 71 | 0.12 | – | 9.239 | 0.002 |
| si | `Phonons` 3×3×3 | 54 | 71 | 0.01 | – | 4.166 | 0.001 |
| si | `Phonons` 4×4×4 | 128 | 71 | 0.01 | – | 1.074 | 0.001 |
| si | `Phonons` 5×5×5 | 250 | 71 | 0.02 | – | 1.486 | 0.001 |
| si | `Phonons` 6×6×6 | 432 | 71 | 0.04 | – | 0.151 | 0.001 |
| srtio3 | Bloch, 8 q per call | 5 | 71 | 4.17 | 9280 | reference | reference |
| srtio3 | `Phonons` 2×2×2 | 40 | 71 | 0.02 | – | 17.225 | 0.311 |
| srtio3 | `Phonons` 3×3×3 | 135 | 71 | 0.03 | – | 19.441 | 0.105 |
| srtio3 | `Phonons` 4×4×4 | 320 | 71 | 0.06 | – | 27.406 | 0.165 |
| srtio3 | `Phonons` 5×5×5 | 625 | 71 | 0.12 | – | 5.472 | 0.104 |
| srtio3 | `Phonons` 6×6×6 | 1080 | 71 | 0.20 | – | 11.996 | 0.104 |

## CPU, 12 threads

| structure | method | atoms evaluated | q-points | seconds | Bloch peak MiB | max \|ΔE\| on path, meV | max \|ΔE\| at commensurate q, meV |
|---|---|---:|---:|---:|---:|---:|---:|
| si | Bloch, 8 q per call | 2 | 69 | 14.98 | 3265 | reference | reference |
| si | `Phonons` 2×2×2 | 16 | 69 | 0.04 | – | 3.849 | 0.002 |
| si | `Phonons` 3×3×3 | 54 | 69 | 0.10 | – | 0.965 | 0.001 |
| si | `Phonons` 4×4×4 | 128 | 69 | 0.22 | – | 0.376 | 0.001 |
| si | `Phonons` 5×5×5 | 250 | 69 | 0.44 | – | 0.163 | 0.001 |
| srtio3 | Bloch, 8 q per call | 5 | 69 | 190.11 | 10802 | reference | reference |
| srtio3 | `Phonons` 2×2×2 | 40 | 69 | 0.21 | – | 20.722 | 0.311 |
| srtio3 | `Phonons` 3×3×3 | 135 | 69 | 0.75 | – | 15.744 | 0.105 |
| srtio3 | `Phonons` 4×4×4 | 320 | 69 | 1.62 | – | 6.906 | 0.165 |
| srtio3 | `Phonons` 5×5×5 | 625 | 69 | 3.14 | – | 2.481 | 0.104 |

## Findings

- **Exact at any q.** At the q-points a supercell contains, supercell phonons agree with the Bloch result to their
  finite-displacement error: 0.001 meV for Si and 0.1–0.3 meV for SrTiO3, whose unstable modes are anharmonic.
  `tests/vibrations/test_bloch.py` checks the force constants against Fourier sums of supercell Hessians to 1e-11
  relative on five architectures. On this model and Si it agrees to 3e-14 eV/Å², and the opposite phase convention
  misses by 12 eV/Å².
- **Supercells converge to it.** The largest error along the path falls from 3.8 to 0.05 meV (Si) and from 21 to
  0.7 meV (SrTiO3) between 2×2×2 and 6×6×6 supercells. With ASE's legacy single image the error doesn't converge
  monotonically: for SrTiO3 it is 27 meV at 4×4×4 and 12 meV at 6×6×6.
- **Cost.** The Bloch path runs the reference executor: about 40–55 ms per q-point on the B200 and 0.2 s on the CPU
  for Si, and 2.8 s for SrTiO3. For a path this is slower than a supercell that has converged, which takes 0.3–2.6 s for the whole path
  on the B200. Its memory grows with the q-points in one call: 2.6 GiB for eight Si q-points and 9.1 GiB for
  eight SrTiO3 q-points on the B200. It is the route for exact values, long wavelengths that would need a huge
  supercell, and convergence checks, not a faster band structure.
