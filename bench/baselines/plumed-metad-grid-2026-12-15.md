# Direct against gridded 1D METAD in PLUMED, 15 December 2026 (#851)

`python -m bench.plumed_metad_grid --output ...` (defaults: histories of 100, 1,000 and 10,000 hills; spline grids of 120, 300, 1,000 and 3,000 bins over `[0.5, 3.5]` Å; 300 bins also with `GRID_NOSPLINE`; 2,000 probes × 3). Raw numbers are in `plumed-metad-grid-2026-12-15.json`.

**Setup:**
- PLUMED 2.10.2 (conda-forge) with the `plumed` 2.10.0 binding, one PLUMED thread, through TurboMACE's `_Context`: the calls `pimd` makes per walker and step.
- Hardware: one core of a Xeon Platinum 8568Y+ on ncr-gpu03, shared with other jobs, so times are indicative.
- **The history:**
  - a reflected random walk of a distance CV in `[1, 3]` Å with one hill per step;
  - SIGMA 0.05 Å, HEIGHT 0.01 eV, BIASFACTOR 8, 300 K;
  - every variant restarts from the same direct-run HILLS.
- Differences are maxima over the probes, against the direct sum at the same CV.

| Hills | Variant | Deposit step (µs) | Late deposits (µs) | Restart (ms) | Evaluation (µs) | max \|ΔE\| (eV) | max \|ΔF\| (eV/Å) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | direct | 19.5 | 19.8 | 2.9 | 14.6 | — | — |
| 100 | 300 bins | 19.0 | 18.9 | 3.0 | 13.9 | 3.8e-06 | 1.3e-03 |
| 1,000 | direct | 27.0 | 29.3 | 8.8 | 19.4 | — | — |
| 1,000 | 300 bins | 19.0 | 19.0 | 10.1 | 13.6 | 4.2e-06 | 1.8e-03 |
| 10,000 | direct | 71.2 | 144.8 | 70.1 | 75.3 | — | — |
| 10,000 | 120 bins | 18.3 | 18.3 | 75.3 | 13.6 | 1.2e-04 | 1.4e-02 |
| 10,000 | 300 bins | 18.7 | 18.7 | 80.4 | 13.5 | 5.4e-06 | 2.1e-03 |
| 10,000 | 1,000 bins | 20.9 | 20.9 | 105.9 | 13.5 | 8.4e-07 | 1.5e-03 |
| 10,000 | 3,000 bins | 26.7 | 26.7 | 179.4 | 13.6 | 2.1e-07 | 8.9e-04 |
| 10,000 | 300 bins, no spline | 18.8 | 18.8 | 80.2 | 13.6 | 6.1e-02 | 1.1e+00 |

"Late deposits" is the median over the last 10% of the history; for direct summation it grows with the history.

## Findings

**Cost.**
- With direct summation, evaluation and deposition grow with the history: 14.6, 19.4 and 75.3 µs per evaluation at 100, 1,000 and 10,000 hills.
- On a spline grid they stay at the fixed per-call cost of about 13.5 µs (binding, positions and the distance). Deposition adds about 1 µs per 300 bins.
- A grid costs more to restart: it projects the history onto its bins (80 ms at 300 bins and 179 ms at 3,000 bins for 10,000 hills, against 70 ms direct). This is a one-time cost.
- The 10,000-hill direct figure, 75 µs, matches the earlier probe's 72.75 µs.

**Energy accuracy.** The spline grids converge as expected: 1.2e-4, 5.4e-6, 8.4e-7 and 2.1e-7 eV at 120, 300, 1,000 and 3,000 bins (10,000 hills). The bias spans about 0.3 eV here.

**Force accuracy levels off near 1e-3 eV/Å, which is not an interpolation error:**
- PLUMED's direct sum is a sum of *stretched* Gaussians. Each hill is shifted to zero at the DP2CUTOFF of 6.25 (3.54 σ) and rescaled by 1/(1 − e^-6.25), with well-tempered heights × (γ−1)/γ.
- This was checked against an analytic sum at 4,001 points: it agrees to 2e-15 eV and 8e-15 eV/Å.
- The energy is therefore continuous, but each hill's force steps by h e^-6.25 · 3.54/σ ≈ 1.2e-3 eV/Å at its cutoff.
- A spline grid smooths that step over a bin, so the maximum force difference against the direct sum doesn't fall below the step, whatever the bin count. Both are valid biases; the direct one is the discontinuous one.
- **The one-hill check:** a single hill at 2 Å, probed at 20,001 points.
  - At 300 and 3,000 bins the largest force difference (8.2e-4 and 6.4e-4 eV/Å) sits exactly at |x − c| = 3.536 σ, where the direct force steps by 1.37e-3 eV/Å.
  - Away from the cutoff, the force difference converges with the bins: 3.8e-5 and 3.9e-8 eV/Å.

**`GRID_NOSPLINE` is not usable at these settings:** 6e-2 eV and 1.1 eV/Å at 300 bins.

**Boundary.** A CV beyond `GRID_MAX` aborts the calculation: `PlumedError`, with the log saying "Looking for a value outside the grid along the 0 dimension (arg name: d)". The run stops; nothing is clipped or extrapolated.

**Recommendation for the managed subset.** A spline grid with a bin of σ/5 or smaller (300 bins here) is the efficient choice from about 1,000 hills. Allowing `GRID_MIN`, `GRID_MAX` and `GRID_BIN` (spline only) would need two things:
- the restart path must reproduce the restored grid bias, which the #735 replay can check;
- the guide must say that a CV leaving the grid stops the run.
