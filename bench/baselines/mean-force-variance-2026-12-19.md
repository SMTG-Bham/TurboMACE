# Noise of single-replica mean-force labels against centroid forces (19 December 2026, #534)

`python -m bench.mean_force_variance --quartic 0 50 200 --json OUT` (defaults: `--beads 8 16 32`, 300 K, 64 walkers,
20,000 steps). It ran on one core pair of a Baskerville GPU node's Intel Xeon Platinum 8568Y+ (`OMP_NUM_THREADS=2`)
with PyTorch 2.8.0+cpu and NumPy 2.2.6, taking 83–106 s per row. Raw rows:
[`mean-force-variance-2026-12-19.json`](mean-force-variance-2026-12-19.json).

**Set-up:**
- One hydrogen atom sits in the separable trap `V = Σ_c (k/2 x_c² + a x_c⁴)` with k = 5 eV/Å². At 300 K its zero-point
  spread is about 0.12 Å, so at that distance a = 50 eV/Å⁴ makes the quartic term about 0.3 of the harmonic one, and
  a = 200 makes it comparable.
- Sampling is `turbomace.pimd` (Trotter, default thermostat), with 64 walkers in one batch, every bead saved every
  10 steps, and the first fifth discarded. That gives 307,392 frame-axis samples per row, correlated in time.

**Labels.** Every label costs the same P bead forces per frame.
- **centroid:** `centroid_forces`, the label `export_centroid_forces` writes, at the centroid.
- **The `replica_mean_force` labels**, at bead 0, with four weight choices:
  - **bead 0:** `np.eye(P)[0]`;
  - **all ones;**
  - **harmonic k:** the weights that cancel the noise exactly for the trap's harmonic part;
  - **run curvature:** the same formula with the run's mean curvature `⟨−F·q⟩/⟨q·q⟩` over all saved beads, a single
    number from the run itself.

**Noise** is `E[Var(y | x)]`: the mean variance about a straight line within 50 equal-count bins of the label's
coordinate, in (eV/Å)². Its statistical error, from four groups of walkers, is below 1% everywhere. At a = 0 the
centroid, harmonic and run-curvature labels are exact: their values there are rounding.

| a (eV/Å⁴) | P | run curvature (eV/Å²) | centroid | bead 0 | all ones | harmonic k | run curvature | best replica / centroid |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 5.00 | 2e-32 | 0.034 | 0.081 | 7e-33 | 7e-33 | — |
| 0 | 16 | 5.00 | 2e-32 | 0.095 | 0.083 | 3e-32 | 3e-32 | — |
| 0 | 32 | 5.00 | 3e-32 | 0.23 | 0.083 | 3e-31 | 3e-31 | — |
| 50 | 8 | 9.98 | 0.015 | 0.026 | 0.2 | 0.0052 | 0.00072 | 0.05 |
| 50 | 16 | 10.42 | 0.013 | 0.082 | 0.21 | 0.0066 | 0.00092 | 0.07 |
| 50 | 32 | 10.58 | 0.012 | 0.21 | 0.22 | 0.007 | 0.00096 | 0.08 |
| 200 | 8 | 18.08 | 0.064 | 0.02 | 0.43 | 0.023 | 0.0016 | 0.02 |
| 200 | 16 | 19.86 | 0.057 | 0.069 | 0.48 | 0.031 | 0.0024 | 0.04 |
| 200 | 32 | 20.70 | 0.05 | 0.19 | 0.49 | 0.034 | 0.0027 | 0.05 |

**Signal** is `Var(E[y | x])` across the bins, and the **correction** is the same for the label minus the trap's
force, the part a correction potential has to learn, in (eV/Å)². The replica labels' signal agrees across the four
weights to 3.3%, and their correction to 1.1%, so the bead-0 row stands for them.

| a (eV/Å⁴) | P | centroid signal / correction | replica signal / correction |
|---:|---:|---|---|
| 0 | 8 | 0.129 / 3.38e-37 | 0.049 / 0.133 |
| 0 | 16 | 0.129 / 3.13e-37 | 0.047 / 0.145 |
| 0 | 32 | 0.129 / 9.37e-37 | 0.046 / 0.149 |
| 50 | 8 | 0.263 / 0.0319 | 0.074 / 0.538 |
| 50 | 16 | 0.270 / 0.0388 | 0.070 / 0.681 |
| 50 | 32 | 0.272 / 0.0413 | 0.069 / 0.734 |
| 200 | 8 | 0.473 / 0.14 | 0.113 / 1.559 |
| 200 | 16 | 0.516 / 0.181 | 0.102 / 2.313 |
| 200 | 32 | 0.541 / 0.201 | 0.098 / 2.714 |

## Findings

- **The two kinds of label target different functions.**
  - The centroid label's conditional mean is the centroid potential of mean force. Its correction is zero for a
    harmonic trap and small here: 0.03–0.2 (eV/Å)².
  - The replica labels' conditional mean is the mean force of one bead's distribution, the quantum position density.
    Its correction is large: 0.13–2.7.
  - So the noise per label, at equal cost, is the like-for-like comparison. The choice between targets depends on what
    the correction is for: centroid dynamics (Te-PIGS) or static quantum distributions.
- **Weights fixed in advance help less as P grows.**
  - The harmonic weights have 0.36 / 0.52 / 0.60 times the centroid noise at a = 50, for P = 8 / 16 / 32.
  - At a = 200 they have 0.36 / 0.55 / 0.68 times it. There, bead 0's own weights beat them at P = 8.
  - All ones is noisier than the centroid label everywhere, and bead 0 is at P ≥ 16, where its spring terms have
    grown.
- **Weights for the run's mean curvature give 2–8% of the centroid label's noise at every P and anharmonicity here.**
  - The measured curvature is 10.0–10.6 eV/Å² at a = 50 and 18–21 at a = 200, against the harmonic part's 5.
  - With it, the noise is 0.0007–0.0010 (eV/Å)² at a = 50 and 0.0016–0.0027 at a = 200, against 0.012–0.064 for the
    centroid label.
  - It is one number per run, measured from the same saved beads, at no extra force cost.
- **Limits:**
  - This is one atom in a separable trap, where a single curvature describes every direction. In a molecule or a
    condensed phase, the curvatures spread over modes, and `replica_mean_force` takes one weight per bead for every
    atom. How much of the gain survives there is not measured.
  - The water labels of the 2 December run (`tepigs_water.py`) are the next test.
