# Native sampling statistics (#730, #731, #732)

Run from the repository root with TurboMACE installed. Use one CPU thread for these small tensors.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u bench/sampling_statistics.py
```

## Measurements

All 30 runs passed on BlueBEAR jobs 65132212 and 65132371 at bbcee793 using one CPU
core, PyTorch 2.13.0+cu130 and NumPy 2.5.2. The largest site error was
0.1151 kT on the 2D surface. Across all walker counts in the high-barrier
well, OPES produced at least 3,866 passages per run versus one without bias.

Gaps show mean ± sample standard deviation across three seeds. Error
columns show the worst seed for each metric in kT. Passage counts show
the range across seeds, summed over chains within each run.

| Case | W | Exact gap | Sampled gap | Absolute gap error | Site RMS error | Peak site error | Biased passages | Control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tilted well | 1 | 1.1391 | 1.1354 ± 0.0290 | 0.0293 | 0.0138 | 0.0259 | 23,409–26,479 | 1,075–1,143 |
| Tilted well | 4 | 1.1391 | 1.1384 ± 0.0196 | 0.0196 | 0.0118 | 0.0244 | 16,389–21,803 | 1,075–1,143 |
| Tilted well | 16 | 1.1391 | 1.1379 ± 0.0297 | 0.0322 | 0.0146 | 0.0420 | 24,337–26,311 | 1,075–1,143 |
| 2D surface | 1 | 1.1375 | 1.1325 ± 0.0392 | 0.0430 | 0.0254 | 0.1151 | 18,290–21,336 | 966–1,006 |
| OPES 20 kT | 1 | 1.1795 | 1.1784 ± 0.0301 | 0.0307 | 0.0145 | 0.0437 | 17,538–19,783 | 1 |
| OPES 20 kT | 4 | 1.1795 | 1.1829 ± 0.0323 | 0.0406 | 0.0173 | 0.0397 | 15,961–19,380 | 1 |
| OPES 20 kT | 16 | 1.1795 | 1.1803 ± 0.0307 | 0.0360 | 0.0155 | 0.0431 | 17,471–19,633 | 1 |
| OPES 50 kT | 1 | 1.1794 | 1.1847 ± 0.0331 | 0.0391 | 0.0182 | 0.0376 | 15,365–20,388 | 1 |
| OPES 50 kT | 4 | 1.1794 | 1.1734 ± 0.0218 | 0.0212 | 0.0155 | 0.0572 | 16,893–20,123 | 1 |
| OPES 50 kT | 16 | 1.1794 | 1.1736 ± 0.0423 | 0.0438 | 0.0240 | 0.0789 | 3,866–21,001 | 1 |

## Protocol

Energies are in kT at 300 K. The reference is the exact discrete Boltzmann
distribution on equally weighted sites. The 30 x coordinates run from
−1.45 to 1.45 in steps of 0.1. The tilted well has energy
`5(1 − x²)² + 0.6x`. The coupled surface adds `3(y − 0.45x)²` on 13 y
coordinates from −1.2 to 1.2 in steps of 0.2. The high-barrier OPES test
replaces 5 with 12 in the one-dimensional well.

All walkers start at the lowest site. Each round takes 12 Metropolis
proposals per walker under the current native potential, then calls the
bound bias's `apply` on distances 2 + x and, where applicable, 2 + y Å.
Proposals are uniform integer shifts of up to four x sites and two y sites.
Out-of-domain proposals stay put. All W walkers share one group and make
512 deposits total in 512/W rounds. Checks cover applied energies, final
counts, replicated history and final potentials.

* Well-tempered metadynamics uses bias factor 10, initial height 0.5 kT
  and widths 0.16 Å in x and 0.28 Å in y.
* Standard OPES uses bias factor 20, barrier parameter 20 or 50 kT, fixed width
  0.08 Å and no compression.

For each trained bias V, 256 fresh chains start at the lowest physical
energy site. After 2,048 burn-in proposals, each contributes 8,192 samples
at frozen V. We multiply site counts by exp(V − max V) and compare the
negative log weights with the analytic surface after subtracting the mean
residual. The comparison includes every site within 6 kT of the minimum
(13 kT for OPES). The basin gap is log(left mass / right mass) over the
full grid, split at x = 0. Passages count switches between x ≤ −0.65 and
x ≥ 0.65 during production. Each unbiased control uses the same start,
proposal law and budget.

Each seed must have absolute gap error and maximum absolute site error
below 0.5 kT and more passages than its unbiased control. Seeds 730, 731
and 732 repeat both training and production. Samples within chains are
correlated. The three repeats describe variability without establishing
a confidence bound.

## Scope

This tests CPU float64 native adaptive deposits and equilibrium recovery
with the resulting frozen bias. It does not measure convergence of the
raw bias to the free energy, time-dependent reweighting, continuous-space
MD, MACE forces, GPU execution or parallel speedup. The synthetic distances
are coordinates with uniform grid measure, without radial Jacobians.
